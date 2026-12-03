"""Select and load verified energy inference artifacts against device budgets."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from engine import PROFILES, SHAPES


# Fixed simulation allowances. File size and runtime RSS are separate budgets.
DEVICE_BUDGETS = {
    profile['name'].lower(): {
        'max_bytes': file_kib * 1024,
        'max_memory_mib': profile['memory_mb'],
        'max_p95_ms': 10.0,
    }
    for profile, file_kib in zip(PROFILES, (8, 16, 32), strict=True)
}


class NoEligibleModel(ValueError):
    def __init__(self, rejected):
        self.rejected = rejected
        details = '; '.join(
            f"{item['version']}/{item['precision']}: {item['reason']}" for item in rejected
        )
        super().__init__(f'No eligible inference model. {details}')


def _number(value, label, *, allow_zero=False):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f'Invalid {label}: {value}')
    return value


def _load_candidate(root, precision, variants, budgets):
    item = variants[precision]
    size = item['size_bytes']
    if type(size) is not int or size <= 0:
        raise ValueError('Invalid artifact size')
    rss = _number(item['memory_mib'], 'memory_mib')
    p95 = _number(item['p95_ms'], 'p95_ms')
    mae = _number(item['validation_mae'], 'validation_mae', allow_zero=True)
    if size > budgets['max_bytes']:
        raise ValueError(f"Artifact requires {size} bytes, budget {budgets['max_bytes']}")
    if rss > budgets['max_memory_mib']:
        raise ValueError(f"Reference RSS {rss} MiB exceeds {budgets['max_memory_mib']} MiB")
    if p95 > budgets['max_p95_ms']:
        raise ValueError(f"Reference p95 {p95} ms exceeds {budgets['max_p95_ms']} ms")
    if precision == 'int8':
        fp32_mae = _number(variants['fp32']['validation_mae'], 'fp32 validation_mae',
                           allow_zero=True)
        if mae > fp32_mae * 1.03:
            raise ValueError('INT8 validation MAE exceeds the FP32 +3% limit')

    relative = Path(item['file'])
    if relative.anchor:
        raise ValueError('Expected a registry-relative artifact path')
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Artifact path outside registry or not a file')
    if path.stat().st_size != size:
        raise ValueError('Artifact size disagrees with registry')
    payload = path.read_bytes()
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != item['sha256']:
        raise ValueError('Artifact failed SHA-256 verification')

    # A dry run catches unsupported kernels and incompatible outputs before assignment.
    from .inference import load_model
    predict = load_model(payload)
    probe = np.asarray(predict(np.zeros((1, SHAPES[0][0]), dtype=np.float32)))
    if probe.shape != (1, SHAPES[-1][0]) or not np.isfinite(probe).all():
        raise ValueError('Inference check requires 24 finite hourly predictions')
    return predict, {key: item[key] for key in
                     ('file', 'sha256', 'size_bytes', 'memory_mib', 'p95_ms', 'validation_mae')}


def load_for_device(registry_path, profile='low', *, max_bytes=None, max_memory_mib=None,
                    max_p95_ms=None, prefer=None):
    """Return (predict, assignment), trying variants of the newest release first.

    memory_mib and p95_ms in the registry are benchmark values on the reference
    CPU. Callers can override any profile budget in the units named above.
    The caller trusts the published registry and its validation measurements.
    """
    if profile not in DEVICE_BUDGETS:
        raise ValueError(f'Unknown device profile: {profile}')
    prefer = prefer or ('int8' if profile == 'low' else 'fp32')
    if prefer not in ('fp32', 'int8'):
        raise ValueError(f'Unknown precision: {prefer}')
    budgets = DEVICE_BUDGETS[profile].copy()
    if max_bytes is not None:
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError('max_bytes must be a positive integer')
        budgets['max_bytes'] = max_bytes
    if max_memory_mib is not None:
        budgets['max_memory_mib'] = _number(max_memory_mib, 'max_memory_mib')
    if max_p95_ms is not None:
        budgets['max_p95_ms'] = _number(max_p95_ms, 'max_p95_ms')

    registry_path = Path(registry_path).resolve(strict=True)
    registry = json.loads(registry_path.read_text(encoding='utf-8'))
    if registry.get('schema_version') != 1 or not isinstance(registry.get('versions'), list):
        raise ValueError('Unsupported registry format')
    versions = registry['versions']
    names = [entry['version'] for entry in versions]
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError('Registry must contain named versions')
    if len(set(names)) != len(names):
        raise ValueError('Duplicate registry versions')

    rejected = []
    for release in versions:
        version = release['version']
        for precision in (prefer, 'fp32' if prefer == 'int8' else 'int8'):
            try:
                predict, metadata = _load_candidate(
                    registry_path.parent, precision, release['variants'], budgets
                )
            except Exception as exc:
                # ORT exposes provider-specific errors. An unavailable model must
                # not prevent trying the next independently validated candidate.
                rejected.append({'version': version, 'precision': precision,
                                 'reason': f'{type(exc).__name__}: {exc}'})
                continue
            return predict, {'version': version, 'precision': precision, **metadata,
                             'profile': profile, 'budgets': budgets, 'rejected': rejected}
    raise NoEligibleModel(rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, default=Path('deployment_release/registry.json'))
    parser.add_argument('--profile', choices=DEVICE_BUDGETS, default='low')
    parser.add_argument('--prefer', choices=('int8', 'fp32'), help='Try this precision first')
    parser.add_argument('--max-bytes', type=int, help='Maximum inference artifact size in bytes')
    parser.add_argument('--max-memory-mib', type=float, help='Maximum reference RSS in MiB')
    parser.add_argument('--max-p95-ms', type=float, help='Maximum reference batch-1 p95 in ms')
    parser.add_argument('--input', type=Path, help='Optional NPY of normalized [N,52] feature rows')
    args = parser.parse_args()
    try:
        predict, result = load_for_device(args.registry, args.profile, prefer=args.prefer,
                                          max_bytes=args.max_bytes, max_memory_mib=args.max_memory_mib,
                                          max_p95_ms=args.max_p95_ms)
        if args.input:
            features = np.load(args.input, allow_pickle=False)
            result['normalized_predictions'] = predict(features).tolist()
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
