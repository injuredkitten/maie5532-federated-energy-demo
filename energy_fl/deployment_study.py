"""Export, validate and profile the federated forecast model on public Ausgrid data."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import psutil

from engine import load_clients, score, unflatten
from .inference import export_pair, load_model
from .manifest import verified_manifest
from .state import atomic_json

ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = ROOT / 'benchmark_runs/v3_eval_n30_s201_cohort'
BUNDLED = ROOT / 'deployment_release/v1'
WARMUP = 100
CALLS = 1000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_study_data():
    """Return federation, disjoint public calibration matrix, and source metadata."""
    manifests = [verified_manifest(ROOT / name) for name in ('data30', 'data_public')]
    federation, public = manifests
    if any(m.get('kind') != 'real_public_data' for m in manifests):
        raise ValueError('Offline deployment study requires public benchmark data')
    if federation['dataset'] != public['dataset']:
        raise ValueError('Expected household IDs in one dataset namespace')
    ids = [[c['id'] for c in m['clients']] for m in manifests]
    if set(ids[0]).intersection(ids[1]):
        raise ValueError('Calibration and federated households must be disjoint')
    clients, _ = load_clients(ROOT / 'data30')
    calibration_clients, _ = load_clients(ROOT / 'data_public')
    x = np.concatenate([c.splits['train']['x'] for c in calibration_clients])
    metadata = {
        'dataset': federation['dataset'], 'federation_ids': ids[0], 'calibration_ids': ids[1],
        'calibration_split': 'train', 'calibration_feature_rows': len(x),
        'manifest_sha256': {name: hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
                            for name, m in zip(('data30', 'data_public'), manifests)},
    }
    return clients, x, metadata


def evaluate_model(predictor, clients, split):
    """Equal-household MAE/RMSE in kWh after local scaling and zero-floor clipping."""
    households = []
    for c in clients:
        samples = c.splits[split]
        normalized = predictor(samples['x'])
        if normalized.shape != samples['y'].shape or not np.isfinite(normalized).all():
            raise ValueError('Invalid forecast shape or values')
        forecast = np.maximum(0, normalized * c.scale + c.mean)
        error = forecast - (samples['y'] * c.scale + c.mean)
        households.append({'id': c.id, 'mae': float(np.abs(error).mean()),
                           'rmse': float(np.sqrt(np.mean(error**2)))})
    worst_count = math.ceil(.2 * len(households))
    maes = [h['mae'] for h in households]
    return {'mae': float(np.mean(maes)), 'rmse': float(np.mean([h['rmse'] for h in households])),
            'worst_quintile_mae': float(np.mean(sorted(maes)[-worst_count:])), 'households': households}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def source_weights(run, data):
    if run is None and (BUNDLED / 'source_weights.npz').exists():
        path = BUNDLED / 'source_weights.npz'
        provenance = read_json(BUNDLED / 'evidence.json')['training']
        if digest(path) != provenance['source_npz_sha256']:
            raise ValueError('Bundled source weights differ from the recorded snapshot')
    else:
        run = run or SOURCE_RUN
        path = run / 'model_fp32.npz'
        if not path.is_file():
            raise ValueError(f'No final model in {run}. Supply --source-run with a completed public training run.')
        cfg = read_json(run / 'config.json')
        summary = read_json(run / 'summary.json')
        if summary['status'] != 'completed' or summary['round'] != cfg['rounds']:
            raise ValueError('Specify a completed study run')
        with np.load(run / 'checkpoint.npz', allow_pickle=False) as checkpoint, np.load(path, allow_pickle=False) as model:
            if not np.array_equal(checkpoint['weights'], model['weights']):
                raise ValueError('Final model does not match its checkpoint')
        provenance = {'config': cfg, 'source_npz_sha256': digest(path),
                      'final_round': summary['round'], 'model_version': summary['version'],
                      'source_run_name': run.name,
                      'archived_test_mae_kwh': summary.get('test', {}).get('mae')}
    if provenance['config']['data_manifest_sha256'] != data['manifest_sha256']['data30']:
        raise ValueError('Training and evaluation federation manifest mismatch')
    return path, provenance


def peak_rss_mib():
    if os.name == 'nt':
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == 'darwin' else 1024)


def profile_process(model, inputs):
    x = np.load(inputs, allow_pickle=False)
    rows = [x[i:i+1] for i in range(len(x))]
    baseline = psutil.Process().memory_info().rss / 2**20
    predict = load_model(model)
    for i in range(WARMUP):
        predict(rows[i % len(rows)])
    durations = []
    for i in range(CALLS):
        features = rows[i % len(rows)]
        start = time.perf_counter_ns()
        predict(features)
        durations.append((time.perf_counter_ns() - start) / 1e6)
    return {'durations_ms': durations, 'before_load_rss_mib': baseline, 'peak_rss_mib': peak_rss_mib()}


def profile_models(paths, x):
    # Two independent blocks in opposite order keep both processes isolated.
    trials = {key: [] for key in paths}
    with tempfile.TemporaryDirectory() as temp:
        inputs = Path(temp) / 'features.npy'
        np.save(inputs, x[np.linspace(0, len(x) - 1, 128, dtype=int)])
        for key in ('fp32', 'int8', 'int8', 'fp32'):
            result = subprocess.check_output(
                [sys.executable, '-m', 'energy_fl.deployment_study', 'profile-worker',
                 str(paths[key]), str(inputs)], cwd=ROOT, text=True)
            trials[key].append(json.loads(result))
    output = {}
    for key, records in trials.items():
        durations = [d for r in records for d in r['durations_ms']]
        output[key] = {
            'median_ms': float(np.median(durations)), 'p95_ms': float(np.percentile(durations, 95)),
            'peak_rss_mib': max(r['peak_rss_mib'] for r in records),
            'trials': [{'p50_ms': float(np.median(r['durations_ms'])),
                        'p95_ms': float(np.percentile(r['durations_ms'], 95)),
                        'peak_rss_mib': r['peak_rss_mib'], 'before_load_rss_mib': r['before_load_rss_mib']}
                       for r in records],
        }
    return output


def cpu_label():
    if os.name == 'nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    return platform.processor() or platform.machine()


def build(stage, version, run):
    from importlib.metadata import version as package_version
    import onnx

    clients, x, data = load_study_data()
    source, provenance = source_weights(run, data)
    shutil.copyfile(source, stage / 'source_weights.npz')
    with np.load(source, allow_pickle=False) as weights:
        vector = weights['weights']
    paths = export_pair(vector, x, stage)
    predictors = {key: load_model(path) for key, path in paths.items()}
    val = {key: evaluate_model(p, clients, 'val') for key, p in predictors.items()}
    ratio = paths['fp32'].stat().st_size / paths['int8'].stat().st_size
    quality_gate = val['int8']['mae'] <= val['fp32']['mae'] * 1.03
    test = {key: evaluate_model(p, clients, 'test') for key, p in predictors.items()}
    native = score(clients, unflatten(vector), 'test')
    if not np.isclose(test['fp32']['mae'], native['mae'], atol=1e-6, rtol=0):
        raise ValueError('ONNX FP32 forecasts disagree with the source model test MAE')
    archived = provenance['archived_test_mae_kwh']
    if archived is not None and not np.isclose(archived, native['mae'], atol=1e-6, rtol=0):
        raise ValueError('Source model does not reproduce the training report')
    profile = profile_models(paths, x)
    variants = {}
    operators = {}
    for key, path in paths.items():
        variants[key] = {'file': f'{version}/{path.name}', 'sha256': digest(path),
                         'size_bytes': path.stat().st_size, 'p95_ms': profile[key]['p95_ms'],
                         'memory_mib': profile[key]['peak_rss_mib'], 'validation_mae': val[key]['mae']}
        operators[key] = [node.op_type for node in onnx.load(path).graph.node]
    if operators['int8'].count('MatMulInteger') != 2:
        raise ValueError('Expected two MatMulInteger operations in the forecast model')
    entry = {'version': version, 'variants': variants}
    evidence = {
        'version': version, 'training': provenance, 'data': data, 'operators': operators,
        'validation': val, 'test': test, 'test_mae_numpy_fp32': native['mae'],
        'size_ratio_fp32_over_int8': ratio, 'validation_mae_gate_3pct': bool(quality_gate),
        'test_mae_change_pct': 100*(test['int8']['mae']/test['fp32']['mae'] - 1),
        'size_gate_2x': ratio >= 2, 'profile': profile,
        'environment': {'platform': platform.system(), 'architecture': platform.machine(),
                        'cpu': cpu_label(), 'python': platform.python_version(),
                        **{name: package_version(name) for name in ('numpy','onnx','onnxruntime','psutil')}},
        'methods': {
            'quality': 'Equal household weighting on public Ausgrid validation/test; '
                       'no retraining or test-driven calibration. Nonnegative forecasts in kWh.',
            'deployment_gate': 'INT8 validation MAE <= 1.03 times FP32; file goal FP32/INT8 >= 2.',
            'latency': f'FP32, INT8, INT8, FP32 fresh processes. {WARMUP} warmup and {CALLS} timed '
                       'batch-1 calls/process on the same 128 public windows. One CPU thread; '
                       'session creation, local household preprocessing and inverse scaling excluded.',
            'memory': 'Maximum OS process high-water RSS across both trials, including Python, NumPy, '
                      'ONNX Runtime, session and batch-1 inference. Pre-load RSS shown separately.',
        },
    }
    atomic_json(stage / 'evidence.json', evidence)
    atomic_json(stage / 'entry.json', entry)
    return entry


def publish(output, version, run):
    from .runner import exclusive_run
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', version):
        raise ValueError('Invalid release version')
    output = output.resolve()
    with exclusive_run(output):
        registry = output / 'registry.json'
        index = read_json(registry) if registry.exists() else {'schema_version': 1, 'versions': []}
        if index['schema_version'] != 1:
            raise ValueError('Unsupported deployment registry')
        if any(item['version'] == version for item in index['versions']):
            raise ValueError('Release already registered; choose a new version or output directory')
        destination = output / version
        if destination.exists():
            # A hard stop after renaming the directory but before replacing the registry
            # leaves a complete unpublished version. Recheck its inputs, evidence and
            # bytes, then finish that same publication using its original measurements.
            entry = read_json(destination / 'entry.json')
            evidence = read_json(destination / 'evidence.json')
            data = evidence['data']
            source, training = source_weights(run, data)
            if (entry['version'] != version or evidence['version'] != version
                    or evidence['training'] != training
                    or digest(destination / 'source_weights.npz') != digest(source)
                    or set(entry['variants']) != {'fp32', 'int8'}):
                raise ValueError('Unpublished version conflicts with the requested training source')
            for kind, item in entry['variants'].items():
                path = destination / f'model_{kind}.onnx'
                if (item['file'] != f'{version}/{path.name}' or digest(path) != item['sha256']
                        or path.stat().st_size != item['size_bytes']):
                    raise ValueError('Unpublished version failed its integrity check')
            atomic_json(registry, {**index, 'versions': [entry, *index['versions']]})
            return entry
        with tempfile.TemporaryDirectory(dir=output, prefix='.build-') as temp:
            stage = Path(temp) / 'release'
            stage.mkdir()
            entry = build(stage, version, run)
            stage.rename(destination)
            try:
                atomic_json(registry, {**index, 'versions': [entry, *index['versions']]})
            except Exception:
                destination.rename(stage)
                raise
    return entry


def main():
    if sys.argv[1:2] == ['profile-worker']:
        print(json.dumps(profile_process(Path(sys.argv[2]), Path(sys.argv[3]))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, help='Completed public data30 runner output. '
                        'Defaults to the bundled exact source weights, or the original seed-201 run.')
    parser.add_argument('--output', type=Path, default=ROOT / 'repeat_evidence/deployment')
    parser.add_argument('--version', default='v1')
    args = parser.parse_args()
    print(json.dumps(publish(args.output, args.version, args.source_run), indent=2))


if __name__ == '__main__':
    main()
