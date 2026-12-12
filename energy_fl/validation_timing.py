"""Replay frozen scheduling curves with the cost of a synchronized validation broadcast."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from engine import PROFILES, flatten, initial_model
from .manifest import verified_manifest
from .protocol import evaluate
from .runner import DEFAULTS
from .state import atomic_json
from .transport import ProcessGrid


def text_digest(path):
    """Match Git's LF representation on both Windows and Unix checkouts."""
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def measure_stage(data, households):
    """Measure the ordinary serialized Flower requests/replies for both evaluation splits."""
    config = {**DEFAULTS, 'data': str(data.resolve()), 'workers': 1}
    weights = flatten(initial_model(201))
    with ProcessGrid(config, households) as grid:
        stages = {}
        for split in ('val', 'test'):
            grid.stats = []
            evaluate(grid, weights, split)
            stage, = grid.stats
            if stage['stage'] != 'evaluate' or stage['replies'] != len(households):
                raise ValueError(f'Incomplete {split} evaluation broadcast')
            stages[split] = stage

    transfers = []
    for node, traffic in sorted(stages['val']['traffic'].items()):
        profile = PROFILES[(node - 1) % len(PROFILES)]
        seconds = 8 * (traffic['down'] + traffic['up']) / (profile['mbps'] * 1e6)
        transfers.append({'node': node, 'mbps': profile['mbps'], **traffic, 'link_seconds': seconds})
    return {
        'validation_clients': transfers,
        'validation_bytes': stages['val']['down_bytes'] + stages['val']['up_bytes'],
        'final_test_bytes': stages['test']['down_bytes'] + stages['test']['up_bytes'],
        'validation_network_seconds': max(item['link_seconds'] for item in transfers),
    }


def first_hit(rounds, target, validation_seconds):
    training_time = 0.0
    for count, row in enumerate(rounds, start=1):
        training_time += row['modeled_seconds']
        if row['validation']['mae'] <= target:
            return {'round': count, 'training_seconds': training_time,
                    'validation_network_seconds': count * validation_seconds,
                    'combined_seconds': training_time + count * validation_seconds}
    return {'round': None, 'training_seconds': None, 'validation_network_seconds': None,
            'combined_seconds': None}


def run(project, output):
    evidence = project / 'evidence_v3'
    data = project / 'data30'
    files = [evidence / filename for filename in
             ('learning_curves.json', 'evaluation_rows.json', 'evaluation_design.json')]
    curves, summaries, design = (json.loads(p.read_text(encoding='utf-8')) for p in files)
    manifest = verified_manifest(data)
    files.append(data / 'manifest.json')
    ids = [entry['id'] for entry in manifest['clients']]
    if len(ids) != 30:
        raise ValueError('Expected the 30 distinct households in the frozen evaluation')
    stage = measure_stage(data, ids)
    threshold = design['validation_targets']['30']
    methods = ('uniform', 'cohort')
    rows = []
    for seed in design['seeds']:
        for method in methods:
            key = (len(ids), seed, method)
            def matches(item):
                return (item['households'], item['seed'], item['method']) == key
            curve, = filter(matches, curves)
            summary, = filter(matches, summaries)
            rounds = curve['rounds']
            if [r['round'] for r in rounds] != list(range(1, design['rounds'] + 1)):
                raise ValueError(f'Incomplete curve for {key}')
            wire = stage['validation_bytes'] * len(rounds) + stage['final_test_bytes']
            if summary['evaluation_wire_bytes'] != wire:
                raise ValueError(f'Probe bytes do not reproduce archived evaluation payloads for {key}')
            hit = first_hit(rounds, threshold, stage['validation_network_seconds'])
            original = summary['target_seconds']
            if (original is None) != (hit['round'] is None) or (
                    original is not None and not math.isclose(hit['training_seconds'], original)):
                raise ValueError(f'Archive and replay disagree on training time for {key}')
            rows.append({'seed': seed, 'method': method, **hit})

    pairs = []
    for seed in design['seeds']:
        times = {row['method']: row for row in rows if row['seed'] == seed}
        pair = {'seed': seed}
        for metric in ('training_seconds', 'combined_seconds'):
            baseline, cohort = (times[method][metric] for method in methods)
            change = None if baseline is None or cohort is None else 100 * (1 - cohort / baseline)
            pair[metric + '_reduction_pct'] = change
        pairs.append(pair)
    averages = {}
    for key in ('training_seconds_reduction_pct', 'combined_seconds_reduction_pct'):
        values = [pair[key] for pair in pairs]
        averages[key] = None if None in values else statistics.mean(values)
    result = {'scope': 'Post-hoc timing sensitivity on frozen public 30-household curves. '
              'Per round: original training time + validation network time. Independent parallel '
              'links, serial down/up per client, all clients respond. No validation compute, '
              'network latency, server bottleneck, protocol headers below protobuf or disk I/O.',
              'source_sha256_lf': {p.relative_to(project).as_posix(): text_digest(p) for p in files},
              'target_mae_kwh': threshold, 'stage_probe': stage, 'runs': rows,
              'pairs': pairs, 'mean_paired': averages}
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('evidence_timing/validation_timing.json'))
    args = parser.parse_args()
    result = run(Path(__file__).resolve().parents[1], args.output)
    print(json.dumps(result['mean_paired'], indent=2))
