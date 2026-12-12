"""Repeat the fixed deployment quantizer on all three frozen 30-household cohort runs."""
import argparse
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

import numpy as np

from .benchmark import execute
from .deployment_study import ROOT, evaluate_model, load_study_data, source_weights
from .inference import export_pair, load_model
from .runner import DEFAULTS
from .state import atomic_json


def compare(output, runs):
    clients, calibration_rows, data = load_study_data()
    cpu_calibration = json.loads((ROOT / 'evidence/cpu_calibration.json').read_text())
    rows = []
    for seed in (201, 202, 203):
        folder = runs / f'v3_eval_n30_s{seed}_cohort'
        config = {**DEFAULTS, 'data': str(ROOT / 'data30'), 'policy': 'cohort',
                  'seed': seed, 'workers': 1}
        execute(folder, config, cpu_calibration)
        source, training = source_weights(folder, data)
        with np.load(source, allow_pickle=False) as snapshot, TemporaryDirectory() as tmp:
            variants = export_pair(snapshot['weights'], calibration_rows, tmp)
            row = {'seed': seed, 'model_version': training['model_version']}
            for name, path in variants.items():
                predict = load_model(path)
                scores = {s: evaluate_model(predict, clients, s)['mae'] for s in ('val', 'test')}
                row[name] = {'bytes': path.stat().st_size, **scores}
        if not np.isclose(row['fp32']['test'], training['archived_test_mae_kwh'], atol=1e-6, rtol=0):
            raise ValueError('Deployed FP32 disagrees with the federated training result')
        a, b = row['fp32'], row['int8']
        row.update(size_ratio=a['bytes'] / b['bytes'],
                   validation_gate_passed=b['val'] <= 1.03 * a['val'],
                   test_mae_change_pct=100 * (b['test'] / a['test'] - 1))
        rows.append(row)
    changes = [r['test_mae_change_pct'] for r in rows]
    result = {'method': 'Same calibration and quantizer for three existing cohort seeds. '
                        'Seed 201 is the fixed deployment example. Identical public test split for all seeds.',
              'rows': rows, 'mean_paired_test_mae_change_pct': statistics.mean(changes),
              'sd_paired_test_mae_change_pct': statistics.stdev(changes)}
    atomic_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'benchmark_runs')
    parser.add_argument('--output', type=Path, default=ROOT / 'repeat_evidence/compression_seeds.json')
    args = parser.parse_args()
    print(json.dumps(compare(args.output, args.runs), indent=2))
