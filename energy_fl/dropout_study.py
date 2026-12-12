"""Paired public-data stress test of the two scheduling policies."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .benchmark import execute
from .runner import DEFAULTS
from .state import atomic_json


SEEDS = [301, 302, 303]
DROPOUT = [.08, .25, .45]
POLICIES = ['uniform', 'cohort']
DATA = Path('data30')
CALIBRATION = Path('evidence/cpu_calibration.json')
BASE = {**DEFAULTS, 'data': str(DATA), 'workers': 1, 'rounds': 30,
        'clients_per_round': 10, 'validation_target': .29}


def run_case(case):
    folder, seed, dropout, policy, calibration = case
    cfg = {**BASE, 'seed': seed, 'dropout': dropout, 'policy': policy}
    summary = execute(folder, cfg, calibration)
    history = summary['history']
    if summary['status'] != 'completed' or len(history) != cfg['rounds']:
        raise ValueError(f'Incomplete run in {folder}')
    first_hit = next((r for r in history if r['validation']['mae'] <= cfg['validation_target']), None)
    return {
        'dropout': dropout, 'policy': policy, 'seed': seed, 'rounds': len(history),
        'aborted_rounds': sum(not r['committed'] for r in history),
        'target_reached': first_hit is not None,
        'first_hit_round': first_hit['round'] if first_hit else None,
        'first_hit_training_seconds': summary['target_seconds'],
        'observation_end_training_seconds': summary['simulated_seconds'],
        'final_test_mae_kwh': summary['test']['mae'],
        'participation_jain': summary['fairness']['jain_index'],
        'household_coverage': summary['fairness']['coverage'],
        'mean_selected': sum(r['selected'] for r in history) / len(history),
        'training_wire_bytes': sum(r['training_wire_bytes'] for r in history),
    }


def study(runs, evidence, jobs):
    calibration = json.loads(CALIBRATION.read_text(encoding='utf-8'))
    # Hash UTF-8 with LF endings, independent of the checkout's newline settings.
    manifest = (DATA/'manifest.json').read_text(encoding='utf-8').encode('utf-8')
    design = {
        'seeds': SEEDS, 'dropout_probabilities': DROPOUT, 'policies': POLICIES,
        'base_config': BASE, 'paired_by': 'seed and dropout probability',
        'dataset_manifest_sha256': hashlib.sha256(manifest).hexdigest(),
        'cpu_calibration': calibration,
        'primary_outcomes': ['count reaching validation MAE <= 0.29 kWh by round 30',
                             'aborted rounds per 30 attempts'],
        'censoring': 'No hit by round 30: keep the row and its individual modeled training horizon; leave first-hit time empty.',
        'secondary_outcomes': ['final test MAE', 'Jain index of successful contributions',
                               'coverage', 'training payload bytes'],
        'time_scope': 'Calibrated training compute and modeled link transfer and timeout; excludes validation and test.',
    }
    design_path = evidence / 'design.json'
    if design_path.exists() and json.loads(design_path.read_text(encoding='utf-8')) != design:
        raise ValueError('Output has a different study design; choose a new evidence folder.')
    atomic_json(design_path, design)
    cases = [(runs/f'p{round(100*dropout):02d}_{seed}_{policy}', seed, dropout, policy, calibration)
             for dropout in DROPOUT for seed in SEEDS for policy in POLICIES]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = []
        for result in pool.map(run_case, cases):
            rows.append(result)
            print(f"{len(rows)}/{len(cases)} {result['policy']} seed={result['seed']} dropout={result['dropout']}", flush=True)
    output = evidence / 'results.csv'
    temp = output.with_suffix('.csv.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('benchmark_runs/dropout_stress'))
    parser.add_argument('--evidence', type=Path, default=Path('evidence_stress'))
    parser.add_argument('--jobs', type=int, default=1, help='Maximum concurrent experiments')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    study(args.runs, args.evidence, args.jobs)
