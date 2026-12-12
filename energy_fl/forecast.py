"""Use a registered edge model to produce a household's 24 hourly kWh forecasts."""
import argparse
from datetime import datetime, timedelta, time
import json
from pathlib import Path

import numpy as np

from engine import forecast_features, load_clients
from .deployment import load_for_device

ROOT = Path(__file__).resolve().parents[1]


def household_input(payload):
    """Use the same local training scaler and calendar encoding as the federation."""
    origin = datetime.fromisoformat(payload['forecast_start'])
    if origin.tzinfo is not None or origin.time() != time.min:
        raise ValueError('Use local midnight without a UTC offset, matching the training calendar.')
    history = np.asarray(payload['history_kwh'], dtype=np.float32)
    if history.shape != (48,) or not np.isfinite(history).all() or (history < 0).any():
        raise ValueError('history_kwh must contain 48 finite, nonnegative hourly readings.')
    mean, scale = float(payload['train_mean_kwh']), float(payload['train_scale_kwh'])
    if not np.isfinite([mean, scale]).all() or mean < 0 or scale < .05:
        raise ValueError('Supply a nonnegative training mean and the fitted scale (minimum 0.05 kWh).')
    return origin, forecast_features(history, origin, mean, scale), mean, scale


def public_example(household, index):
    clients, _ = load_clients(ROOT / 'data30', [household])
    if not clients:
        raise ValueError('Household ID is absent from the bundled public federation.')
    client = clients[0]
    windows = client.splits['test']
    if not 0 <= index < len(windows['x']):
        raise ValueError(f"Day index must be between 0 and {len(windows['x']) - 1}.")
    return (datetime.fromisoformat(windows['dates'][index]), windows['x'][index],
            client.mean, client.scale)


def forecast(registry, profile, sample, **budgets):
    origin, features, mean, scale = sample
    predict, assignment = load_for_device(registry, profile, **budgets)
    values = np.asarray(predict(features[None, :]))
    if values.shape != (1, 24) or not np.isfinite(values).all():
        raise ValueError('Model did not return 24 finite hourly predictions.')
    hourly = np.maximum(0, values[0] * scale + mean)
    return {'profile': profile, 'model_version': assignment['version'],
            'precision': assignment['precision'], 'unit': 'kWh',
            'forecast': [{'hour_start': (origin + timedelta(hours=i)).isoformat(),
                          'kwh': round(float(kwh), 5)} for i, kwh in enumerate(hourly)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, default=ROOT / 'deployment_release/registry.json')
    parser.add_argument('--profile', choices=['low', 'medium', 'high'], default='low')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--household', type=int, help='Bundled public household ID (default 1)')
    source.add_argument('--input-json', type=Path, help='Local meter history and fitted normalization')
    parser.add_argument('--day-index', type=int, help='Zero-based public test day (default 0)')
    args = parser.parse_args()
    if args.input_json and args.day_index is not None:
        parser.error('--day-index applies only to a bundled household')
    try:
        if args.input_json:
            sample = household_input(json.loads(args.input_json.read_text(encoding='utf-8')))
        else:
            sample = public_example(1 if args.household is None else args.household, args.day_index or 0)
        print(json.dumps(forecast(args.registry, args.profile, sample), indent=2, allow_nan=False))
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'Forecast unavailable: {exc}\n')


if __name__ == '__main__':
    main()
