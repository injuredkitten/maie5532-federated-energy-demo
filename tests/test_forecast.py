import json
from datetime import datetime, timedelta
from importlib.util import find_spec
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from engine import load_clients, predictions, unflatten
from energy_fl.forecast import ROOT, forecast, household_input, public_example
from energy_fl.deployment import NoEligibleModel, load_for_device


class HouseholdForecastTests(unittest.TestCase):
    def test_meter_request_matches_training_features(self):
        client = load_clients(ROOT / 'data30', [1])[0][0]
        start = int(client.splits['test']['origins'][0])
        with np.load(ROOT / 'data30/home_001.npz') as archive:
            history = archive['kwh'][start-48:start].tolist()
        origin, expected, mean, scale = public_example(1, 0)
        request = {'forecast_start': origin.isoformat(), 'history_kwh': history,
                   'train_mean_kwh': mean, 'train_scale_kwh': scale}
        np.testing.assert_array_equal(household_input(request)[1], expected)
        with self.assertRaisesRegex(ValueError, '48'):
            household_input({**request, 'history_kwh': history[1:]})
        with self.assertRaisesRegex(ValueError, 'midnight'):
            household_input({**request, 'forecast_start': (origin + timedelta(hours=1)).isoformat()})

    @unittest.skipUnless(find_spec('onnxruntime'), 'requires deployment extras')
    def test_shipped_models_forecast_and_fallback(self):
        release = ROOT / 'deployment_release'
        registry = release / 'registry.json'
        sample = public_example(1, 0)
        for tier, precision in [('low', 'int8'), ('medium', 'fp32'), ('high', 'fp32')]:
            result = forecast(registry, tier, sample)
            self.assertEqual(result['precision'], precision)
            points = result['forecast']
            self.assertEqual(len(points), 24)
            for i, point in enumerate(points):
                self.assertEqual(datetime.fromisoformat(point['hour_start']), sample[0] + timedelta(hours=i))
                self.assertGreaterEqual(point['kwh'], 0)
        client = load_clients(ROOT / 'data30', [1])[0][0]
        with np.load(release / 'v1/source_weights.npz') as model:
            expected = predictions(unflatten(model['weights']), client, 'test')[0]
        np.testing.assert_allclose([p['kwh'] for p in points], expected, atol=1e-5)
        with tempfile.TemporaryDirectory() as temporary:
            copy = Path(temporary) / 'release'
            shutil.copytree(release, copy, ignore=shutil.ignore_patterns('run.lock'))
            variants = json.loads(registry.read_text(encoding='utf-8'))['versions'][0]['variants']
            (copy / variants['int8']['file']).unlink()
            _, selection = load_for_device(copy / 'registry.json', 'medium', prefer='int8')
            self.assertEqual(selection['precision'], 'fp32')
            self.assertTrue(selection['rejected'])
            with self.assertRaises(NoEligibleModel):
                load_for_device(copy / 'registry.json', 'low')
