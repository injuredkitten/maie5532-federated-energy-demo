import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

from energy_fl.deployment import NoEligibleModel, load_for_device


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / 'registry.json'
        self.versions = []
        self.add_version('v1')

        def load_model(payload):
            if payload.endswith(b'!'):
                raise RuntimeError('Unavailable runtime kernel')
            return lambda x: np.zeros((len(x), 24), dtype=np.float32)

        runtime = patch.dict(sys.modules, {'energy_fl.inference': SimpleNamespace(load_model=load_model)})
        runtime.start()
        self.addCleanup(runtime.stop)

    def add_version(self, name):
        variants = {}
        folder = self.root / name
        folder.mkdir()
        for key, size in [('fp32', 10000), ('int8', 4000)]:
            payload = bytes(size)
            path = folder / f'{key}.onnx'
            path.write_bytes(payload)
            variants[key] = {'file': path.relative_to(self.root).as_posix(),
                             'size_bytes': size, 'sha256': hashlib.sha256(payload).hexdigest(),
                             'memory_mib': 100, 'p95_ms': 0.5, 'validation_mae': 0.5}
        self.versions.insert(0, {'version': name, 'variants': variants})
        self.save()
        return variants

    def save(self):
        self.path.write_text(json.dumps({'schema_version': 1, 'versions': self.versions}))

    def test_versioned_fallback_after_integrity_and_runtime_failures(self):
        new = self.add_version('v2')
        path = self.root / new['int8']['file']
        path.write_bytes(b'x' * new['int8']['size_bytes'])
        path = self.root / new['fp32']['file']
        payload = b'!' * new['fp32']['size_bytes']
        path.write_bytes(payload)
        new['fp32']['sha256'] = hashlib.sha256(payload).hexdigest()
        self.save()

        predict, assignment = load_for_device(self.path, 'medium', prefer='int8')
        self.assertEqual(('v1', 'int8'), (assignment['version'], assignment['precision']))
        failures = assignment['rejected']
        self.assertIn('SHA-256', failures[0]['reason'])
        self.assertIn('kernel', failures[1]['reason'])
        self.assertEqual(predict(np.zeros((2, 52), dtype='f4')).shape, (2, 24))

    def test_same_version_fp32_fallback_respects_storage_budget(self):
        self.versions[0]['variants']['int8']['validation_mae'] = 0.55
        self.save()
        _, assignment = load_for_device(self.path, 'medium', prefer='int8')
        self.assertEqual(assignment['precision'], 'fp32')
        with self.assertRaises(NoEligibleModel) as failure:
            load_for_device(self.path, 'low')
        self.assertIn('+3%', failure.exception.rejected[0]['reason'])
        self.assertIn('8192', failure.exception.rejected[1]['reason'])

    def test_memory_and_latency_budgets_are_independent(self):
        self.versions[0]['variants']['int8']['memory_mib'] = 150
        self.versions[0]['variants']['fp32']['p95_ms'] = 5
        self.save()
        _, assignment = load_for_device(self.path, 'high', max_p95_ms=1)
        self.assertEqual(assignment['precision'], 'int8')
        with self.assertRaises(NoEligibleModel) as failure:
            load_for_device(self.path, 'high', max_p95_ms=1, max_memory_mib=125)
        self.assertIn('p95', failure.exception.rejected[0]['reason'])
        self.assertIn('RSS', failure.exception.rejected[1]['reason'])
        with self.assertRaises(ValueError):
            load_for_device(self.path, 'high', max_p95_ms=float('nan'))
