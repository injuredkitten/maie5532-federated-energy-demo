from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from energy_fl.benchmark import execute
from energy_fl.initialization import load_public_model, pretrain
from energy_fl.runner import run
from energy_fl.state import RunStore


class RunIntegrityTests(unittest.TestCase):
    def test_initializer_checks_source_exclusion_and_sidecar_ids(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = json.loads((repo / 'data_public' / 'manifest.json').read_text(encoding='utf-8'))
            source['clients'] = source['clients'][:1]
            client = source['clients'][0]
            household = client['id']
            shutil.copyfile(repo / 'data_public' / client['file'], root / client['file'])
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(source))
            excluded = root / 'exclude.json'
            artifact = root / 'public.npz'
            excluded.write_text(json.dumps({'dataset': source['dataset'], 'clients': [{'id': str(household)}]}))
            with self.assertRaisesRegex(ValueError, 'unique integer'):
                pretrain(root, excluded, artifact, epochs=1)
            federation = {'dataset': source['dataset'], 'clients': [{'id': 1}]}
            excluded.write_text(json.dumps(federation))
            client['id'] = str(household)
            manifest.write_text(json.dumps(source))
            with self.assertRaisesRegex(ValueError, 'unique integer'):
                pretrain(root, excluded, artifact, epochs=1)
            client['id'] = household
            manifest.write_text(json.dumps(source))
            with redirect_stdout(io.StringIO()):
                info = pretrain(root, excluded, artifact, epochs=1)
            _, validated = load_public_model(artifact, federation)
            self.assertEqual(validated['household_ids'], [household])
            for invalid in (['1'], [True], [household, household], {'unexpected': household}):
                with self.subTest(invalid=invalid):
                    artifact.with_suffix('.json').write_text(json.dumps({**info, 'household_ids': invalid}))
                    with self.assertRaisesRegex(ValueError, 'unique integer'):
                        load_public_model(artifact, federation)

    def test_duplicate_or_invalid_households_rejected_before_training_or_cache_reuse(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / 'cache'
            cache.mkdir()
            (cache / 'summary.json').write_text('{"status":"completed"}')
            entries = []
            for household in (1, 2, 3):
                path = root / f'home_{household}.npz'
                content = bytes([household])
                path.write_bytes(content)
                entries.append({'id': household, 'file': path.name,
                                'sha256': hashlib.sha256(content).hexdigest()})

            cfg = {'data': str(root), 'sigma': 4}
            for changes, error in (({'id': 1}, 'unique integer'), ({'id': True}, 'unique integer'),
                                   ({'id': '3'}, 'unique integer'),
                                   ({'file': './home_1.npz', 'sha256': entries[0]['sha256']},
                                    'distinct data files')):
                with self.subTest(changes=changes):
                    manifest = {'clients': [*entries[:2], {**entries[2], **changes}]}
                    (root / 'manifest.json').write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, error):
                        run(cfg, root / 'fresh', calibration={})
                    with self.assertRaisesRegex(ValueError, error):
                        execute(cache, cfg, {})
                    self.assertFalse((root / 'fresh' / 'checkpoint.npz').exists())

    def test_lost_checkpoint_cannot_clear_existing_private_run(self):
        for name in ('privacy_reservation.json', 'model_fp32.npz', 'summary.json'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / name
                path.write_bytes(b'prior state')
                for resume in (False, True):
                    with self.assertRaisesRegex(ValueError, 'without a checkpoint'):
                        run({'data': temporary, 'sigma': 4}, temporary, resume=resume, calibration={})
                self.assertEqual(path.read_bytes(), b'prior state')
                self.assertFalse((path.parent / 'checkpoint.npz').exists())

    def test_private_checkpoint_requires_valid_reservation_journal(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore(temporary)
            store.save(np.zeros(2), {'fingerprint': 'match', 'privacy_releases': 1})
            with self.assertRaisesRegex(ValueError, 'missing its privacy reservation'):
                store.load('match')
            store.journal.write_text(json.dumps({'fingerprint': 'match', 'reserved_count': False}))
            with self.assertRaisesRegex(ValueError, 'Invalid privacy reservation count'):
                store.load('match')
