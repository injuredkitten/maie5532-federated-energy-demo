"""Check the deployed graphs against independent floating and integer arithmetic."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

from engine import flatten, initial_model, predict
from energy_fl.inference import export_pair, load_model


@unittest.skipUnless(find_spec('onnx') and find_spec('onnxruntime'), 'requires deployment extras')
class InferenceTests(unittest.TestCase):
    def test_integer_kernels_and_saturation_on_heldout_inputs(self):
        import onnx
        from onnx.numpy_helper import to_array

        rng = np.random.default_rng(23)
        samples = rng.normal(size=(90, 52)).astype('f4')
        weights = initial_model(11)
        weights[1][:] = rng.normal(0, 0.18, size=32)
        weights[3][:] = rng.normal(0, 0.12, size=24)
        # Varying batch size and out-of-calibration inputs exercise both saturation limits.
        x = rng.normal(size=(7, 52)).astype('f4')
        x[:2] *= 15
        with tempfile.TemporaryDirectory() as folder:
            files = export_pair(flatten(weights), samples, folder)
            ref = load_model(files['fp32'])
            np.testing.assert_allclose(ref(x), predict(weights, x), rtol=1e-5, atol=1e-6)
            encoded = files['int8'].read_bytes()
            graph = onnx.load_from_string(encoded).graph
            ops = [op.op_type for op in graph.node]
            self.assertEqual(ops.count('MatMulInteger'), 2)
            self.assertFalse({'MatMul', 'Gemm'}.intersection(ops))
            v = {w.name: to_array(w) for w in graph.initializer}
            for layer in (1, 2):
                self.assertEqual(v[f'w{layer}'].dtype, np.int8)
                self.assertEqual(v[f'b{layer}'].dtype, np.int32)

            def qcenter(floating, scale, zero):
                q = np.clip(np.rint(floating / scale) + zero, 0, 255)
                return q.astype('i4') - np.int32(zero)

            hidden = (qcenter(x, v['xs'], v['xz']) @ v['w1'] + v['b1']).astype('f4') * v['s1']
            output = (qcenter(hidden, v['hs'], v['hz']) @ v['w2'] + v['b2']).astype('f4') * v['s2']
            integer = load_model(encoded)
            np.testing.assert_allclose(integer(x), output, rtol=1e-6, atol=1e-6)
            np.testing.assert_array_equal(integer(x[3:4]), integer(x)[3:4])

    def test_invalid_calibration_preserves_existing_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            model = flatten(initial_model(4))
            paths = export_pair(model, np.zeros((1, 52), 'f4'), folder)
            before = {path: path.read_bytes() for path in paths.values()}
            with self.assertRaisesRegex(ValueError, 'calibration'):
                export_pair(model, np.full((1, 52), np.nan), folder)
            self.assertEqual(before, {path: path.read_bytes() for path in Path(folder).iterdir()})
