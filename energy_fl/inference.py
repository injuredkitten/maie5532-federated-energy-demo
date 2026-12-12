"""Export and run the 52→32→24 energy forecaster on the CPU.

Both variants accept locally normalized FP32 features and return normalized
24-hour forecasts. Household scaling stays outside the deployable artifact.
"""
from pathlib import Path
import tempfile

import numpy as np

from engine import PARAMETERS, SHAPES, unflatten


def _activation_range(samples):
    # Including real zero gives ReLU outputs an unsigned zero point of zero.
    lo = min(0.0, float(samples.min()))
    hi = max(0.0, float(samples.max()))
    scale = np.float32(max((hi - lo) / 255, 1e-12))
    zero = np.uint8(np.clip(np.rint(-lo / float(scale)), 0, 255))
    return scale, zero


def _quantized_layer(weight, bias, activation_scale):
    # U8 × S8 with reduced-range signed weights avoids pairwise saturation
    # in x86 kernels that accumulate adjacent products in a signed 16-bit lane.
    weight_scale = np.max(np.abs(weight.astype('f8')), axis=0) / 63
    # Reserve headroom for the dot product even for nearly constant channels.
    bias_floor = np.abs(bias.astype('f8')) / (float(activation_scale) * 2**30)
    weight_scale = np.maximum(np.maximum(weight_scale, bias_floor), 1e-12)
    scales = (weight_scale * float(activation_scale)).astype('f4')
    if not (np.isfinite(scales) & (scales > 0)).all():
        raise ValueError('Model exceeds the representable quantization range')
    qweight = np.clip(np.rint(weight / weight_scale), -63, 63).astype('i1')
    qbias = np.rint(bias.astype('f8') / scales).astype('i4')
    return qweight, qbias, scales


def _make_graph(weights, calibration, precision):
    from onnx import TensorProto, checker, helper, numpy_helper

    w1, b1, w2, b2 = weights
    values = {}
    node = helper.make_node
    if precision == 'fp32':
        values.update(w1=w1, b1=b1, w2=w2, b2=b2)
        nodes = [
            node('Gemm', ['features', 'w1', 'b1'], ['linear']),
            node('Relu', ['linear'], ['hidden']),
            node('Gemm', ['hidden', 'w2', 'b2'], ['forecast']),
        ]
    else:
        hidden = np.maximum(calibration @ w1 + b1, 0)
        if not np.isfinite(hidden).all():
            raise ValueError('Nonfinite hidden activations during calibration')
        xs, xz = _activation_range(calibration)
        hs, hz = _activation_range(hidden)
        qw1, qb1, s1 = _quantized_layer(w1, b1, xs)
        qw2, qb2, s2 = _quantized_layer(w2, b2, hs)
        values.update(xs=xs, xz=xz, hs=hs, hz=hz, wz=np.int8(0),
                      w1=qw1, b1=qb1, s1=s1, w2=qw2, b2=qb2, s2=s2)
        nodes = [
            node('QuantizeLinear', ['features', 'xs', 'xz'], ['qx']),
            node('MatMulInteger', ['qx', 'w1', 'xz', 'wz'], ['dot1']),
            node('Add', ['dot1', 'b1'], ['acc1']),
            node('Cast', ['acc1'], ['f1'], to=TensorProto.FLOAT),
            node('Mul', ['f1', 's1'], ['hidden']),
            # The UINT8 conversion saturates negative values at zero (ReLU).
            node('QuantizeLinear', ['hidden', 'hs', 'hz'], ['qh']),
            node('MatMulInteger', ['qh', 'w2', 'hz', 'wz'], ['dot2']),
            node('Add', ['dot2', 'b2'], ['acc2']),
            node('Cast', ['acc2'], ['f2'], to=TensorProto.FLOAT),
            node('Mul', ['f2', 's2'], ['forecast']),
        ]
    graph = helper.make_graph(nodes, 'energy_forecast_' + precision,
        [helper.make_tensor_value_info('features', TensorProto.FLOAT, ['batch', SHAPES[0][0]])],
        [helper.make_tensor_value_info('forecast', TensorProto.FLOAT, ['batch', SHAPES[-1][0]])],
        [numpy_helper.from_array(np.asarray(value), name) for name, value in values.items()])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)],
                              ir_version=9, producer_name='energy_fl')
    checker.check_model(model)
    return model.SerializeToString()


def export_pair(vector, calibration_x, output_dir):
    """Build both artifacts from the same FP32 vector and representative features."""
    vector = np.asarray(vector, dtype='f4')
    x = np.asarray(calibration_x, dtype='f4')
    if vector.shape != (PARAMETERS,) or not np.isfinite(vector).all():
        raise ValueError('Expected a finite, flattened 2488-parameter model')
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != SHAPES[0][0] or not np.isfinite(x).all():
        raise ValueError('Expected finite calibration features of shape (n, 52), n >= 1')
    weights = unflatten(vector)
    graphs = {kind: _make_graph(weights, x, kind) for kind in ('fp32', 'int8')}
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {kind: folder / f'model_{kind}.onnx' for kind in graphs}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for kind, graph in graphs.items():
            (Path(temp) / paths[kind].name).write_bytes(graph)
        for path in paths.values():
            (Path(temp) / path.name).replace(path)
    return paths


def load_model(path):
    """Return a one-thread ONNX Runtime CPU predictor for a path or model bytes."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    source = path if isinstance(path, bytes) else str(path)
    session = ort.InferenceSession(source, sess_options=options, providers=['CPUExecutionProvider'])
    input_meta, = session.get_inputs()
    output_meta, = session.get_outputs()
    if (input_meta.name != 'features' or output_meta.name != 'forecast'
            or input_meta.type != 'tensor(float)' or output_meta.type != 'tensor(float)'
            or len(input_meta.shape) != 2 or input_meta.shape[1] != SHAPES[0][0]
            or len(output_meta.shape) != 2 or output_meta.shape[1] != SHAPES[-1][0]):
        raise ValueError('Unexpected energy forecasting model interface')

    def predict(features):
        return session.run(['forecast'], {'features': np.asarray(features, dtype='f4')})[0]
    return predict
