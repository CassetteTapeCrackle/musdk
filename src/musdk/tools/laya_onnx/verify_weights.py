# ruff: noqa
# Vendored from github.com/gqgs/laya-onnx (Apache-2.0); see LICENSE.
"""Check and restore exported linear constants directly from the checkpoint.

An independent checkpoint audit catches damaged constants from the numerical
conversion toolchain before quantization.
"""
import json
import os
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')
from pathlib import Path
import numpy as np
import onnx
from safetensors.numpy import load_file


def verify(path, checkpoint):
    weights = load_file(str(checkpoint))
    graph = onnx.load(str(path))
    initializers = {x.name: x for x in graph.graph.initializer}
    checked, repaired = [], []
    for name, tensor in initializers.items():
        if name in weights:
            expected = weights[name].astype(np.float32)
            if not np.array_equal(onnx.numpy_helper.to_array(tensor), expected):
                tensor.CopyFrom(onnx.numpy_helper.from_array(expected, name))
                repaired.append(name)
            checked.append(name)
    for node in graph.graph.node:
        if node.op_type != 'MatMul' or node.input[1] not in initializers:
            continue
        module = node.name.removesuffix('/MatMul').strip('/').replace('/', '.')
        if module.startswith('layers.'):
            module = 'head.' + module
        if module.startswith('scorer.scorer.'):
            module = module.removeprefix('scorer.')
        key = module + ('.in_proj_weight' if module.endswith('.self_attn') else '.weight')
        key = key.replace('.self_attn.in_proj.weight', '.self_attn.in_proj_weight')
        if key not in weights:
            raise ValueError(f'Unrecognized linear weight: {node.name}')
        tensor = initializers[node.input[1]]
        expected = np.ascontiguousarray(weights[key].astype(np.float32).T)
        if not np.array_equal(onnx.numpy_helper.to_array(tensor), expected):
            tensor.CopyFrom(onnx.numpy_helper.from_array(expected, tensor.name))
            repaired.append(key)
        checked.append(key)
    if repaired:
        onnx.save(graph, str(path))
    report = {'checked': len(checked), 'restored_from_checkpoint': repaired}
    print(report, flush=True)
    Path('weight-validation.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    verify('reference/model.onnx', 'model.safetensors')
