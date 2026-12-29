# ruff: noqa
# Vendored from github.com/gqgs/laya-onnx (Apache-2.0), block 64 / accuracy 4; see LICENSE.
"""Portable NumPy weight-only Q8 packing, with reconstruction error checks."""
from pathlib import Path
import json
import struct
import os
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def quantize(source, destination):
    model = onnx.load(str(source))
    weights = {w.name: w for w in model.graph.initializer}
    checkpoint = open('model.safetensors', 'rb')
    header_size = struct.unpack('<Q', checkpoint.read(8))[0]
    header = json.loads(checkpoint.read(header_size))
    def read_weight(key):
        spec = header[key]
        begin, end = spec['data_offsets']
        checkpoint.seek(8 + header_size + begin)
        dtype = {'F16': '<f2', 'F32': '<f4'}[spec['dtype']]
        return np.frombuffer(checkpoint.read(end-begin), dtype=dtype).reshape(spec['shape']).astype(np.float32)
    removed = set()
    added = []
    count = 0
    for node in model.graph.node:
        if node.op_type != 'MatMul' or node.input[1] not in weights:
            continue
        name = node.input[1]
        module = node.name.removesuffix('/MatMul').strip('/').replace('/', '.')
        if module.startswith('layers.'):
            module = 'head.' + module
        if module.startswith('scorer.scorer.'):
            module = module.removeprefix('scorer.')
        key = (module + '.weight').replace('.self_attn.in_proj.weight', '.self_attn.in_proj_weight')
        w = np.ascontiguousarray(read_weight(key).T)
        assert w.ndim == 2 and np.isfinite(w).all() and np.abs(w).max() < 1e4
        k, n = w.shape
        blocks = (k + 63) // 64
        transposed = np.zeros((n, blocks * 64), dtype=np.float32)
        transposed[:, :k] = w.T
        grouped = transposed.reshape(n, blocks, 64)
        scales = np.abs(grouped).max(axis=-1) / 127.0
        scales[scales == 0] = 1.0
        packed = (np.clip(np.rint(grouped / scales[:, :, None]), -127, 127) + 128).astype(np.uint8)
        restored = (packed.astype(np.float32) - 128) * scales[:, :, None]
        assert np.all(np.abs(restored - grouped) <= scales[:, :, None] * 0.501 + 1e-6)
        qname, sname = name + '_q8', name + '_scales'
        added.extend([numpy_helper.from_array(packed, qname), numpy_helper.from_array(scales, sname)])
        node.CopyFrom(helper.make_node('MatMulNBits', [node.input[0], qname, sname], list(node.output),
                                      name=node.name + '_Q8', domain='com.microsoft', K=k, N=n,
                                      bits=8, block_size=64, accuracy_level=4))
        removed.add(name)
        count += 1
    # Checkpoint embedding weights are already FP16: store them losslessly in that
    # form and cast to FP32 before Gather, saving ~98 MiB of download bandwidth.
    name = 'encoder.embeddings.tok_embeddings.weight'
    full = read_weight(name)
    half = full.astype(np.float16)
    assert np.array_equal(half.astype(np.float32), full)
    kept = []
    for tensor in model.graph.initializer:
        if tensor.name in removed:
            continue
        if tensor.name == name:
            kept.append(numpy_helper.from_array(half, name + '_fp16'))
        elif tensor.name in header:
            kept.append(numpy_helper.from_array(read_weight(tensor.name), tensor.name))
        else:
            copy = TensorProto()
            copy.CopyFrom(tensor)
            kept.append(copy)
    checkpoint.close()
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept + added)
    model.graph.node.insert(0, helper.make_node('Cast', [name + '_fp16'], [name], to=TensorProto.FLOAT,
                                               name='RestoreEmbeddingFloat32'))
    if not any(x.domain == 'com.microsoft' for x in model.opset_import):
        model.opset_import.append(helper.make_opsetid('com.microsoft', 1))
    onnx.save(model, str(destination))
    onnx.checker.check_model(str(destination))
    print(f'Quantized {count} MatMul weights; checked every reconstructed block', flush=True)


if __name__ == '__main__':
    quantize(Path('reference/model.onnx'), Path('web/public/models/model_int8.onnx'))
