# ruff: noqa
# Vendored from github.com/gqgs/laya-onnx (Apache-2.0); see LICENSE.
"""Export the complete Laya decision model; run from this directory."""
import argparse
import os
os.environ.setdefault('PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION', 'python')
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent / 'source'))
from rl_common import DecisionModel, build_sequence, QTYPES

ROOT = Path(__file__).parent
NAMES = ['input_ids', 'attention_mask', 'marker_pos', 'marker_mask', 'qtype']


class ExportAttention(torch.nn.Module):
    """Equivalent MHA with explicit dynamic B/S dimensions for legacy ONNX."""
    def __init__(self, original):
        super().__init__()
        self.in_proj = torch.nn.Linear(original.embed_dim, 3 * original.embed_dim)
        self.in_proj.weight = original.in_proj_weight
        self.in_proj.bias = original.in_proj_bias
        self.out_proj = original.out_proj
        self.num_heads = original.num_heads
        self.head_dim = original.head_dim
        self.batch_first = True
        self.in_proj_bias = original.in_proj_bias
        self._qkv_same_embed_dim = True

    def forward(self, query, key, value, key_padding_mask=None, **kwargs):
        b, s, d = query.shape
        qkv = self.in_proj(query).reshape(b, s, 3, self.num_heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        scores = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        if key_padding_mask is not None:
            scores = scores + key_padding_mask[:, None, None, :]
        h = torch.matmul(torch.softmax(scores, dim=-1), v)
        h = h.transpose(1, 2).reshape(b, s, d)
        return self.out_proj(h), None


def load_model():
    cfg = json.loads((ROOT / 'source/rl_agent_config.json').read_text())
    ecfg = AutoConfig.from_pretrained(ROOT / 'source/encoder')
    ecfg.reference_compile = False
    # Preserve the v5 config's rotary settings when using Transformers 4.57.
    ecfg.global_rope_theta = 160000.0
    ecfg.local_rope_theta = 10000.0
    model = DecisionModel(AutoModel.from_config(ecfg, attn_implementation='eager'),
                          cfg['head_layers'], len(cfg['act_costs']) + 1)
    model.load_state_dict(load_file(str(ROOT / 'model.safetensors')), strict=True)
    return model.eval()


def examples():
    tok = AutoTokenizer.from_pretrained(ROOT / 'source/tokenizer')
    cases = [
        ('We were billed twice. Please refund the duplicate charge.',
         {'t': 'choice', 'ins': 'Which department should handle this request?',
          'crit': {'billing': 'payments and refunds', 'technical': 'bugs and outages', 'sales': 'pricing'}}),
        ('I will cancel my subscription if this is not fixed today.',
         {'t': 'noul', 'ins': 'Does the customer threaten to cancel?', 'crit': None}),
        ('The application is down and our entire team is blocked.',
         {'t': 'score', 'ins': 'How urgent is this request?', 'crit': ['not urgent', 'soon', 'critical']}),
        ('Ordinary background information. ' * 200,
         {'t': 'choice', 'ins': 'Select the best category.', 'crit': {str(i): f'category {i}' for i in range(7)}}),
    ]
    encoded = []
    for state, question in cases:
        ids, markers = build_sequence(tok, state, question, 512, 192)
        encoded.append((ids, markers, QTYPES[question['t']]))
    batches = [[encoded[0]], [encoded[1]], encoded[:3], [encoded[3]]]
    for batch in batches:
        b, s, k = len(batch), max(len(x[0]) for x in batch), max(len(x[1]) for x in batch)
        ids = torch.full((b, s), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((b, s), dtype=torch.long)
        pos = torch.zeros((b, k), dtype=torch.long)
        mask = torch.zeros((b, k), dtype=torch.bool)
        for i, (tokens, markers, _) in enumerate(batch):
            ids[i, :len(tokens)] = torch.tensor(tokens)
            att[i, :len(tokens)] = 1
            pos[i, :len(markers)] = torch.tensor(markers)
            mask[i, :len(markers)] = True
        yield (ids, att, pos, mask, torch.tensor([x[2] for x in batch]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=['export', 'quantize', 'validate'])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    out = ROOT / 'web/public/models'
    out.mkdir(parents=True, exist_ok=True)
    fp32 = ROOT / 'reference/model.onnx'
    fp32.parent.mkdir(parents=True, exist_ok=True)
    if args.step == 'export':
        print('Loading complete model', flush=True)
        model = load_model()
        for layer in model.head.layers:
            layer.self_attn = ExportAttention(layer.self_attn)
        inputs = next(examples())
        axes = {n: {0: 'batch', 1: 'sequence' if n in NAMES[:2] else 'options'} for n in NAMES[:4]}
        axes.update(qtype={0: 'batch'}, logits={0: 'batch', 1: 'options'}, act_logits={0: 'batch'})
        print('Exporting dynamic ONNX opset 17', flush=True)
        with torch.no_grad():
            torch.onnx.export(model, inputs, str(fp32), dynamo=False,
                              opset_version=17, input_names=NAMES,
                              output_names=['logits', 'act_logits'], dynamic_axes=axes)
        del model
        gc.collect()
        from verify_weights import verify
        verify(fp32, ROOT / 'model.safetensors')
        print('Export complete', flush=True)
    elif args.step == 'quantize':
        from quantize_weights import quantize
        print('Quantizing MatMul weights only to 8 bits, block size 32', flush=True)
        quantize(fp32, out / 'model_int8.onnx')
        print('Quantization complete', flush=True)
    else:
        import onnx
        import onnxruntime as ort
        model = load_model()
        batches = list(examples())
        cfg = json.loads((ROOT / 'source/rl_agent_config.json').read_text())
        with torch.no_grad():
            refs = [[v.numpy() for v in model(*batch)] for batch in batches]
        fixtures = []
        for batch, ref in zip(batches, refs):
            fixtures.append({'inputs': {n: v.tolist() for n, v in zip(NAMES, batch)},
                             'logits': ref[0].tolist(), 'act_logits': ref[1].tolist()})
        (ROOT / 'validation-fixtures.json').write_text(json.dumps(fixtures, indent=2) + '\n')
        del model
        gc.collect()
        report = {}
        for name in ['model.onnx', 'model_int8.onnx']:
            print('Checking', name, flush=True)
            path = fp32 if name == 'model.onnx' else out / name
            onnx.checker.check_model(str(path))
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            session = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
            rows = []
            for batch, ref in zip(batches, refs):
                feeds = {n: v.numpy() for n, v in zip(NAMES, batch)}
                got = session.run(None, feeds)
                errors = [float(np.max(np.abs(a-b))) for a,b in zip(got, ref)]
                assert all(np.isfinite(v).all() for v in got)
                if name == 'model.onnx':
                    for a,b in zip(got, ref):
                        np.testing.assert_allclose(a, b, atol=2e-4, rtol=2e-4)
                agree = bool(np.array_equal(got[0].argmax(-1), ref[0].argmax(-1)))
                probability_errors = []
                for r in range(len(batch[0])):
                    k = int(batch[3][r].sum())
                    qt = int(batch[4][r])
                    from rl_common import temp_bucket
                    temp = cfg['temperature_by_options'].get(temp_bucket(qt, k), cfg['temperature'][qt])
                    def probabilities(z):
                        z = z[:k] / temp
                        p = np.exp(z - z.max())
                        return p / p.sum()
                    probability_errors.append(float(np.max(np.abs(probabilities(got[0][r]) - probabilities(ref[0][r])))))
                assert agree, 'Top option changed'
                assert max(probability_errors) < 0.02, 'Probability drift exceeds 0.02'
                rows.append({'shape': list(batch[0].shape), 'options': batch[2].shape[1],
                             'max_abs_error': errors, 'same_choices': agree,
                             'max_probability_error': max(probability_errors)})
                print(rows[-1], flush=True)
            report[name] = {'bytes': path.stat().st_size, 'cases': rows}
            del session
            gc.collect()
        (ROOT / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
