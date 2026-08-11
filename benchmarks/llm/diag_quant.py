# Stage-wise error decomposition on real LLM operands: which quantization step
# (input grid, integer softmax, int8 output grid) dominates, and how wide the
# per-head amax spread is that per-tensor scales must absorb.
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))

import torch
import torch.nn.functional as F

from acts_llm import capture, sqnr, EVAL_TEXT
from qflash.kernel_llm import qflash_llm


def q8(t, s):
    return (torch.clamp(torch.round(t / s), -128, 127) * s).to(t.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3-0.6B')
    ap.add_argument('--seq', type=int, default=512)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE', '1')

    if a.out is None:
        dev = ''.join(c for c in torch.cuda.get_device_name(0).split()[-1] if c.isalnum())
        a.out = os.path.join(ROOT, 'benchmarks', dev,
                             f'diag_{a.model.split("/")[-1]}.json')

    _, n_layers = capture(a.model, EVAL_TEXT, 128, layers=set())
    layers = {0, n_layers // 2, n_layers - 1}
    ev, _ = capture(a.model, EVAL_TEXT, a.seq, layers)
    results = {}
    for li in sorted(layers):
        q, k, v = ev[li]
        g = q.shape[1] // k.shape[1]
        ke, ve = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
        ref = F.scaled_dot_product_attention(q.float(), ke.float(), ve.float(),
                                             is_causal=True)
        row = {'layer': li, 'shape': list(q.shape)}
        for nm, t in [('q', q), ('k', k), ('v', v)]:
            ph = t.abs().amax(dim=(0, 2, 3))
            row[f'{nm}_amax'] = t.abs().amax().item()
            row[f'{nm}_head_spread'] = (ph.max() / ph.min()).item()
            row[f'{nm}_tensor_sqnr'] = sqnr(q8(t, t.abs().amax() / 127), t.float())
        # [1] inputs on the per-tensor int8 grid, everything else exact fp32
        qd = q8(q, q.abs().amax() / 127).float()
        kd = q8(ke, k.abs().amax() / 127).float()
        vd = q8(ve, v.abs().amax() / 127).float()
        o = F.scaled_dot_product_attention(qd, kd, vd, is_causal=True)
        row['stage_inputs'] = sqnr(o, ref)
        # [2] + int8 output grid (the kernel's o_scale release)
        row['stage_inputs_out8'] = sqnr(q8(o, (v.abs().amax() / 127).float()), ref)
        # [3] full integer kernel (adds integer softmax + int8 P)
        row['stage_kernel'] = sqnr(qflash_llm.forward(q, k, v, is_causal=True), ref)
        row['stage_kernel_nosmooth'] = sqnr(
            qflash_llm.forward(q, k, v, is_causal=True, smooth_k=False), ref)
        # [4] per-head scales instead of per-tensor, rest exact
        qh = q8(q, q.abs().amax(dim=(0, 2, 3), keepdim=True) / 127).float()
        kh = q8(ke, ke.abs().amax(dim=(0, 2, 3), keepdim=True) / 127).float()
        vh = q8(ve, ve.abs().amax(dim=(0, 2, 3), keepdim=True) / 127).float()
        row['stage_perhead'] = sqnr(
            F.scaled_dot_product_attention(qh, kh, vh, is_causal=True), ref)
        # [5] per-head inputs + per-head int8 output grid
        oh = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        row['stage_perhead_out8'] = sqnr(
            q8(oh, ve.abs().amax(dim=(0, 2, 3), keepdim=True).float() / 127), ref)
        # fp16 attention = the attainable ceiling on these operands
        row['fp16_ceiling'] = sqnr(
            F.scaled_dot_product_attention(q, ke, ve, is_causal=True), ref)
        results[f'L{li}'] = row
        print(f'L{li:<3} amax q/k/v {row["q_amax"]:.1f}/{row["k_amax"]:.1f}/'
              f'{row["v_amax"]:.1f}  head-spread {row["q_head_spread"]:.1f}/'
              f'{row["k_head_spread"]:.1f}/{row["v_head_spread"]:.1f}', flush=True)
        print(f'     inputs {row["stage_inputs"]:6.2f}  +out8 {row["stage_inputs_out8"]:6.2f}  '
              f'kernel {row["stage_kernel"]:6.2f}  perhead {row["stage_perhead"]:6.2f}  '
              f'+out8 {row["stage_perhead_out8"]:6.2f}  fp16 {row["fp16_ceiling"]:6.2f}',
              flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
