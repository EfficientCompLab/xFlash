# Accuracy on real LLM attention operands, captured by intercepting SDPA calls
# (post-RoPE, post-QK-norm -- the tensors the kernel would actually receive).
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))

import torch
import torch.nn.functional as F

from qflash.kernel_llm import qflash_llm
from baselines import ALL

CAL_TEXT = ("The industrial revolution transformed manufacturing through "
            "mechanization, steam power, and the factory system. ") * 400
EVAL_TEXT = ("Photosynthesis converts light energy into chemical energy, "
             "producing glucose and oxygen from carbon dioxide and water. ") * 400


def capture(model_id, text, seq_len, layers):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map='cuda',
        attn_implementation='sdpa')
    model.eval()
    grabbed = {}
    calls = [0]
    orig = F.scaled_dot_product_attention

    def spy(q, k, v, *a, **kw):
        i = calls[0]
        calls[0] += 1
        if i in layers:
            grabbed[i] = (q.detach().clone(), k.detach().clone(), v.detach().clone())
        return orig(q, k, v, *a, **kw)

    ids = tok(text, return_tensors='pt').input_ids[:, :seq_len].cuda()
    F.scaled_dot_product_attention = spy
    try:
        with torch.no_grad():
            model(ids)
    finally:
        F.scaled_dot_product_attention = orig
    n_layers = calls[0]
    del model
    torch.cuda.empty_cache()
    return grabbed, n_layers


def sqnr(o, r):
    return (20 * torch.log10(torch.norm(r) / torch.norm(o.float() - r))).item()


def cossim(o, r):
    return F.cosine_similarity(o.float().flatten(), r.flatten(), dim=0).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3-0.6B')
    ap.add_argument('--seqs', default='512,1024,2048')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    if a.out is None:
        dev = ''.join(c for c in torch.cuda.get_device_name(0).split()[-1] if c.isalnum())
        d = os.path.join(ROOT, 'benchmarks', dev)
        os.makedirs(d, exist_ok=True)
        a.out = os.path.join(d, f'acts_{a.model.split("/")[-1]}.json')

    results = json.load(open(a.out)) if os.path.exists(a.out) else {}
    _, n_layers = capture(a.model, CAL_TEXT, 128, layers=set())
    layers = {0, n_layers // 2, n_layers - 1}
    for seq in [int(s) for s in a.seqs.split(',')]:
        cal, _ = capture(a.model, CAL_TEXT, seq, layers)
        ev, _ = capture(a.model, EVAL_TEXT, seq, layers)
        for li in sorted(layers):
            q, k, v = ev[li]
            g = q.shape[1] // k.shape[1]
            ke, ve = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
            ref = F.scaled_dot_product_attention(q.float(), ke.float(), ve.float(),
                                                 is_causal=True)
            cq, ck, cv = cal[li]
            ck = ck - ck.mean(dim=2, keepdim=True)  # calibrate on smoothed K
            CAL = ((cq.abs().amax() / 127).item(), (ck.abs().amax() / 127).item(),
                   (cv.abs().amax() / 127).item())
            row = {'model': a.model, 'seq': seq, 'layer': li,
                   'shape': list(q.shape), 'kv_heads': k.shape[1]}
            o = qflash_llm.forward(q, k, v, is_causal=True)
            row['qflash_dyn'] = sqnr(o, ref)
            row['qflash_dyn_cos'] = cossim(o, ref)
            o = qflash_llm.forward(q, k, v, is_causal=True, scales=CAL)
            row['qflash_cal'] = sqnr(o, ref)
            row['qflash_cal_cos'] = cossim(o, ref)
            o = qflash_llm.forward(q, k, v, is_causal=True, smooth_k=False)
            row['qflash_nosmooth'] = sqnr(o, ref)
            o = qflash_llm.forward(q, k, v, is_causal=True, granularity='head')
            row['qflash_head'] = sqnr(o, ref)
            o = qflash_llm.forward(q, k, v, is_causal=True, granularity='block')
            row['qflash_block'] = sqnr(o, ref)
            for nm, mod in ALL.items():
                try:
                    o = mod.forward(q, ke, ve, is_causal=True, return_mode='output')
                    row[nm] = sqnr(o, ref)
                except Exception as e:
                    row[nm] = None
            results[f'{a.model.split("/")[-1]}|s{seq}|L{li}'] = row
            print(f's{seq} L{li:<3} {tuple(q.shape)} qflash dyn {row["qflash_dyn"]:6.2f} '
                  f'cal {row["qflash_cal"]:6.2f} head {row["qflash_head"]:6.2f} '
                  f'blk {row["qflash_block"]:6.2f} | ' +
                  ' '.join(f'{n} {row[n]:.2f}' if row[n] else f'{n} -' for n in ALL),
                  flush=True)
            json.dump(results, open(a.out, 'w'), indent=1)
            del q, k, v, ke, ve, ref
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
