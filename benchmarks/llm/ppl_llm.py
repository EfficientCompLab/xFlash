# End-to-end quality: WikiText-2 perplexity with prefill attention routed
# through each kernel (decode/q_len==1 calls, if any, stay on SDPA).
import argparse
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))

import torch
import torch.nn.functional as F

from qflash.kernel_llm import qflash_llm
from baselines import ALL

ORIG_SDPA = F.scaled_dot_product_attention


def make_router(fn, calls=None):
    # route prefill self-attention; anything unusual falls back to SDPA
    def routed(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
               scale=None, **kw):
        if attn_mask is not None or not is_causal or q.shape[2] == 1 \
                or q.shape[2] != k.shape[2]:
            return ORIG_SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                             is_causal=is_causal, scale=scale, **kw)
        if calls is not None:
            calls[0] += 1
        return fn(q, k, v, scale).to(q.dtype)
    return routed


def backend_fn(name, cal=None, layer_ctr=None):
    if name in ('qflash', 'qflash_head', 'qflash_block'):
        gr = name.split('_')[1] if '_' in name else 'tensor'
        return lambda q, k, v, s: qflash_llm.forward(q, k, v, is_causal=True,
                                                     scale=s, granularity=gr)
    if name == 'qflash_cal':
        def f(q, k, v, s):
            i = layer_ctr[0]
            layer_ctr[0] = (i + 1) % len(cal)
            return qflash_llm.forward(q, k, v, is_causal=True, scale=s, scales=cal[i])
        return f
    mod = ALL[name]

    def f(q, k, v, s):
        # transformers >= 5 hands SDPA unexpanded KV (enable_gqa); the
        # baselines have no GQA support, so expand outside the kernel
        g = q.shape[1] // k.shape[1]
        if g > 1:
            k = k.repeat_interleave(g, 1)
            v = v.repeat_interleave(g, 1)
        return mod.forward(q, k, v, is_causal=True, scale=s, return_mode='output')
    return f


@torch.no_grad()
def perplexity(model, chunks, fn=None, desc=''):
    calls = [0]
    F.scaled_dot_product_attention = make_router(fn, calls) if fn else ORIG_SDPA
    try:
        nll, count = 0.0, 0
        for i, ids in enumerate(chunks):
            logits = model(ids).logits.float()
            loss = F.cross_entropy(logits[0, :-1], ids[0, 1:], reduction='sum')
            nll += loss.item()
            count += ids.shape[1] - 1
            if (i + 1) % 20 == 0:
                print(f'    {desc} {i + 1}/{len(chunks)} ppl so far '
                      f'{math.exp(nll / count):.3f}', flush=True)
    finally:
        F.scaled_dot_product_attention = ORIG_SDPA
    return math.exp(nll / count), calls[0]


@torch.no_grad()
def calibrate(model, chunks):
    # per-layer static (q, smoothed-k, v) amax over the calibration chunks
    stats = {}
    idx = [0]

    def spy(q, k, v, *a, **kw):
        if q.shape[2] > 1:
            i = idx[0]
            idx[0] += 1
            ks = k - k.mean(dim=2, keepdim=True)
            cur = (q.abs().amax().item(), ks.abs().amax().item(),
                   v.abs().amax().item())
            old = stats.get(i, (0.0, 0.0, 0.0))
            stats[i] = tuple(max(a, b) for a, b in zip(old, cur))
        return ORIG_SDPA(q, k, v, *a, **kw)

    F.scaled_dot_product_attention = spy
    try:
        for ids in chunks:
            idx[0] = 0
            model(ids)
    finally:
        F.scaled_dot_product_attention = ORIG_SDPA
    return [tuple(s / 127 for s in stats[i]) for i in sorted(stats)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3-0.6B')
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--max-chunks', type=int, default=0)
    ap.add_argument('--backends', default='sdpa,qflash,qflash_cal,intfa_full,intfa_half')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    if a.out is None:
        dev = ''.join(c for c in torch.cuda.get_device_name(0).split()[-1] if c.isalnum())
        d = os.path.join(ROOT, 'benchmarks', dev)
        os.makedirs(d, exist_ok=True)
        a.out = os.path.join(d, f'ppl_{a.model.split("/")[-1]}.json')

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.float16, device_map='cuda', attn_implementation='sdpa')
    model.eval()

    def chunked(split):
        text = '\n\n'.join(t for t in load_dataset(
            'Salesforce/wikitext', 'wikitext-2-raw-v1', split=split)['text'] if t.strip())
        ids = tok(text, return_tensors='pt').input_ids
        n = ids.shape[1] // a.chunk
        return [ids[:, i * a.chunk:(i + 1) * a.chunk].cuda() for i in range(n)]

    chunks = chunked('test')
    if a.max_chunks:
        chunks = chunks[:a.max_chunks]
    print(f'{a.model}: {len(chunks)} chunks x {a.chunk} tokens', flush=True)

    cal, ctr = None, [0]
    results = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name in a.backends.split(','):
        if name == 'qflash_cal':
            cal = calibrate(model, chunked('train')[:8])
            print(f'  calibrated {len(cal)} layers on 8 train chunks', flush=True)
        fn = None if name == 'sdpa' else backend_fn(name, cal, ctr)
        ppl, routed = perplexity(model, chunks, fn, name)
        results[name] = {'ppl': round(ppl, 4), 'routed_calls': routed,
                         'chunk': a.chunk, 'n_chunks': len(chunks)}
        print(f'  {name:<11} ppl {ppl:.4f}  (routed {routed} prefill calls)',
              flush=True)
        json.dump(results, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
