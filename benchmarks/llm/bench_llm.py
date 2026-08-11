# Paired speed harness at LLM prefill geometries (causal, GQA). Baselines get
# pre-expanded KV outside the timed region; qflash runs native GQA.
import argparse
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))

import torch
import triton

from qflash.kernel_llm import qflash_llm, qflash_llm_kernel
from qflash.timing import paired
from baselines import ALL

GEOS = {
    'qwen3':   (16, 8, 128),
    'llama8b': (32, 8, 128),
    'llama1b': (32, 8, 64),
}


def candidates(D):
    tiles = [(64, 64), (128, 64), (64, 128)] if D >= 128 else [(64, 64), (128, 64), (32, 64)]
    return [(bm, bn, w, s, mn) for bm, bn in tiles for w in [4, 8]
            for s in [2, 3] for mn in [None, 192]]


def pin(kern, c):
    bm, bn, w, s, mn = c
    kw = dict(num_warps=w, num_stages=s)
    if mn:
        kw['maxnreg'] = mn
    kern.configs = [triton.Config({'BLOCK_M': bm, 'BLOCK_N': bn}, **kw)]
    kern.cache.clear()


def coarse(kern, f, D, top=3):
    out = []
    for c in candidates(D):
        try:
            pin(kern, c)
            f()
            out.append((statistics.median([f() for _ in range(3)]), c))
        except Exception:
            continue
    out.sort(key=lambda x: x[0])
    return [c for _, c in out[:top]]


def duel(kq, fq, kr, fr, D, reps):
    sq, sr = coarse(kq, fq, D), coarse(kr, fr, D)
    if not sq or not sr:
        return None
    pin(kr, sr[0])
    fr()
    bq = min(sq, key=lambda c: (pin(kq, c), fq(),
                                statistics.median(paired(fq, fr, 9)[2]))[-1])
    pin(kq, bq)
    fq()
    br = max(sr, key=lambda c: (pin(kr, c), fr(),
                                statistics.median(paired(fq, fr, 9)[2]))[-1])
    pin(kq, bq)
    pin(kr, br)
    fq()
    fr()
    a, b, d = paired(fq, fr, reps)
    return {'q_us': statistics.median(a) * 1000, 'r_us': statistics.median(b) * 1000,
            'pct': statistics.median(d) / statistics.median(b) * 100,
            'wins': sum(1 for x in d if x < 0), 'reps': reps,
            'qcfg': str(bq), 'rcfg': str(br)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--geos', default='qwen3,llama8b,llama1b')
    ap.add_argument('--seqs', default='512,1024,2048,4096')
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--reps', type=int, default=21)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    if args.out is None:
        dev = ''.join(c for c in torch.cuda.get_device_name(0).split()[-1] if c.isalnum())
        d = os.path.join(ROOT, 'benchmarks', dev)
        os.makedirs(d, exist_ok=True)
        args.out = os.path.join(d, 'bench_llm.json')

    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for g in args.geos.split(','):
        Hq, Hkv, D = GEOS[g.strip()]
        for N in [int(s) for s in args.seqs.split(',')]:
            Z = args.batch
            torch.manual_seed(199)
            q = (torch.rand(Z, Hq, N, D, device='cuda', dtype=torch.float16) * 8 - 4)
            k = (torch.rand(Z, Hkv, N, D, device='cuda', dtype=torch.float16) * 8 - 4)
            v = (torch.rand(Z, Hkv, N, D, device='cuda', dtype=torch.float16) * 8 - 4)
            ke, ve = k.repeat_interleave(Hq // Hkv, 1), v.repeat_interleave(Hq // Hkv, 1)
            fq = lambda: qflash_llm.forward(q, k, v, is_causal=True,
                                            return_mode='latency')
            best = {}
            for name, mod in ALL.items():
                f = lambda mod=mod: mod.forward(q, ke, ve, is_causal=True,
                                                return_mode='latency')
                try:
                    cb = coarse(mod.kernels[0], f, D, top=1)
                    if cb:
                        pin(mod.kernels[0], cb[0])
                        best[name] = statistics.median([f() for _ in range(3)])
                except Exception:
                    continue
            if not best:
                continue
            rival = min(best, key=lambda n: best[n])
            rf = ALL[rival].forward
            fr = lambda: rf(q, ke, ve, is_causal=True, return_mode='latency')
            r = duel(qflash_llm_kernel, fq, ALL[rival].kernels[0], fr, D, args.reps)
            if r is None:
                continue
            # what native GQA saves over running qflash on the expanded KV
            fe = lambda: qflash_llm.forward(q, ke, ve, is_causal=True,
                                            return_mode='latency')
            fe()
            r['q_expanded_us'] = statistics.median([fe() for _ in range(5)]) * 1000
            r.update(geo=g, N=N, batch=Z, rival=rival)
            results[f'{g}|N{N}|b{Z}'] = r
            print(f'{g:<8} N={N:<5} b={Z:<3} qflash {r["q_us"]:9.3f}us '
                  f'(확장KV {r["q_expanded_us"]:9.3f})  vs {rival:<11}'
                  f'{r["r_us"]:9.3f}us  {r["pct"]:+7.2f}%  wins {r["wins"]:>2}/{r["reps"]}',
                  flush=True)
            del q, k, v, ke, ve
            torch.cuda.empty_cache()
            json.dump(results, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
