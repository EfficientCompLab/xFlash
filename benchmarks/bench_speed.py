# Paired speed harness: each kernel gets its own config, close races are
# decided by interleaved paired deltas, and all timing is CUDA-graph amortized.
import argparse
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))

import torch
import triton

from qflash import qflash
from qflash.timing import paired
from baselines import ALL

WORKLOADS = {
    'A1': ('ViT-T',  1,  3, 197, 64),
    'A2': ('ViT-S',  1,  6, 197, 64),
    'A3': ('ViT-B',  1, 12, 197, 64),
    'A4': ('Swin-1', 64,  3, 49, 32),
    'A5': ('Swin-2', 16,  6, 49, 32),
    'A6': ('Swin-3',  4, 12, 49, 32),
    'A7': ('Swin-4',  1, 24, 49, 32),
}
CONTENDERS = {'qflash': (qflash.forward, qflash.kernel[0]),
              **{n: (m.forward, m.kernels[0]) for n, m in ALL.items()}}


def candidates(D):
    tiles = [(16, 128), (32, 128), (32, 64), (64, 64)] if D >= 64 \
        else [(16, 64), (32, 64), (64, 64), (64, 32)]
    return [(bm, bn, w, s, mn) for bm, bn in tiles for w in [2, 4]
            for s in [1, 3] for mn in [None, 96, 192]]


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
    # config selection itself uses paired deltas: a median-of-3 sweep picks
    # wrongly whenever the gap is around a percent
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
    ap.add_argument('--workloads', default='A1,A2,A3,A4,A5,A6,A7')
    ap.add_argument('--batches', default='1,128')
    ap.add_argument('--causal', action='store_true')
    ap.add_argument('--equalize', action='store_true',
                    help='give the baselines peel_first=True, store_lse=False')
    ap.add_argument('--reps', type=int, default=31)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    eq = {'peel_first': True, 'store_lse': False} if args.equalize else {}
    if args.out is None:
        # results are keyed by GPU so runs on other hardware get their own folder
        dev = ''.join(c for c in torch.cuda.get_device_name(0).split()[-1] if c.isalnum())
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), dev)
        os.makedirs(d, exist_ok=True)
        args.out = os.path.join(d, 'bench_speed_eq.json' if args.equalize else 'bench_speed.json')
    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for w in args.workloads.split(','):
        label, Z0, H, N, D = WORKLOADS[w.strip()]
        for batch in [int(b) for b in args.batches.split(',')]:
            Z = Z0 * batch
            torch.manual_seed(199)
            q, k, v = (torch.rand(3, Z, H, N, D, device='cuda',
                                  dtype=torch.float16) * 8 - 4).unbind(0)
            fq = lambda: qflash.forward(q, k, v, is_causal=args.causal,
                                        return_mode='latency')
            kq = qflash.kernel[0]
            best = {}
            for name, (fwd, kern) in CONTENDERS.items():
                if name == 'qflash':
                    continue
                f = lambda fwd=fwd: fwd(q, k, v, is_causal=args.causal,
                                        return_mode='latency', **eq)
                try:
                    cb = coarse(kern, f, D, top=1)
                    if cb:
                        pin(kern, cb[0])
                        best[name] = statistics.median([f() for _ in range(3)])
                except Exception:
                    continue
            if not best:
                continue
            rival = min(best, key=lambda n: best[n])
            rf, rk = CONTENDERS[rival]
            fr = lambda: rf(q, k, v, is_causal=args.causal, return_mode='latency', **eq)
            r = duel(kq, fq, rk, fr, D, args.reps)
            if r is None:
                continue
            r.update(workload=w, label=label, batch=batch, rival=rival)
            results[f'{w}|b{batch}'] = r
            print(f'{w} {label:<7} b={batch:<4} qflash {r["q_us"]:8.3f}us  vs '
                  f'{rival:<11}{r["r_us"]:8.3f}us  {r["pct"]:+7.2f}%  '
                  f'wins {r["wins"]:>2}/{r["reps"]}', flush=True)
            del q, k, v
            torch.cuda.empty_cache()
            json.dump(results, open(args.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
