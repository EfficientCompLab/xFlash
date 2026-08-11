# Paired speed harness for the O(N) Swin path (A4-A7 geometries).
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

from qflash.kernel_swin import qflash_swin, qflash_swin_kernel
from qflash.timing import paired
from swin import ALL

WORKLOADS = {
    'A4': ('Swin-1', 64, 3), 'A5': ('Swin-2', 16, 6),
    'A6': ('Swin-3', 4, 12), 'A7': ('Swin-4', 1, 24),
}
WIN, N, D = (7, 7), 49, 32


def candidates():
    return [(bm, bn, w, s, mn) for bm, bn in [(16, 64), (32, 64), (64, 64)]
            for w in [2, 4] for s in [1, 3] for mn in [None, 96, 192]]


def pin(kern, c):
    bm, bn, w, s, mn = c
    kw = dict(num_warps=w, num_stages=s)
    if mn:
        kw['maxnreg'] = mn
    kern.configs = [triton.Config({'BLOCK_M': bm, 'BLOCK_N': bn}, **kw)]
    kern.cache.clear()


def coarse(kern, f, top=3):
    out = []
    for c in candidates():
        try:
            pin(kern, c)
            f()
            out.append((statistics.median([f() for _ in range(3)]), c))
        except Exception:
            continue
    out.sort(key=lambda x: x[0])
    return [c for _, c in out[:top]]


def duel(kq, fq, kr, fr, reps):
    sq, sr = coarse(kq, fq), coarse(kr, fr)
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
    ap.add_argument('--workloads', default='A4,A5,A6,A7')
    ap.add_argument('--batches', default='1,128')
    ap.add_argument('--reps', type=int, default=31)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    if args.out is None:
        dev = ''.join(c for c in torch.cuda.get_device_name(0).split()[-1] if c.isalnum())
        d = os.path.join(ROOT, 'benchmarks', dev)
        os.makedirs(d, exist_ok=True)
        args.out = os.path.join(d, 'bench_swin.json')

    results = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for w in args.workloads.split(','):
        label, Z0, H = WORKLOADS[w.strip()]
        for batch in [int(b) for b in args.batches.split(',')]:
            Z = Z0 * batch
            torch.manual_seed(199)
            q, k, v = (torch.rand(3, Z, H, N, D, device='cuda',
                                  dtype=torch.float16) * 8 - 4).unbind(0)
            table = torch.randn(169, H, device='cuda') * 0.4
            regions = torch.randint(0, 3, (Z0, N), device='cuda', dtype=torch.int32)
            fq = lambda: qflash_swin.forward(q, k, v, table, WIN, regions=regions,
                                             return_mode='latency')
            best = {}
            for name, mod in ALL.items():
                f = lambda mod=mod: mod.forward(q, k, v, table, WIN, regions=regions,
                                                return_mode='latency')
                try:
                    cb = coarse(mod.kernels[0], f, top=1)
                    if cb:
                        pin(mod.kernels[0], cb[0])
                        best[name] = statistics.median([f() for _ in range(3)])
                except Exception:
                    continue
            if not best:
                continue
            rival = min(best, key=lambda n: best[n])
            rmod = ALL[rival]
            fr = lambda: rmod.forward(q, k, v, table, WIN, regions=regions,
                                      return_mode='latency')
            r = duel(qflash_swin_kernel, fq, rmod.kernels[0], fr, args.reps)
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
