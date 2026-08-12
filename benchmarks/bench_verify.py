# Regression check: bitwise match vs the published implementations, plus mixed-stride and causal cases.
# The reference trees are external; point QFLASH_ORIG / QFLASH_WQ_OPT at them, or the
# sections that need a missing reference are skipped (self-contained checks always run).
import importlib
import importlib.util
import os
import sys
import types

import torch
import torch.nn.functional as F
import triton

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))
import baselines
from baselines import ALL


def load_pkg(alias, path):
    if not path or not os.path.isdir(path):
        return None
    m = types.ModuleType(alias)
    m.__path__ = [path]
    sys.modules[alias] = m
    return importlib.import_module(alias + '.backends.papers')


orig = load_pkg('bv_orig', os.environ.get('QFLASH_ORIG', '/home/osehn/workspace/qflash/qflash'))
opt = load_pkg('bv_opt', os.environ.get('QFLASH_WQ_OPT', '/home/osehn/qflash/exp/wq_opt'))

CFG = triton.Config({'BLOCK_M': 32, 'BLOCK_N': 32}, num_warps=4, num_stages=2)


def pin(autotuner):
    autotuner.configs = [CFG]
    autotuner.cache.clear()


def sqnr(o, ref):
    return (20 * torch.log10(torch.norm(ref) / torch.norm(o.float() - ref))).item()


Z, H, N, D = 4, 6, 197, 64
torch.manual_seed(199)
q, k, v = (torch.rand(3, Z, H, N, D, device='cuda', dtype=torch.float16) * 8 - 4).unbind(0)
ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
ref_c = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)

fails = 0
skips = 0

print('[1] 기본 스위치 == 공개 구현 (bitwise)')
if orig is None:
    print('  SKIP: QFLASH_ORIG 참조 트리 없음')
    skips += 1
else:
    for name, mod in ALL.items():
        pin(mod.kernels[0])
        pin(getattr(orig, name).kernel[0])
        a = mod.forward(q, k, v, return_mode='output')
        b = getattr(orig, name).forward(q, k, v, return_mode='output')
        same = torch.equal(a, b)
        fails += not same
        print(f'  {name:<12} identical={same}   SQNR {sqnr(a, ref):7.2f} dB')

print('[2] peel_first+no-LSE == exp/wq_opt (bitwise)')
if opt is None:
    print('  SKIP: QFLASH_WQ_OPT 참조 트리 없음')
    skips += 1
else:
    for name, mod in ALL.items():
        pin(mod.kernels[0])
        pin(getattr(opt, name).kernel[0])
        a = mod.forward(q, k, v, return_mode='output', peel_first=True, store_lse=False)
        b = getattr(opt, name).forward(q, k, v, return_mode='output')
        same = torch.equal(a, b)
        fails += not same
        print(f'  {name:<12} identical={same}')

print('[3] stride 혼합 (q 비연속, k/v 연속)')
big = torch.randn(Z, N, 3, H, D, device='cuda', dtype=torch.float16).permute(2, 0, 3, 1, 4)
qs, ks, vs = big[0], big[1].contiguous(), big[2].contiguous()
ref_m = F.scaled_dot_product_attention(qs.float(), ks.float(), vs.float())
for name, mod in ALL.items():
    pin(mod.kernels[0])
    a = sqnr(mod.forward(qs, ks, vs, return_mode='output'), ref_m)
    ok = a > 25
    fails += not ok
    line = f'  {name:<12} new {a:7.2f} dB   ok={ok}'
    if orig is not None:
        pin(getattr(orig, name).kernel[0])
        b = sqnr(getattr(orig, name).forward(qs, ks, vs, return_mode='output'), ref_m)
        line += f'   (원본 {b:7.2f} dB)'
    print(line)

print('[4] causal vs SDPA')
for name, mod in ALL.items():
    pin(mod.kernels[0])
    a = sqnr(mod.forward(q, k, v, is_causal=True, return_mode='output'), ref_c)
    ok = a > 25
    fails += not ok
    print(f'  {name:<12} {a:7.2f} dB   ok={ok}')

tag = 'PASS' if fails == 0 else f'FAIL ({fails})'
if skips:
    tag += f'  (참조 없음으로 {skips}개 섹션 스킵)'
print(f'\n{tag}')
sys.exit(1 if fails else 0)
