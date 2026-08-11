import os

import triton
import triton.language as tl
from triton.language.extra import libdevice


KEYS = ['N_CTX', 'HEAD_DIM']


def get_fast_config():
    return [
        triton.Config({'BLOCK_M': bm, 'BLOCK_N': bn}, num_warps=w, num_stages=s,
                      **({'maxnreg': mn} if mn else {}))
        for bm in [16, 32, 64]
        for bn in [32, 64, 128]
        for w in [2, 4]
        for s in [1, 2, 3, 4]
        for mn in [None, 192]
    ]


def get_default_config():
    # autotuned per (N_CTX, HEAD_DIM); winners from the RTX 5090 sweep
    return [
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 32}, num_warps=2, num_stages=2),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 32}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 128}, num_warps=4, num_stages=4, maxnreg=192),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 128}, num_warps=4, num_stages=1, maxnreg=192),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=4, num_stages=1, maxnreg=96),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=2, num_stages=3, maxnreg=192),
    ]


AUTOTUNE_SETTING = os.environ.get("QFLASH_AUTOTUNE", "default")
USE_CUDA_GRAPH = os.environ.get("QFLASH_CUDA_GRAPH", "0") == "1"
EXP_USE_SHIFT = os.environ.get("QFLASH_EXP_USE_SHIFT", "1") == "1"
L_USE_SHIFT = os.environ.get("QFLASH_L_USE_SHIFT", "1") == "1"
ACC_USE_SHIFT = os.environ.get("QFLASH_ACC_USE_SHIFT", "1") == "1"
L_SHIFT = int(os.environ.get("QFLASH_L_SHIFT", "30"))
ACC_SHIFT = int(os.environ.get("QFLASH_ACC_SHIFT", "30"))
get_autotune_config = get_fast_config if AUTOTUNE_SETTING == "fast" else get_default_config


@triton.jit
def exp2_i32_shift(x, x_rscale, exp_M, SHIFT: tl.constexpr = 16):
    # clamps: a shift outside [0, 31] is UB, and a negative mantissa would yield -1, not 0
    q = tl.maximum(tl.minimum(((x * exp_M) >> SHIFT).to(tl.int32), 31), 0)
    r = (x + q * x_rscale).to(tl.int32)
    return (tl.maximum((r >> 1) + x_rscale, 0) >> q).to(tl.int32)


@triton.jit
def exp2_i32_idiv(x, x_rscale):
    q = ((-x) // x_rscale).to(tl.int32)
    r = (x + q * x_rscale).to(tl.int32)
    return (((r >> 1) + x_rscale) >> q).to(tl.int32)


@triton.jit
def exp2_i32(x, x_rscale, exp_M, SHIFT: tl.constexpr = 16, USE_SHIFT: tl.constexpr = True):
    if USE_SHIFT:
        return exp2_i32_shift(x, x_rscale, exp_M, SHIFT)
    else:
        return exp2_i32_idiv(x, x_rscale)


@triton.jit
def requantize(x, req_M, SHIFT: tl.constexpr = 16):
    # saturate: small sm_rscale can push the top probability past 127 (int8 wrap)
    return tl.minimum((x * req_M + (1 << (SHIFT - 1))) >> SHIFT, 127).to(tl.int8)


@triton.jit
def scale_release_shift(x, alpha, M, SHIFT: tl.constexpr = 16):
    # mulhi rescale; the G guard bits prevent floor bias on small l_i (SQNR 32 -> 6 dB)
    G: tl.constexpr = 36 - SHIFT
    am = alpha * M
    return (libdevice.mulhi(x << G, am) + 8) >> 4


@triton.jit
def scale_release_g1(x, alpha, M):
    # 1 guard bit instead of 6: tolerates |x| < 2^30, so long contexts need no renorm
    am = alpha * M
    return libdevice.mulhi(x << 1, am) << 1


@triton.jit
def recip_q31(d):
    # integer-only Q31 reciprocal: Newton-Raphson on |d| normalized to [2^30, 2^31)
    a = tl.abs(d)
    s = tl.maximum(tl.minimum(libdevice.clz(a) - 1, 29), 0)   # abs(INT_MIN) stays negative
    dn = a << s
    y = (3 << 29) - (dn >> 1)
    y = y + libdevice.mulhi(y, ((1 << 28) - libdevice.mulhi(dn, y)) << 4)
    y = y + libdevice.mulhi(y, ((1 << 28) - libdevice.mulhi(dn, y)) << 4)
    y = y + libdevice.mulhi(y, ((1 << 28) - libdevice.mulhi(dn, y)) << 4)
    r = tl.where(a <= 1, 0x7FFFFFFF, y >> (29 - s))   # 2^31 would not fit
    return tl.where(d < 0, -r, r)


@triton.jit
def renorm_shift(l_i, G: tl.constexpr):
    # bits to shave off acc and l_i so acc << G still fits in int32; shifting
    # both by the same amount leaves acc/l_i unchanged
    lmax = tl.max(l_i)
    return tl.maximum(8 + G - libdevice.clz(lmax), 0)


@triton.jit
def scale_release_idiv(x, alpha, sm_rscale):
    return ((x * alpha) // sm_rscale).to(tl.int32)


@triton.jit
def scale_release(x, alpha, sm_rscale, M, SHIFT: tl.constexpr = 16, USE_SHIFT: tl.constexpr = True):
    if USE_SHIFT:
        return scale_release_shift(x, alpha, M, SHIFT)
    else:
        return scale_release_idiv(x, alpha, sm_rscale)
