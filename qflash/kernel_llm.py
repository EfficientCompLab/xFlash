# LLM prefill attention: causal with diagonal-block skipping, GQA (grouped KV
# heads), contexts past 2048 via accumulator renormalization, and calibrated
# scales. Integer-only.
import torch
from torch import Tensor

import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._math import (KEYS, exp2_i32, recip_q31, requantize, scale_release,
                    scale_release_g1)

LOG2E = 1.44269504


def get_llm_config():
    return [
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=4, num_stages=2, maxnreg=192),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=8, num_stages=2),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64}, num_warps=8, num_stages=2, maxnreg=192),
    ]


@triton.jit
def _inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
           lo, hi, offs_m, offs_n,
           sm_rscale, exp_M, req_M, l_M, acc_M,
           N_CTX: tl.constexpr, BLOCK_N: tl.constexpr,
           LONG_CTX: tl.constexpr, EVEN_CTX: tl.constexpr,
           ON_BAND: tl.constexpr):
    # ON_BAND applies the triangular mask; off-band blocks skip the compare
    NEG_INF = -(1 << 24)
    K_block_ptr = tl.advance(K_block_ptr, (0, lo))
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        if EVEN_CTX:
            k = tl.load(K_block_ptr)
        else:
            k = tl.load(K_block_ptr, boundary_check=(1,), padding_option="zero")
        qk = tl.dot(q, k, out_dtype=tl.int32)
        if EVEN_CTX:
            if ON_BAND:
                keep = offs_m[:, None] >= (start_n + offs_n)[None, :]
                qk = tl.where(keep, qk, NEG_INF)
        else:
            keep = (offs_m < N_CTX)[:, None] & ((start_n + offs_n) < N_CTX)[None, :]
            if ON_BAND:
                keep = keep & (offs_m[:, None] >= (start_n + offs_n)[None, :])
            qk = tl.where(keep, qk, NEG_INF)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk -= m_ij[:, None]
        p = exp2_i32(qk, sm_rscale, exp_M)
        p = requantize(p, req_M)
        l_ij = tl.sum(p, 1)
        alpha = exp2_i32(m_i - m_ij, sm_rscale, exp_M)
        l_i = scale_release(l_i, alpha, sm_rscale, l_M, SHIFT=30) + l_ij
        if LONG_CTX:
            acc = scale_release_g1(acc, alpha[:, None], acc_M)
        else:
            acc = scale_release(acc, alpha[:, None], sm_rscale, acc_M, SHIFT=30)
        if EVEN_CTX:
            v = tl.load(V_block_ptr)
        else:
            v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
        p = p.to(tl.int8)
        acc = tl.dot(p, v, acc, out_dtype=tl.int32)
        m_i = m_ij
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))
    return acc, l_i, m_i


@triton.autotune(configs=get_llm_config(), key=KEYS)
@triton.heuristics({'EVEN_CTX': lambda a: a['N_CTX'] % a['BLOCK_M'] == 0
                    and a['N_CTX'] % a['BLOCK_N'] == 0})
@triton.jit
def qflash_llm_kernel(
    Q, K, V, Out,
    sm_rscale, exp_M, req_M, l_M, acc_M,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    Z, H,
    GROUP: tl.constexpr,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr = True,
    LONG_CTX: tl.constexpr = False,
    EVEN_CTX: tl.constexpr = False,
):
    # short: acc<<6 in scale_release needs 127*127*N*64 < 2^31 (N <= 2048)
    # long: 1 guard bit tolerates l < 2^22, i.e. N <= 2^22/127 (final <<2)
    tl.static_assert((N_CTX <= 2048) if not LONG_CTX else (N_CTX <= 32768))
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)
    off_h = tl.program_id(2)
    # GROUP query heads share one KV head; constexpr GROUP keeps the divide
    # integer (a runtime divisor compiles to I2F/MUFU.RCP/F2I)
    off_hkv = off_h // GROUP
    z64 = off_z.to(tl.int64)
    q_off = z64 * stride_qz + off_h.to(tl.int64) * stride_qh
    k_off = z64 * stride_kz + off_hkv.to(tl.int64) * stride_kh
    v_off = z64 * stride_vz + off_hkv.to(tl.int64) * stride_vh
    o_off = z64 * stride_oz + off_h.to(tl.int64) * stride_oh

    Q_block_ptr = tl.make_block_ptr(
        base=Q + q_off, shape=(N_CTX, HEAD_DIM),
        strides=(stride_qm, stride_qk), offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM), order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        base=V + v_off, shape=(N_CTX, HEAD_DIM),
        strides=(stride_vk, stride_vn), offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM), order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        base=K + k_off, shape=(HEAD_DIM, N_CTX),
        strides=(stride_kk, stride_kn), offsets=(0, 0),
        block_shape=(HEAD_DIM, BLOCK_N), order=(0, 1),
    )
    O_block_ptr = tl.make_block_ptr(
        base=Out + o_off, shape=(N_CTX, HEAD_DIM),
        strides=(stride_om, stride_on), offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM), order=(1, 0),
    )

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    NEG_INF = -(1 << 24)
    m_i = tl.zeros([BLOCK_M], dtype=tl.int32) + NEG_INF
    l_i = tl.zeros([BLOCK_M], dtype=tl.int32) + 1
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.int32)
    if EVEN_CTX:
        q = tl.load(Q_block_ptr)
    else:
        q = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")

    if IS_CAUSAL:
        # band edges rounded to BLOCK_N so no key block is split or skipped
        off_hi = (start_m * BLOCK_M // BLOCK_N) * BLOCK_N
        on_hi = tl.minimum(((start_m + 1) * BLOCK_M + BLOCK_N - 1) // BLOCK_N * BLOCK_N, N_CTX)
        acc, l_i, m_i = _inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
                               0, off_hi, offs_m, offs_n,
                               sm_rscale, exp_M, req_M, l_M, acc_M,
                               N_CTX, BLOCK_N, LONG_CTX, EVEN_CTX, False)
        acc, l_i, m_i = _inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
                               off_hi, on_hi, offs_m, offs_n,
                               sm_rscale, exp_M, req_M, l_M, acc_M,
                               N_CTX, BLOCK_N, LONG_CTX, EVEN_CTX, True)
    else:
        acc, l_i, m_i = _inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
                               0, N_CTX, offs_m, offs_n,
                               sm_rscale, exp_M, req_M, l_M, acc_M,
                               N_CTX, BLOCK_N, LONG_CTX, EVEN_CTX, False)

    inv_l = recip_q31(l_i)
    if LONG_CTX:
        acc = (libdevice.mulhi(acc << 2, inv_l[:, None]) + 1) >> 1
    else:
        acc = (libdevice.mulhi(acc << 6, inv_l[:, None]) + 16) >> 5
    if EVEN_CTX:
        tl.store(O_block_ptr, acc.to(Out.type.element_ty))
    else:
        tl.store(O_block_ptr, acc.to(Out.type.element_ty), boundary_check=(0,))


def qflash_llm_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    is_causal: bool = True,
    scale: float | None = None,
    return_mode: str = 'output',
    scales: tuple | None = None,
    smooth_k: bool = True,
):
    Z, H, N, D = query.shape
    H_KV = key.shape[1]
    assert value.shape[1] == H_KV and H % H_KV == 0
    assert D in {16, 32, 64, 128, 256}
    GROUP = H // H_KV
    if scale is None:
        scale = 1.0 / (D ** 0.5)
    scale = scale * LOG2E

    # softmax(q(k - mean)) == softmax(qk): removing the shared K component is
    # exact, and it shrinks k_amax so sm_rscale keeps its mantissa resolution
    if smooth_k:
        key = key - key.mean(dim=2, keepdim=True)

    # calibrated scales avoid the batch-dependent amax and the .item() sync
    if scales is None:
        q_scale = query.abs().amax() / 127
        k_scale = key.abs().amax() / 127
        o_scale = value.abs().amax() / 127
        qk_scale = (q_scale * k_scale).item()
    else:
        qs, ks, vs = scales
        q_scale = torch.as_tensor(qs, device=query.device, dtype=torch.float32)
        k_scale = torch.as_tensor(ks, device=query.device, dtype=torch.float32)
        o_scale = torch.as_tensor(vs, device=query.device, dtype=torch.float32)
        qk_scale = float(qs) * float(ks)
    sm_scale = scale * qk_scale

    SHIFT, L_SHIFT, ACC_SHIFT = 16, 30, 30
    sm_rscale = int(round(1.0 / sm_scale))
    exp_M = int(round(-sm_scale * (1 << SHIFT)))
    req_M = int(round(sm_scale * 127 * (1 << SHIFT)))
    l_M = int(round((1 << L_SHIFT) / sm_rscale))
    acc_M = int(round((1 << ACC_SHIFT) / sm_rscale))

    qi = torch.clamp(torch.round(query / q_scale), -128, 127).to(torch.int8)
    ki = torch.clamp(torch.round(key / k_scale), -128, 127).to(torch.int8)
    vi = torch.clamp(torch.round(value / o_scale), -128, 127).to(torch.int8)
    o = torch.empty(Z, H, N, D, dtype=torch.int8, device=query.device)
    grid = lambda args: (triton.cdiv(N, args["BLOCK_M"]), Z, H)

    def run():
        qflash_llm_kernel[grid](
            qi, ki, vi, o,
            sm_rscale, exp_M, req_M, l_M, acc_M,
            *qi.stride(), *ki.stride(), *vi.stride(), *o.stride(),
            Z, H, GROUP=GROUP, N_CTX=N, HEAD_DIM=D,
            IS_CAUSAL=is_causal, LONG_CTX=N >= 2048,
        )

    if return_mode == 'latency':
        from .timing import graph_bench
        return graph_bench(run)
    run()
    return o * o_scale


class qflash_llm:
    kernel = [qflash_llm_kernel]
    forward = qflash_llm_forward
