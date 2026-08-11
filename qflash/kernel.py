import torch
from torch import Tensor

import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._math import (ACC_SHIFT, ACC_USE_SHIFT, EXP_USE_SHIFT, KEYS, L_SHIFT,
                    L_USE_SHIFT, USE_CUDA_GRAPH, exp2_i32, get_autotune_config,
                    recip_q31, requantize, scale_release)
from .kernel_masked import qflash_masked_kernel



@triton.jit
def _causal_inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
                  lo, hi, offs_m, offs_n,
                  sm_rscale, exp_M, req_M, l_M, acc_M,
                  N_CTX: tl.constexpr, BLOCK_N: tl.constexpr,
                  EXP_USE_SHIFT: tl.constexpr, L_USE_SHIFT: tl.constexpr,
                  ACC_USE_SHIFT: tl.constexpr,
                  L_SHIFT: tl.constexpr, ACC_SHIFT: tl.constexpr,
                  ON_BAND: tl.constexpr):
    # ON_BAND applies the triangular mask; off-band blocks skip the compare
    NEG_INF = -(1 << 20)
    K_block_ptr = tl.advance(K_block_ptr, (0, lo))
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))
    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k = tl.load(K_block_ptr, boundary_check=(1,), padding_option="zero")
        qk = tl.dot(q, k, out_dtype=tl.int32)
        keep = (offs_m < N_CTX)[:, None] & ((start_n + offs_n) < N_CTX)[None, :]
        if ON_BAND:
            keep = keep & (offs_m[:, None] >= (start_n + offs_n)[None, :])
        qk = tl.where(keep, qk, NEG_INF)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk -= m_ij[:, None]
        p = exp2_i32(qk, sm_rscale, exp_M, USE_SHIFT=EXP_USE_SHIFT)
        p = requantize(p, req_M)
        l_ij = tl.sum(p, 1)
        alpha = exp2_i32(m_i - m_ij, sm_rscale, exp_M, USE_SHIFT=EXP_USE_SHIFT)
        l_i = scale_release(l_i, alpha, sm_rscale, l_M, SHIFT=L_SHIFT, USE_SHIFT=L_USE_SHIFT) + l_ij
        acc = scale_release(acc, alpha[:, None], sm_rscale, acc_M, SHIFT=ACC_SHIFT, USE_SHIFT=ACC_USE_SHIFT)
        v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
        p = p.to(tl.int8)
        acc = tl.dot(p, v, acc, out_dtype=tl.int32)
        m_i = m_ij
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))
    return acc, l_i, m_i


@triton.autotune(configs=get_autotune_config(), key=KEYS, use_cuda_graph=USE_CUDA_GRAPH)
@triton.jit
def qflash_kernel(
    Q, K, V, Out,
    sm_rscale, exp_M, req_M, l_M, acc_M,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    Z, H,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr = False,
    EXP_USE_SHIFT: tl.constexpr = True,
    L_USE_SHIFT: tl.constexpr = True,
    ACC_USE_SHIFT: tl.constexpr = True,
    L_SHIFT: tl.constexpr = 16,
    ACC_SHIFT: tl.constexpr = 16,
):
    tl.static_assert(N_CTX < 2048)   # keeps |acc| under the guard-bit headroom
    EVEN_CTX: tl.constexpr = (N_CTX % BLOCK_M == 0) and (N_CTX % BLOCK_N == 0)

    start_m = tl.program_id(0)
    off_z = tl.program_id(1)
    off_h = tl.program_id(2)
    # each tensor's base offset uses its own strides (layouts may differ)
    z64 = off_z.to(tl.int64)
    h64 = off_h.to(tl.int64)
    q_off = z64 * stride_qz + h64 * stride_qh
    k_off = z64 * stride_kz + h64 * stride_kh
    v_off = z64 * stride_vz + h64 * stride_vh
    o_off = z64 * stride_oz + h64 * stride_oh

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
    NEG_INF = -(1 << 20)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.int32)

    if EVEN_CTX:
        q = tl.load(Q_block_ptr)
    else:
        q = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")

    if IS_CAUSAL:
        m_i = tl.zeros([BLOCK_M], dtype=tl.int32) + NEG_INF
        l_i = tl.zeros([BLOCK_M], dtype=tl.int32) + 1
        # band edges rounded to BLOCK_N so no key block is split or skipped
        off_hi = (start_m * BLOCK_M // BLOCK_N) * BLOCK_N
        on_hi = tl.minimum(((start_m + 1) * BLOCK_M + BLOCK_N - 1) // BLOCK_N * BLOCK_N, N_CTX)
        acc, l_i, m_i = _causal_inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
                                      0, off_hi, offs_m, offs_n,
                                      sm_rscale, exp_M, req_M, l_M, acc_M,
                                      N_CTX, BLOCK_N, EXP_USE_SHIFT, L_USE_SHIFT,
                                      ACC_USE_SHIFT, L_SHIFT, ACC_SHIFT, False)
        acc, l_i, m_i = _causal_inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
                                      off_hi, on_hi, offs_m, offs_n,
                                      sm_rscale, exp_M, req_M, l_M, acc_M,
                                      N_CTX, BLOCK_N, EXP_USE_SHIFT, L_USE_SHIFT,
                                      ACC_USE_SHIFT, L_SHIFT, ACC_SHIFT, True)
    else:
        # first block peeled: m_i is NEG_INF there, so both rescales act on zeros
        if EVEN_CTX:
            k = tl.load(K_block_ptr)
        else:
            k = tl.load(K_block_ptr, boundary_check=(1,), padding_option="zero")
        qk = tl.dot(q, k, out_dtype=tl.int32)
        if not EVEN_CTX:
            padding = (offs_m < N_CTX)[:, None] & (offs_n < N_CTX)[None, :]
            qk = tl.where(padding, qk, NEG_INF)
        # keep the NEG_INF clamp the loop got from m_i's old init
        m_i = tl.maximum(tl.max(qk, 1), NEG_INF)
        qk -= m_i[:, None]
        p = exp2_i32(qk, sm_rscale, exp_M, USE_SHIFT=EXP_USE_SHIFT)
        p = requantize(p, req_M)
        l_i = tl.sum(p, 1)
        if EVEN_CTX:
            v = tl.load(V_block_ptr)
        else:
            v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
        acc = tl.dot(p, v, acc, out_dtype=tl.int32)
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))

        for start_n in range(BLOCK_N, N_CTX, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            if EVEN_CTX:
                k = tl.load(K_block_ptr)
            else:
                k = tl.load(K_block_ptr, boundary_check=(1,), padding_option="zero")
            qk = tl.dot(q, k, out_dtype=tl.int32)
            if not EVEN_CTX:
                padding = (offs_m < N_CTX)[:, None] & ((start_n + offs_n) < N_CTX)[None, :]
                qk = tl.where(padding, qk, NEG_INF)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
            p = exp2_i32(qk, sm_rscale, exp_M, USE_SHIFT=EXP_USE_SHIFT)
            p = requantize(p, req_M)
            l_ij = tl.sum(p, 1)
            alpha = exp2_i32(m_i - m_ij, sm_rscale, exp_M, USE_SHIFT=EXP_USE_SHIFT)
            l_i = scale_release(l_i, alpha, sm_rscale, l_M, SHIFT=L_SHIFT, USE_SHIFT=L_USE_SHIFT) + l_ij
            acc = scale_release(acc, alpha[:, None], sm_rscale, acc_M, SHIFT=ACC_SHIFT, USE_SHIFT=ACC_USE_SHIFT)
            if EVEN_CTX:
                v = tl.load(V_block_ptr)
            else:
                v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
            p = p.to(tl.int8)
            acc = tl.dot(p, v, acc, out_dtype=tl.int32)
            m_i = m_ij
            V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
            K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))

    # acc / l as a per-row reciprocal: BLOCK_M of them instead of a whole tile
    inv_l = recip_q31(l_i)
    acc = (libdevice.mulhi(acc << 6, inv_l[:, None]) + 16) >> 5
    if EVEN_CTX:
        tl.store(O_block_ptr, acc.to(Out.type.element_ty))
    else:
        tl.store(O_block_ptr, acc.to(Out.type.element_ty), boundary_check=(0,))


def qflash_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None = None,
    is_causal: bool = False,
    scale: float | None = None,
    return_mode: str = 'output',
    scales: tuple | None = None,
):
    if is_causal and attn_mask is not None:
        raise NotImplementedError("is_causal with attn_mask is unsupported")
    HEAD_DIM_Q, HEAD_DIM_K = query.shape[-1], key.shape[-1]
    HEAD_DIM_V = value.shape[-1]
    assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
    assert HEAD_DIM_K in {16, 32, 64, 128, 256}
    LOG2E = 1.44269504
    NEG_INF = -(1 << 20)

    if scale is None:
        scale = 1.0 / (HEAD_DIM_Q ** 0.5)
    scale = scale * LOG2E

    # calibrated scales avoid the batch-dependent amax and the .item() sync
    if scales is None:
        q_scale = query.abs().amax() / torch.iinfo(torch.int8).max
        k_scale = key.abs().amax() / torch.iinfo(torch.int8).max
        o_scale = value.abs().amax() / torch.iinfo(torch.int8).max
        qk_scale = (q_scale * k_scale).item()
    else:
        qs, ks, vs = scales
        q_scale = torch.as_tensor(qs, device=query.device, dtype=torch.float32)
        k_scale = torch.as_tensor(ks, device=query.device, dtype=torch.float32)
        o_scale = torch.as_tensor(vs, device=query.device, dtype=torch.float32)
        qk_scale = float(qs) * float(ks)
    sm_scale = scale * qk_scale

    # fixed-point bits: host scales by (1 << SHIFT), kernels do >> SHIFT.
    SHIFT = 16
    sm_rscale = int(round(1.0 / sm_scale))
    exp_M = int(round(-sm_scale * (1 << SHIFT)))
    req_M = int(round(sm_scale * 127 * (1 << SHIFT)))
    # reciprocals of sm_rscale for the scale_release shift path
    l_M = int(round((1 << L_SHIFT) / sm_rscale))
    acc_M = int(round((1 << ACC_SHIFT) / sm_rscale))

    query = torch.clamp(torch.round(query / q_scale), -128, 127).to(torch.int8)
    key = torch.clamp(torch.round(key / k_scale), -128, 127).to(torch.int8)
    value = torch.clamp(torch.round(value / o_scale), -128, 127).to(torch.int8)
    o = torch.empty_like(value)

    Z, H, N = query.shape[0], query.shape[1], query.shape[2]
    grid = lambda args: (triton.cdiv(N, args["BLOCK_M"]), Z, H)

    if attn_mask is None:
        def kernel():
            qflash_kernel[grid](
                query, key, value, o,
                sm_rscale, exp_M, req_M, l_M, acc_M,
                *query.stride(), *key.stride(), *value.stride(), *o.stride(),
                Z, H, N_CTX=N, HEAD_DIM=HEAD_DIM_K, IS_CAUSAL=is_causal,
                EXP_USE_SHIFT=EXP_USE_SHIFT, L_USE_SHIFT=L_USE_SHIFT, ACC_USE_SHIFT=ACC_USE_SHIFT,
                L_SHIFT=L_SHIFT, ACC_SHIFT=ACC_SHIFT,
            )
    else:
        if attn_mask.dtype == torch.bool:
            attn_bias = torch.zeros(Z, H, N, N, dtype=torch.int32, device=query.device)
            attn_bias.masked_fill_(attn_mask.logical_not(), NEG_INF)
        else:
            # bias * log2(e) / sm_scale, with mask-out positions overridden to NEG_INF.
            is_masked = attn_mask < -1e2
            clipped = attn_mask.masked_fill(is_masked, 0.0)
            quant = (clipped * LOG2E / sm_scale).round().to(torch.int32)
            attn_bias = quant.masked_fill(is_masked, NEG_INF).expand(Z, H, N, N).contiguous()

        def kernel():
            qflash_masked_kernel[grid](
                query, key, value, o, attn_bias,
                sm_rscale, exp_M, req_M, l_M, acc_M,
                *query.stride(), *key.stride(), *value.stride(), *o.stride(), *attn_bias.stride(),
                Z, H, N_CTX=N, HEAD_DIM=HEAD_DIM_K,
                EXP_USE_SHIFT=EXP_USE_SHIFT, L_USE_SHIFT=L_USE_SHIFT, ACC_USE_SHIFT=ACC_USE_SHIFT,
                L_SHIFT=L_SHIFT, ACC_SHIFT=ACC_SHIFT,
            )

    if return_mode == 'latency':
        return triton.testing.do_bench(kernel, warmup=10, rep=100, return_mode='median')
    kernel()
    return o * o_scale


class qflash:
    kernel = [qflash_kernel, qflash_masked_kernel]
    forward = qflash_forward
