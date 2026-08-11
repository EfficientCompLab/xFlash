import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._math import (KEYS, USE_CUDA_GRAPH, exp2_i32, get_autotune_config,
                    recip_q31, requantize, scale_release)


@triton.autotune(configs=get_autotune_config(), key=KEYS, use_cuda_graph=USE_CUDA_GRAPH)
@triton.jit
def qflash_masked_kernel(
    Q, K, V, Out, attn_bias,
    sm_rscale, exp_M, req_M, l_M, acc_M,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    stride_amz, stride_amh, stride_amm, stride_amn,
    Z, H,
    N_CTX: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXP_USE_SHIFT: tl.constexpr = True,
    L_USE_SHIFT: tl.constexpr = True,
    ACC_USE_SHIFT: tl.constexpr = True,
    L_SHIFT: tl.constexpr = 16,
    ACC_SHIFT: tl.constexpr = 16,
):
    tl.static_assert(N_CTX < 2048)   # keeps |acc| under the guard-bit headroom
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)
    off_h = tl.program_id(2)
    # Q/K/V/Out may have different layouts (e.g. permuted views next to a
    # contiguous tensor), so each base offset must use its own strides.
    z64 = off_z.to(tl.int64)
    h64 = off_h.to(tl.int64)
    q_off = z64 * stride_qz + h64 * stride_qh
    k_off = z64 * stride_kz + h64 * stride_kh
    v_off = z64 * stride_vz + h64 * stride_vh
    o_off = z64 * stride_oz + h64 * stride_oh
    am_offset = z64 * stride_amz + h64 * stride_amh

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
    AM_block_ptr = tl.make_block_ptr(
        base=attn_bias + am_offset, shape=(N_CTX, N_CTX),
        strides=(stride_amm, stride_amn), offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_N), order=(1, 0),
    )

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    NEG_INF = -(1 << 20)
    m_i = tl.zeros([BLOCK_M], dtype=tl.int32) + NEG_INF
    l_i = tl.zeros([BLOCK_M], dtype=tl.int32) + 1
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.int32)

    q = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")

    for start_n in range(0, N_CTX, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        k = tl.load(K_block_ptr, boundary_check=(1,), padding_option="zero")
        bias = tl.load(AM_block_ptr, boundary_check=(0, 1), padding_option="zero")
        qk = tl.dot(q, k, out_dtype=tl.int32)
        padding = (offs_m < N_CTX)[:, None] & ((start_n + offs_n) < N_CTX)[None, :]
        qk = tl.where(padding, qk + bias, NEG_INF)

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
        AM_block_ptr = tl.advance(AM_block_ptr, (0, BLOCK_N))

    # acc / l as a per-row reciprocal: BLOCK_M of them instead of a whole tile
    inv_l = recip_q31(l_i)
    acc = (libdevice.mulhi(acc << 6, inv_l[:, None]) + 16) >> 5
    tl.store(O_block_ptr, acc.to(Out.type.element_ty), boundary_check=(0,))
