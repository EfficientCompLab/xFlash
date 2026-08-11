# INT-FlashAttention (full INT8), per-token Q/K and per-(batch, head) V scales.
# Reference: https://github.com/INT-FlashAttention2024/INT-FlashAttention
import torch
import triton
import triton.language as tl

from ._common import KEYS, default_configs


@triton.jit
def _inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
           q_scale, K_block_scale_ptr, v_scale,
           start_m, qk_scale,
           BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr,
           STAGE: tl.constexpr, offs_m, offs_n, N_CTX,
           EVEN_CTX: tl.constexpr, PEEL: tl.constexpr):
    # band edges rounded to BLOCK_N so no key block is split, skipped, or OOB
    if STAGE == 1:
        lo, hi = 0, start_m * BLOCK_M // BLOCK_N * BLOCK_N
    elif STAGE == 2:
        lo = start_m * BLOCK_M // BLOCK_N * BLOCK_N
        hi = tl.minimum((start_m + 1) * BLOCK_M, N_CTX)
        lo = tl.multiple_of(lo, BLOCK_N)
    else:
        lo, hi = 0, N_CTX
    K_block_ptr = tl.advance(K_block_ptr, (0, lo))
    K_block_scale_ptr = tl.advance(K_block_scale_ptr, (lo,))
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

    if PEEL and STAGE == 3:
        if EVEN_CTX:
            k = tl.load(K_block_ptr)
            k_scale = tl.load(K_block_scale_ptr)
            qk = tl.dot(q, k).to(tl.float32) * q_scale[:, None] * k_scale
        else:
            k = tl.load(K_block_ptr, boundary_check=(1,), padding_option="zero")
            k_scale = tl.load(K_block_scale_ptr, boundary_check=(0,), padding_option="zero")
            qk = tl.dot(q, k).to(tl.float32) * q_scale[:, None] * k_scale
            padding = (offs_m < N_CTX)[:, None] & (offs_n < N_CTX)[None, :]
            qk = tl.where(padding, qk, -1.0e6)
        m_i = tl.max(qk, 1) * qk_scale
        p0 = tl.math.exp2(qk * qk_scale - m_i[:, None])
        l_i = tl.sum(p0, 1)
        if EVEN_CTX:
            v = tl.load(V_block_ptr)
        else:
            v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
        p8 = ((p0.to(tl.float16) * 127) + 0.5).to(tl.int8)
        acc = tl.dot(p8, v).to(tl.float32) * v_scale / 127
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))
        K_block_scale_ptr = tl.advance(K_block_scale_ptr, (BLOCK_N,))
        lo = BLOCK_N

    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        if EVEN_CTX:
            k = tl.load(K_block_ptr)
        else:
            k = tl.load(K_block_ptr, boundary_check=(1,), padding_option="zero")
        if EVEN_CTX:
            k_scale = tl.load(K_block_scale_ptr)
        else:
            k_scale = tl.load(K_block_scale_ptr, boundary_check=(0,), padding_option="zero")
        qk = tl.dot(q, k).to(tl.float32)
        qk = qk * q_scale[:, None]
        qk = qk * k_scale
        if not EVEN_CTX:
            padding = (offs_m < N_CTX)[:, None] & ((start_n + offs_n) < N_CTX)[None, :]
            qk = tl.where(padding, qk, -1.0e6)
        if STAGE == 2:
            mask = offs_m[:, None] >= (start_n + offs_n[None, :])
            qk = qk * qk_scale + tl.where(mask, 0, -1.0e6)
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
        else:
            m_ij = tl.maximum(m_i, tl.max(qk, 1) * qk_scale)
            qk = qk * qk_scale - m_ij[:, None]
        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        p8 = ((p.to(tl.float16) * 127) + 0.5).to(tl.int8)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        if EVEN_CTX:
            v = tl.load(V_block_ptr)
        else:
            v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
        acc = acc + tl.dot(p8, v).to(tl.float32) * v_scale / 127
        m_i = m_ij
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))
        K_block_scale_ptr = tl.advance(K_block_scale_ptr, (BLOCK_N,))
    return acc, l_i, m_i


@triton.autotune(configs=default_configs(), key=KEYS)
@triton.heuristics({'EVEN_CTX': lambda a: a['N_CTX'] % a['BLOCK_M'] == 0 and a['N_CTX'] % a['BLOCK_N'] == 0})
@triton.jit
def intfa_full_kernel(
    Q, K, V, Q_scale, K_scale, V_scale, sm_scale, M, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    stride_s1, stride_s2, stride_s3,
    stride_v1, stride_v2,
    Z, H, N_CTX,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    EVEN_CTX: tl.constexpr,
    PEEL_FIRST: tl.constexpr,
    STORE_LSE: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)
    off_h = tl.program_id(2)
    off_hz = off_z * H + off_h
    z64 = off_z.to(tl.int64)
    h64 = off_h.to(tl.int64)
    q_off = z64 * stride_qz + h64 * stride_qh
    k_off = z64 * stride_kz + h64 * stride_kh
    v_off = z64 * stride_vz + h64 * stride_vh
    o_off = z64 * stride_oz + h64 * stride_oh
    scl_off = z64 * stride_s1 + h64 * stride_s2
    vscl_off = z64 * stride_v1 + h64 * stride_v2

    Q_block_ptr = tl.make_block_ptr(
        base=Q + q_off, shape=(N_CTX, HEAD_DIM),
        strides=(stride_qm, stride_qk), offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM), order=(1, 0))
    V_block_ptr = tl.make_block_ptr(
        base=V + v_off, shape=(N_CTX, HEAD_DIM),
        strides=(stride_vk, stride_vn), offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM), order=(1, 0))
    K_block_ptr = tl.make_block_ptr(
        base=K + k_off, shape=(HEAD_DIM, N_CTX),
        strides=(stride_kk, stride_kn), offsets=(0, 0),
        block_shape=(HEAD_DIM, BLOCK_N), order=(0, 1))
    O_block_ptr = tl.make_block_ptr(
        base=Out + o_off, shape=(N_CTX, HEAD_DIM),
        strides=(stride_om, stride_on), offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM), order=(1, 0))
    Q_block_scale_ptr = tl.make_block_ptr(
        base=Q_scale + scl_off, shape=(N_CTX,), strides=(stride_s3,),
        offsets=(start_m * BLOCK_M,), block_shape=(BLOCK_M,), order=(0,))
    K_block_scale_ptr = tl.make_block_ptr(
        base=K_scale + scl_off, shape=(N_CTX,), strides=(stride_s3,),
        offsets=(0,), block_shape=(BLOCK_N,), order=(0,))

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504
    if EVEN_CTX:
        q = tl.load(Q_block_ptr)
    else:
        q = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")
    if EVEN_CTX:
        q_scale = tl.load(Q_block_scale_ptr)
    else:
        q_scale = tl.load(Q_block_scale_ptr, boundary_check=(0,), padding_option="zero")
    v_scale = tl.load(V_scale + vscl_off)

    if STAGE & 1:
        acc, l_i, m_i = _inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
                               q_scale, K_block_scale_ptr, v_scale,
                               start_m, qk_scale,
                               BLOCK_M, HEAD_DIM, BLOCK_N,
                               4 - STAGE, offs_m, offs_n, N_CTX, EVEN_CTX, PEEL_FIRST)
    if STAGE & 2:
        acc, l_i, m_i = _inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
                               q_scale, K_block_scale_ptr, v_scale,
                               start_m, qk_scale,
                               BLOCK_M, HEAD_DIM, BLOCK_N,
                               2, offs_m, offs_n, N_CTX, EVEN_CTX, PEEL_FIRST)

    acc = acc / l_i[:, None]
    if STORE_LSE:
        m_i += tl.math.log2(l_i)
        m_ptrs = M + off_hz * N_CTX + offs_m
        tl.store(m_ptrs, m_i, offs_m < N_CTX)
    if EVEN_CTX:
        tl.store(O_block_ptr, acc.to(Out.type.element_ty))
    else:
        tl.store(O_block_ptr, acc.to(Out.type.element_ty), boundary_check=(0,))


def forward(query, key, value, *, attn_mask=None, is_causal=False, scale=None,
            return_mode='output', peel_first=False, store_lse=True):
    if attn_mask is not None:
        raise NotImplementedError("intfa_full baseline: attn_mask unsupported")
    out_dtype = query.dtype
    HEAD_DIM = query.shape[-1]
    assert HEAD_DIM in {16, 32, 64, 128, 256}
    if scale is None:
        scale = 1.0 / (HEAD_DIM ** 0.5)

    q_scale = query.abs().amax(-1) / torch.iinfo(torch.int8).max
    k_scale = key.abs().amax(-1) / torch.iinfo(torch.int8).max
    v_scale = value.abs().amax(dim=(-1, -2)) / torch.iinfo(torch.int8).max
    query = torch.clamp(torch.round(query / q_scale.unsqueeze(-1)), -128, 127).to(torch.int8)
    key = torch.clamp(torch.round(key / k_scale.unsqueeze(-1)), -128, 127).to(torch.int8)
    value = torch.clamp(torch.round(value / v_scale.unsqueeze(-1).unsqueeze(-1)),
                        -128, 127).to(torch.int8)

    Z, H, N = query.shape[0], query.shape[1], query.shape[2]
    o = torch.empty((Z, H, N, HEAD_DIM), device=query.device, dtype=torch.float16)
    M = torch.empty((Z, H, N), device=query.device, dtype=torch.float32) \
        if store_lse else torch.empty(1, device=query.device, dtype=torch.float32)
    grid = lambda args: (triton.cdiv(N, args["BLOCK_M"]), Z, H)

    def run():
        intfa_full_kernel[grid](
            query, key, value, q_scale, k_scale, v_scale, scale, M, o,
            *query.stride(), *key.stride(), *value.stride(), *o.stride(),
            *q_scale.stride(), *v_scale.stride(),
            Z, H, N, HEAD_DIM=HEAD_DIM,
            STAGE=3 if is_causal else 1,
            PEEL_FIRST=peel_first, STORE_LSE=store_lse)

    if return_mode == 'latency':
        from qflash.timing import graph_bench
        return graph_bench(run)
    run()
    return o.to(out_dtype)


kernels = [intfa_full_kernel]
