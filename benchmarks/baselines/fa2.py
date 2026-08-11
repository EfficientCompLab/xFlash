# FlashAttention-2 (FP16) Triton baseline with PEEL_FIRST / STORE_LSE switches.
import torch
import triton
import triton.language as tl

from ._common import KEYS, default_configs


@triton.jit
def _inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
           start_m, sm_scale,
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
    V_block_ptr = tl.advance(V_block_ptr, (lo, 0))

    if PEEL and STAGE == 3:
        if EVEN_CTX:
            k = tl.load(K_block_ptr)
            qk = tl.dot(q, k) * sm_scale
        else:
            k = tl.load(K_block_ptr, boundary_check=(1,), padding_option="zero")
            qk = tl.dot(q, k)
            padding = (offs_m < N_CTX)[:, None] & (offs_n < N_CTX)[None, :]
            qk = tl.where(padding, qk, -1.0e6) * sm_scale
        m_i = tl.max(qk, 1)
        p0 = tl.math.exp(qk - m_i[:, None])
        l_i = tl.sum(p0, 1)
        if EVEN_CTX:
            v = tl.load(V_block_ptr)
        else:
            v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
        acc = tl.dot(p0.to(tl.float16), v, acc)
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))
        lo = BLOCK_N

    for start_n in range(lo, hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        if EVEN_CTX:
            k = tl.load(K_block_ptr)
        else:
            k = tl.load(K_block_ptr, boundary_check=(1,), padding_option="zero")
        qk = tl.dot(q, k)
        if not EVEN_CTX:
            padding = (offs_m < N_CTX)[:, None] & ((start_n + offs_n) < N_CTX)[None, :]
            qk = tl.where(padding, qk, -1.0e6)
        if STAGE == 2:
            mask = offs_m[:, None] >= (start_n + offs_n[None, :])
            qk = qk * sm_scale + tl.where(mask, 0, -1.0e6)
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
        else:
            qk = qk * sm_scale
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
        p = tl.math.exp(qk)
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        if EVEN_CTX:
            v = tl.load(V_block_ptr)
        else:
            v = tl.load(V_block_ptr, boundary_check=(0,), padding_option="zero")
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_ij
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))
        K_block_ptr = tl.advance(K_block_ptr, (0, BLOCK_N))
    return acc, l_i, m_i


@triton.autotune(configs=default_configs(), key=KEYS)
@triton.heuristics({'EVEN_CTX': lambda a: a['N_CTX'] % a['BLOCK_M'] == 0 and a['N_CTX'] % a['BLOCK_N'] == 0})
@triton.jit
def fa2_kernel(
    Q, K, V, sm_scale, M, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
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

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    if EVEN_CTX:
        q = tl.load(Q_block_ptr)
    else:
        q = tl.load(Q_block_ptr, boundary_check=(0,), padding_option="zero")

    if STAGE & 1:
        acc, l_i, m_i = _inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
                               start_m, sm_scale,
                               BLOCK_M, HEAD_DIM, BLOCK_N,
                               4 - STAGE, offs_m, offs_n, N_CTX, EVEN_CTX, PEEL_FIRST)
    if STAGE & 2:
        acc, l_i, m_i = _inner(acc, l_i, m_i, q, K_block_ptr, V_block_ptr,
                               start_m, sm_scale,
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
        raise NotImplementedError("fa2 baseline: attn_mask unsupported")
    out_dtype = query.dtype
    query, key, value = query.half(), key.half(), value.half()
    HEAD_DIM = query.shape[-1]
    assert HEAD_DIM in {16, 32, 64, 128, 256}
    o = torch.empty_like(value)
    if scale is None:
        scale = 1.0 / (HEAD_DIM ** 0.5)
    Z, H, N = query.shape[0], query.shape[1], query.shape[2]
    M = torch.empty((Z, H, N), device=query.device, dtype=torch.float32) \
        if store_lse else torch.empty(1, device=query.device, dtype=torch.float32)
    grid = lambda args: (triton.cdiv(N, args["BLOCK_M"]), Z, H)

    def run():
        fa2_kernel[grid](
            query, key, value, scale, M, o,
            *query.stride(), *key.stride(), *value.stride(), *o.stride(),
            Z, H, N, HEAD_DIM=HEAD_DIM,
            STAGE=3 if is_causal else 1,
            PEEL_FIRST=peel_first, STORE_LSE=store_lse)

    if return_mode == 'latency':
        from qflash.timing import graph_bench
        return graph_bench(run)
    run()
    return o.to(out_dtype)


kernels = [fa2_kernel]
