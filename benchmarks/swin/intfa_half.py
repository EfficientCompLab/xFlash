# INT-FlashAttention with the O(N) in-kernel Swin bias; FULL_INT8 switches the
# PV matmul between fp16 (half) and int8 (full).
import torch
import triton
import triton.language as tl

from qflash.kernel_swin import (KEYS, LOG2E, load_rel_bias, load_region_pair,
                                swin_grid)

from ._common import NEG_INF_F, swin_configs


@triton.autotune(configs=swin_configs(), key=KEYS)
@triton.jit
def intfa_swin_kernel(
    Q, K, V, Out, Table, Region, Q_scale, K_scale,
    v_scale, sm_scale,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    stride_tr, stride_th, stride_rw,
    stride_s1, stride_s2, stride_s3,
    NUM_WIN,
    N_CTX: tl.constexpr, HEAD_DIM: tl.constexpr,
    WIN_H: tl.constexpr, WIN_W: tl.constexpr,
    HAS_REGION: tl.constexpr, FULL_INT8: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_z = tl.program_id(1)
    off_h = tl.program_id(2)
    z64 = off_z.to(tl.int64)
    h64 = off_h.to(tl.int64)
    q_off = z64 * stride_qz + h64 * stride_qh
    k_off = z64 * stride_kz + h64 * stride_kh
    v_off = z64 * stride_vz + h64 * stride_vh
    o_off = z64 * stride_oz + h64 * stride_oh
    scl = z64 * stride_s1 + h64 * stride_s2
    win_id = off_z % NUM_WIN

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + q_off + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk,
                mask=offs_m[:, None] < N_CTX, other=0)
    q_s = tl.load(Q_scale + scl + offs_m * stride_s3, mask=offs_m < N_CTX, other=0.0)

    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    # first block peeled: m_i is -inf there, so both rescales act on zeros
    offs_n = tl.arange(0, BLOCK_N)
    valid = (offs_m < N_CTX)[:, None] & (offs_n < N_CTX)[None, :]
    k = tl.load(K + k_off + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kk,
                mask=(offs_n < N_CTX)[None, :], other=0)
    k_s = tl.load(K_scale + scl + offs_n * stride_s3, mask=offs_n < N_CTX, other=0.0)
    qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32)
    qk = qk * q_s[:, None] * k_s[None, :] * sm_scale
    qk += load_rel_bias(Table, offs_m, offs_n, valid, off_h,
                        stride_tr, stride_th, WIN_H, WIN_W).to(tl.float32)
    if HAS_REGION:
        valid = valid & load_region_pair(Region, win_id, offs_m, offs_n, N_CTX, stride_rw)
    qk = tl.where(valid, qk, NEG_INF_F)
    m_i = tl.max(qk, 1)
    p = tl.math.exp2(qk - m_i[:, None])
    l_i = tl.sum(p, 1)
    v = tl.load(V + v_off + offs_n[:, None] * stride_vk + offs_d[None, :] * stride_vn,
                mask=(offs_n < N_CTX)[:, None], other=0)
    if FULL_INT8:
        p8 = (p * 127 + 0.5).to(tl.int8)
        acc += tl.dot(p8, v, out_dtype=tl.int32).to(tl.float32) * (v_scale / 127)
    else:
        acc = tl.dot(p.to(tl.float16), v, acc)

    for start_n in range(BLOCK_N, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid = (offs_m < N_CTX)[:, None] & (offs_n < N_CTX)[None, :]
        k = tl.load(K + k_off + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kk,
                    mask=(offs_n < N_CTX)[None, :], other=0)
        k_s = tl.load(K_scale + scl + offs_n * stride_s3, mask=offs_n < N_CTX, other=0.0)
        qk = tl.dot(q, k, out_dtype=tl.int32).to(tl.float32)
        qk = qk * q_s[:, None] * k_s[None, :] * sm_scale
        qk += load_rel_bias(Table, offs_m, offs_n, valid, off_h,
                            stride_tr, stride_th, WIN_H, WIN_W).to(tl.float32)
        if HAS_REGION:
            valid = valid & load_region_pair(Region, win_id, offs_m, offs_n, N_CTX, stride_rw)
        qk = tl.where(valid, qk, NEG_INF_F)

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + v_off + offs_n[:, None] * stride_vk + offs_d[None, :] * stride_vn,
                    mask=(offs_n < N_CTX)[:, None], other=0)
        if FULL_INT8:
            p8 = (p * 127 + 0.5).to(tl.int8)
            acc += tl.dot(p8, v, out_dtype=tl.int32).to(tl.float32) * (v_scale / 127)
        else:
            acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_ij

    acc = acc / l_i[:, None]
    tl.store(Out + o_off + offs_m[:, None] * stride_om + offs_d[None, :] * stride_on,
             acc.to(Out.type.element_ty), mask=offs_m[:, None] < N_CTX)


def _forward(query, key, value, table, window_size, regions=None,
             scale=None, return_mode='output', full_int8=False):
    Z, H, N, D = query.shape
    wh, ww = window_size
    scale = (scale or 1.0 / D ** 0.5) * LOG2E
    q_scale = query.abs().amax(-1) / 127
    k_scale = key.abs().amax(-1) / 127
    qi = torch.clamp(torch.round(query / q_scale.unsqueeze(-1)), -128, 127).to(torch.int8)
    ki = torch.clamp(torch.round(key / k_scale.unsqueeze(-1)), -128, 127).to(torch.int8)
    if full_int8:
        v_scale = (value.abs().amax() / 127).item()
        vi = torch.clamp(torch.round(value / v_scale), -128, 127).to(torch.int8)
    else:
        v_scale, vi = 1.0, value.to(torch.float16)
    o = torch.empty(Z, H, N, D, dtype=torch.float16, device=query.device)
    tb = (table.float() * LOG2E).contiguous()
    reg = regions if regions is not None else torch.zeros(1, 1, dtype=torch.int32,
                                                          device=query.device)
    num_win = regions.shape[0] if regions is not None else 1

    def run():
        intfa_swin_kernel[swin_grid(N, Z, H)](
            qi, ki, vi, o, tb, reg, q_scale, k_scale, v_scale, scale,
            *qi.stride(), *ki.stride(), *vi.stride(), *o.stride(),
            tb.stride(0), tb.stride(1), reg.stride(0),
            *q_scale.stride(),
            num_win, N_CTX=N, HEAD_DIM=D, WIN_H=wh, WIN_W=ww,
            HAS_REGION=regions is not None, FULL_INT8=full_int8)

    if return_mode == 'latency':
        from qflash.timing import graph_bench
        return graph_bench(run)
    run()
    return o


def forward(query, key, value, table, window_size, **kw):
    return _forward(query, key, value, table, window_size, full_int8=False, **kw)


kernels = [intfa_swin_kernel]
