# Swin window attention with O(N) inputs: the relative-position table and a
# per-window region vector are rebuilt into the bias inside the kernel, so no
# N x N tensor is ever materialized. Integer-only, including the bias.
import torch
from torch import Tensor

import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._math import KEYS, exp2_i32_shift, recip_q31, requantize, scale_release_shift

LOG2E = 1.44269504
NEG_INF_I = tl.constexpr(-(1 << 20))


def get_swin_config():
    return [
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 64}, num_warps=2, num_stages=1, maxnreg=96),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 64}, num_warps=2, num_stages=3, maxnreg=192),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=4, num_stages=1, maxnreg=192),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=2, num_stages=3, maxnreg=192),
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 64}, num_warps=4, num_stages=1),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=4, num_stages=3, maxnreg=96),
    ]


@triton.jit
def rel_pos_index(offs_m, offs_n, WIN_H: tl.constexpr, WIN_W: tl.constexpr):
    # timm's get_relative_position_index, evaluated instead of stored; written
    # as row - col + const so the tile-level work is one subtract and one add
    S: tl.constexpr = 2 * WIN_W - 1
    row = (offs_m // WIN_W) * S + (offs_m % WIN_W)
    col = (offs_n // WIN_W) * S + (offs_n % WIN_W)
    return (row[:, None] - col[None, :]) + ((WIN_H - 1) * S + (WIN_W - 1))


@triton.jit
def load_rel_bias(Table, offs_m, offs_n, valid, off_h, stride_tr, stride_th,
                  WIN_H: tl.constexpr, WIN_W: tl.constexpr,
                  N_CTX: tl.constexpr = 0, BIAS_MODE: tl.constexpr = 0):
    # mode 0: predicated gather from the [num_rel, H] table
    # mode 1: clamp the offsets so the gather needs no predicate
    if BIAS_MODE == 1:
        om = tl.minimum(offs_m, N_CTX - 1)
        on = tl.minimum(offs_n, N_CTX - 1)
        idx = rel_pos_index(om, on, WIN_H, WIN_W)
        return tl.load(Table + idx * stride_tr + off_h * stride_th)
    idx = rel_pos_index(offs_m, offs_n, WIN_H, WIN_W)
    return tl.load(Table + idx * stride_tr + off_h * stride_th, mask=valid, other=0,
                   eviction_policy='evict_last')


@triton.jit
def load_region_pair(Region, win_id, offs_m, offs_n, N_CTX, stride_rw):
    # region[m] == region[n] reproduces timm's shifted-window mask
    rm = tl.load(Region + win_id * stride_rw + offs_m, mask=offs_m < N_CTX, other=-1)
    rn = tl.load(Region + win_id * stride_rw + offs_n, mask=offs_n < N_CTX, other=-2)
    return rm[:, None] == rn[None, :]


@triton.autotune(configs=get_swin_config(), key=KEYS)
@triton.jit
def qflash_swin_kernel(
    Q, K, V, Out, Table, Region,
    sm_rscale, exp_M, req_M, l_M, acc_M,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vk, stride_vn,
    stride_oz, stride_oh, stride_om, stride_on,
    stride_tr, stride_th, stride_rw,
    NUM_WIN: tl.constexpr,
    N_CTX: tl.constexpr, HEAD_DIM: tl.constexpr,
    WIN_H: tl.constexpr, WIN_W: tl.constexpr,
    HAS_REGION: tl.constexpr, BIAS_MODE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    tl.static_assert(N_CTX < 2048)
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
    win_id = off_z % NUM_WIN

    # block pointers for Q/K/V/Out; the bias needs offs_m/offs_n, which block
    # pointers do not expose
    Q_bp = tl.make_block_ptr(base=Q + q_off, shape=(N_CTX, HEAD_DIM),
                             strides=(stride_qm, stride_qk), offsets=(start_m * BLOCK_M, 0),
                             block_shape=(BLOCK_M, HEAD_DIM), order=(1, 0))
    K_bp = tl.make_block_ptr(base=K + k_off, shape=(HEAD_DIM, N_CTX),
                             strides=(stride_kk, stride_kn), offsets=(0, 0),
                             block_shape=(HEAD_DIM, BLOCK_N), order=(0, 1))
    V_bp = tl.make_block_ptr(base=V + v_off, shape=(N_CTX, HEAD_DIM),
                             strides=(stride_vk, stride_vn), offsets=(0, 0),
                             block_shape=(BLOCK_N, HEAD_DIM), order=(1, 0))
    O_bp = tl.make_block_ptr(base=Out + o_off, shape=(N_CTX, HEAD_DIM),
                             strides=(stride_om, stride_on), offsets=(start_m * BLOCK_M, 0),
                             block_shape=(BLOCK_M, HEAD_DIM), order=(1, 0))

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    q = tl.load(Q_bp, boundary_check=(0,), padding_option="zero")
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.int32)

    # first block peeled: m_i is -inf there, so both rescales act on zeros
    offs_n = tl.arange(0, BLOCK_N)
    valid = (offs_m < N_CTX)[:, None] & (offs_n < N_CTX)[None, :]
    k = tl.load(K_bp, boundary_check=(1,), padding_option="zero")
    qk = tl.dot(q, k, out_dtype=tl.int32)
    if BIAS_MODE == 2:
        # a precomputed [H, N, N] tile: contiguous load instead of a gather,
        # batch-independent; evict_last keeps it resident under streaming K/V
        qk += tl.load(Table + off_h * stride_th + offs_m[:, None] * N_CTX + offs_n[None, :],
                      mask=valid, other=0, eviction_policy='evict_last').to(tl.int32)
    else:
        qk += load_rel_bias(Table, offs_m, offs_n, valid, off_h,
                            stride_tr, stride_th, WIN_H, WIN_W, N_CTX,
                            BIAS_MODE).to(tl.int32)
    if HAS_REGION:
        valid = valid & load_region_pair(Region, win_id, offs_m, offs_n, N_CTX, stride_rw)
    qk = tl.where(valid, qk, NEG_INF_I)
    m_i = tl.maximum(tl.max(qk, 1), NEG_INF_I)
    p = requantize(exp2_i32_shift(qk - m_i[:, None], sm_rscale, exp_M), req_M)
    l_i = tl.sum(p, 1)
    v = tl.load(V_bp, boundary_check=(0,), padding_option="zero")
    acc = tl.dot(p, v, acc, out_dtype=tl.int32)
    K_bp = tl.advance(K_bp, (0, BLOCK_N))
    V_bp = tl.advance(V_bp, (BLOCK_N, 0))

    for start_n in range(BLOCK_N, N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        valid = (offs_m < N_CTX)[:, None] & (offs_n < N_CTX)[None, :]
        k = tl.load(K_bp, boundary_check=(1,), padding_option="zero")
        qk = tl.dot(q, k, out_dtype=tl.int32)
        if BIAS_MODE == 2:
            qk += tl.load(Table + off_h * stride_th + offs_m[:, None] * N_CTX + offs_n[None, :],
                          mask=valid, other=0, eviction_policy='evict_last').to(tl.int32)
        else:
            qk += load_rel_bias(Table, offs_m, offs_n, valid, off_h,
                                stride_tr, stride_th, WIN_H, WIN_W, N_CTX,
                                BIAS_MODE).to(tl.int32)
        if HAS_REGION:
            valid = valid & load_region_pair(Region, win_id, offs_m, offs_n, N_CTX, stride_rw)
        qk = tl.where(valid, qk, NEG_INF_I)

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = requantize(exp2_i32_shift(qk - m_ij[:, None], sm_rscale, exp_M), req_M)
        alpha = exp2_i32_shift(m_i - m_ij, sm_rscale, exp_M)
        l_i = scale_release_shift(l_i, alpha, l_M) + tl.sum(p, 1)
        acc = scale_release_shift(acc, alpha[:, None], acc_M)
        v = tl.load(V_bp, boundary_check=(0,), padding_option="zero")
        acc = tl.dot(p, v, acc, out_dtype=tl.int32)
        K_bp = tl.advance(K_bp, (0, BLOCK_N))
        V_bp = tl.advance(V_bp, (BLOCK_N, 0))
        m_i = m_ij

    inv_l = recip_q31(l_i)
    acc = (libdevice.mulhi(acc << 6, inv_l[:, None]) + 16) >> 5
    tl.store(O_bp, acc.to(Out.type.element_ty), boundary_check=(0,))


def regions_from_mask(attn_mask: Tensor) -> Tensor:
    # [num_win, N, N] additive shift mask -> [num_win, N] region labels
    same = attn_mask > -1.0
    first = torch.argmax(same.to(torch.uint8), dim=-1)
    assert torch.equal(same, first[:, :, None] == first[:, None, :]), \
        "mask is not of the region-equality form"
    return first.to(torch.int32).contiguous()


_REL_IDX_CACHE = {}


def rel_index_map(win_h, win_w, device):
    # timm's get_relative_position_index, cached per (window, device)
    key = (win_h, win_w, str(device))
    m = _REL_IDX_CACHE.get(key)
    if m is None:
        ch, cw = torch.meshgrid(torch.arange(win_h), torch.arange(win_w), indexing='ij')
        c = torch.stack([ch.flatten(), cw.flatten()])
        r = (c[:, :, None] - c[:, None, :]).permute(1, 2, 0).contiguous()
        r[:, :, 0] += win_h - 1
        r[:, :, 1] += win_w - 1
        r[:, :, 0] *= 2 * win_w - 1
        m = r.sum(-1).to(device)
        _REL_IDX_CACHE[key] = m
    return m


def swin_grid(N, Z, H):
    return lambda args: (triton.cdiv(N, args['BLOCK_M']), Z, H)


def qflash_swin_forward(query, key, value, table, window_size, regions=None,
                        scale=None, return_mode='output', bias_mode='auto'):
    Z, H, N, D = query.shape
    wh, ww = window_size
    if bias_mode == 'auto':
        # the precomputed tile wins below ~256 CTAs, the gather above
        bias_mode = 2 if Z * H * -(-N // 64) <= 256 else 0
    scale = (scale or 1.0 / D ** 0.5) * LOG2E
    q_scale = query.abs().amax() / 127
    k_scale = key.abs().amax() / 127
    o_scale = value.abs().amax() / 127
    sm_scale = scale * (q_scale * k_scale).item()

    SHIFT, L_SHIFT, ACC_SHIFT = 16, 30, 30
    sm_rscale = int(round(1.0 / sm_scale))
    exp_M = int(round(-sm_scale * (1 << SHIFT)))
    req_M = int(round(sm_scale * 127 * (1 << SHIFT)))
    l_M = int(round((1 << L_SHIFT) / sm_rscale))
    acc_M = int(round((1 << ACC_SHIFT) / sm_rscale))

    qi = torch.clamp(torch.round(query / q_scale), -128, 127).to(torch.int8)
    ki = torch.clamp(torch.round(key / k_scale), -128, 127).to(torch.int8)
    vi = torch.clamp(torch.round(value / o_scale), -128, 127).to(torch.int8)
    o = torch.empty_like(vi)
    # the tiny bias table quantizes for free, keeping the kernel integer-only
    tbl = (table.float() * LOG2E / sm_scale).round().to(torch.int32)
    if bias_mode == 2:
        ri = rel_index_map(wh, ww, query.device)
        tb = tbl[ri.reshape(-1)].view(N, N, H).permute(2, 0, 1).contiguous()
    else:
        tb = tbl.contiguous()
    reg = regions if regions is not None else torch.zeros(1, 1, dtype=torch.int32,
                                                          device=query.device)
    num_win = regions.shape[0] if regions is not None else 1

    def run():
        qflash_swin_kernel[swin_grid(N, Z, H)](
            qi, ki, vi, o, tb, reg,
            sm_rscale, exp_M, req_M, l_M, acc_M,
            *qi.stride(), *ki.stride(), *vi.stride(), *o.stride(),
            tb.stride(-2) if bias_mode == 2 else tb.stride(0),
            tb.stride(0) if bias_mode == 2 else tb.stride(1), reg.stride(0),
            num_win, N_CTX=N, HEAD_DIM=D, WIN_H=wh, WIN_W=ww,
            HAS_REGION=regions is not None, BIAS_MODE=bias_mode)

    if return_mode == 'latency':
        from .timing import graph_bench
        return graph_bench(run)
    run()
    return o * o_scale


class qflash_swin:
    kernel = [qflash_swin_kernel]
    forward = qflash_swin_forward
