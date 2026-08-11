import triton
import triton.language as tl

NEG_INF_F = tl.constexpr(-1.0e6)


def swin_configs():
    return [triton.Config({'BLOCK_M': bm, 'BLOCK_N': bn}, num_warps=w,
                          num_stages=s, **({'maxnreg': mn} if mn else {}))
            for bm, bn in [(32, 64), (64, 64)]
            for w in [2, 4] for s in [1, 3] for mn in [None, 192]]
