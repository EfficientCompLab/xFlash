import triton

KEYS = ['N_CTX', 'HEAD_DIM']


def default_configs():
    return [triton.Config({'BLOCK_M': bm, 'BLOCK_N': bn}, num_warps=w, num_stages=s)
            for bm, bn in [(32, 32), (32, 64), (64, 64)]
            for w in [2, 4] for s in [1, 2, 3]] + [
        triton.Config({'BLOCK_M': 16, 'BLOCK_N': 128}, num_warps=4, num_stages=4, maxnreg=192),
        triton.Config({'BLOCK_M': 32, 'BLOCK_N': 128}, num_warps=4, num_stages=1, maxnreg=192),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=4, num_stages=1, maxnreg=96),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=2, num_stages=3, maxnreg=192),
    ]
