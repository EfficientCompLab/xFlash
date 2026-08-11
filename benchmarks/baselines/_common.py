import triton

KEYS = ['N_CTX', 'HEAD_DIM']


def default_configs():
    return [triton.Config({'BLOCK_M': bm, 'BLOCK_N': bn}, num_warps=w, num_stages=s)
            for bm, bn in [(32, 32), (32, 64), (64, 64)]
            for w in [2, 4] for s in [1, 2, 3]]
