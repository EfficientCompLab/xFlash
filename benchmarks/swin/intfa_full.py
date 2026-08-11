# INT-FlashAttention (full INT8) over the shared Swin kernel in intfa_half.py.
from .intfa_half import _forward, intfa_swin_kernel


def forward(query, key, value, table, window_size, **kw):
    return _forward(query, key, value, table, window_size, full_int8=True, **kw)


kernels = [intfa_swin_kernel]
