from .kernel import qflash

__all__ = ["qflash"]

try:
    from .attention import QAttention, QWindowAttention, patch_attention
    __all__ += ["QAttention", "QWindowAttention", "patch_attention"]
except ImportError:   # timm is optional; the kernels do not need it
    pass
