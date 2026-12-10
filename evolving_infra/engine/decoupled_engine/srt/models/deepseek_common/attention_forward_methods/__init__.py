from .forward_methods import AttnForwardMethod
from .forward_mha import DeepseekMHAForwardMixin
from .forward_mla import DeepseekMLAForwardMixin
from .forward_mla_fused_rope_cpu import DeepseekMLACpuForwardMixin


class DeepseekMHARocmForwardMixin:
    pass


class DeepseekMLAFusedRopeRocmForwardMixin:
    pass


class DeepseekMLARocmForwardMixin:
    pass

__all__ = [
    "AttnForwardMethod",
    "DeepseekMHAForwardMixin",
    "DeepseekMHARocmForwardMixin",
    "DeepseekMLACpuForwardMixin",
    "DeepseekMLAForwardMixin",
    "DeepseekMLAFusedRopeRocmForwardMixin",
    "DeepseekMLARocmForwardMixin",
]
