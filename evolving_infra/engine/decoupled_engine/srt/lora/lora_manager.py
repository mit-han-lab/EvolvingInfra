# SPDX-License-Identifier: Apache-2.0
"""Minimal LoRAManager shim (LoRA disabled in lean build)."""


class LoRAManager:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("LoRA is disabled in this lean EvolvingInfra engine build.")


def init_lora_cuda_graph_moe_buffers(*args, **kwargs):
    del args, kwargs
    return None
