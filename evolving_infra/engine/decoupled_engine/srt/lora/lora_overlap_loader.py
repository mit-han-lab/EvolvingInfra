# SPDX-License-Identifier: Apache-2.0
"""Minimal LoRAOverlapLoader shim (LoRA disabled in lean build)."""


class LoRAOverlapLoader:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("LoRA is disabled in this lean EvolvingInfra engine build.")
