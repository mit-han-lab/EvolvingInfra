# SPDX-License-Identifier: Apache-2.0
"""Minimal LoRA layer compatibility shims (LoRA disabled in lean build)."""
from torch import nn


class BaseLayerWithLoRA(nn.Module):
    pass


def unwrap_lora_layer(module):
    return module
