# SPDX-License-Identifier: Apache-2.0
"""Minimal LoRA utility shim (LoRA disabled in lean build)."""


def kv_b_lora_correction(_module):
    return None
