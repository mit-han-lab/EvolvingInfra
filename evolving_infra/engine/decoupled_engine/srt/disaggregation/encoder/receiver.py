# SPDX-License-Identifier: Apache-2.0
"""Minimal encoder-disaggregation shim (encoder disaggregation disabled in lean build)."""


class EmbeddingData:
    pass


class BaseMMReceiver:
    pass


def create_mm_receiver(*_args, **_kwargs):
    return None
