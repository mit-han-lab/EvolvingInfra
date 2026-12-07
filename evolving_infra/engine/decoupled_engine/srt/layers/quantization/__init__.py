# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import Dict, Type

from decoupled_engine.srt.layers.quantization.base_config import QuantizationConfig
from decoupled_engine.srt.layers.quantization.blockwise_int8 import BlockInt8Config
from decoupled_engine.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from decoupled_engine.srt.layers.quantization.fp8 import Fp8Config
from decoupled_engine.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptFp8Config,
    ModelOptMixedPrecisionConfig,
)
from decoupled_engine.srt.layers.quantization.mxfp4 import Mxfp4Config
from decoupled_engine.srt.layers.quantization.nvfp4_online import NvFp4OnlineConfig
from decoupled_engine.srt.layers.quantization.w4afp8 import W4AFp8Config
from decoupled_engine.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config
from decoupled_engine.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from decoupled_engine.srt.platforms import current_platform
from decoupled_engine.srt.utils import cpu_has_amx_support, is_cpu, is_cuda

BASE_QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {
    "fp8": Fp8Config,
    "mxfp8": Fp8Config,
    "blockwise_int8": BlockInt8Config,
    "modelopt": ModelOptFp8Config,
    "modelopt_fp8": ModelOptFp8Config,
    "modelopt_fp4": ModelOptFp4Config,
    "nvfp4_online": NvFp4OnlineConfig,
    "modelopt_mixed": ModelOptMixedPrecisionConfig,
    "w8a8_int8": W8A8Int8Config,
    "w8a8_fp8": W8A8Fp8Config,
    "compressed-tensors": CompressedTensorsConfig,
    "w4afp8": W4AFp8Config,
}

if is_cpu() or is_cuda():
    BASE_QUANTIZATION_METHODS["mxfp4"] = Mxfp4Config

CPU_QUANTIZATION_METHODS = {
    "fp8": Fp8Config,
    "w8a8_int8": W8A8Int8Config,
    "compressed-tensors": CompressedTensorsConfig,
    "mxfp4": Mxfp4Config,
}

QUANTIZATION_METHODS = {**BASE_QUANTIZATION_METHODS}


def get_quantization_config(quantization: str) -> Type[QuantizationConfig]:
    if quantization not in QUANTIZATION_METHODS:
        raise ValueError(
            f"Invalid quantization method: {quantization}. "
            f"Available methods: {list(QUANTIZATION_METHODS.keys())}"
        )
    if is_cpu() and cpu_has_amx_support():
        if quantization not in CPU_QUANTIZATION_METHODS:
            raise ValueError(
                f"Invalid quantization method on CPU: {quantization}. "
                f"Available methods on CPU: {list(QUANTIZATION_METHODS.keys())}"
            )
        return CPU_QUANTIZATION_METHODS[quantization]

    if current_platform.is_out_of_tree():
        config = current_platform.get_quantization_config(quantization)
        if config is not None:
            return config

    return QUANTIZATION_METHODS[quantization]
