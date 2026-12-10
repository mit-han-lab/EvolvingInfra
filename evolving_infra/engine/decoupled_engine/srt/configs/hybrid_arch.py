from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from decoupled_engine.srt.configs.model_config import ModelConfig


def _get_linear_attn_registry_result(model_config: ModelConfig) -> Any:
    return model_config.linear_attn_registry_result


def qwen3_next_config(model_config: ModelConfig):
    del model_config
    return None


def hybrid_lightning_config(model_config: ModelConfig):
    del model_config
    return None


def hybrid_gdn_config(model_config: ModelConfig):
    del model_config
    return None


def mamba2_config(model_config: ModelConfig):
    del model_config
    return None


def kimi_linear_config(model_config: ModelConfig):
    del model_config
    return None


def glm5_next_config(model_config: ModelConfig):
    hf_config = model_config.hf_config
    if (
        getattr(hf_config, "model_type", None) == "glm5_next"
        and not model_config.is_draft_model
    ):
        return hf_config.get_text_config()
    return None


def hybrid_kda_config(model_config: ModelConfig):
    return glm5_next_config(model_config)


def linear_attn_model_spec(model_config: ModelConfig):
    result = _get_linear_attn_registry_result(model_config)
    return result[0] if result else None


def mambaish_config(model_config: ModelConfig):
    existing = hybrid_kda_config(model_config)
    if existing:
        return existing
    result = _get_linear_attn_registry_result(model_config)
    return result[1] if result else None
