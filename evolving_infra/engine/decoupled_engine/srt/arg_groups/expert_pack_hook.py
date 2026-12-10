"""Expert-pack GGUF streaming is not included in this lean EvolvingInfra build."""
from typing import Any

from decoupled_engine.srt.arg_groups.overrides import resolving_view


def handle_expert_pack(server_args: Any) -> None:
    cfg = resolving_view(server_args)
    if cfg.load_format == "expert_pack":
        raise ValueError("load_format='expert_pack' (GGUF) is not included in this lean build.")
