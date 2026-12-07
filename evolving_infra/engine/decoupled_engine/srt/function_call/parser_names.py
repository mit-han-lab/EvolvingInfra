"""Tool-call parser names, kept in a dependency-free module.

`server_args` needs these for the `--tool-call-parser` CLI choices, and
importing `function_call_parser` for them costs seconds (OpenAI protocol
models -> xgrammar -> transformers -> torch.distributed).
"""

TOOL_CALL_PARSER_NAMES = [
    "deepseekv3",
    "deepseekv31",
    "deepseekv32",
    "deepseekv4",
    "deepseekv41",
    "glm",
    "glm45",
    "glm47",
    "response_template",
]
