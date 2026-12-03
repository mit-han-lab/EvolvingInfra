# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""A streamed chunk that holds several complete tool calls emits all of them.

Backport of sgl-project/sglang#50615 (one chunk holds whole calls under MTP or
stream_interval > 1). Needs the engine (``decoupled-engine``).
"""
import json
from unittest.mock import patch

import pytest

pytest.importorskip("torch", reason="needs the engine (decoupled-engine)")
pytest.importorskip("decoupled_engine", reason="needs the engine (decoupled-engine)")

from decoupled_engine.srt.entrypoints.openai.protocol import Function, Tool  # noqa: E402
from decoupled_engine.srt.function_call.core_types import StreamingParseResult  # noqa: E402
from decoupled_engine.srt.function_call.function_call_parser import (  # noqa: E402
    FunctionCallParser,
)
from decoupled_engine.srt.function_call.json_array_parser import JsonArrayParser  # noqa: E402

WEATHER = Tool(
    type="function",
    function=Function(
        name="get_weather",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}},
    ),
)
SEARCH = Tool(
    type="function",
    function=Function(
        name="search",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
    ),
)


def _glm_call(tool_call_parser, city):
    # GLM-4.7 writes the arguments right after the name; GLM-4.5 puts each on a new line.
    sep = "" if tool_call_parser == "glm47" else "\n"
    return (
        f"<tool_call>get_weather{sep}<arg_key>city</arg_key>{sep}"
        f"<arg_value>{city}</arg_value>{sep}</tool_call>"
    )


def _segments(parser, chunk):
    """Each segment as (text, names, arguments)."""
    return [
        (
            text,
            [c.name for c in calls if c.name],
            json.loads("".join(c.parameters for c in calls)) if calls else None,
        )
        for text, calls in parser.parse_stream_segments(chunk)
    ]


def test_glm47_calls_split_by_text_all_come_in_their_chunk():
    parser = FunctionCallParser(tools=[WEATHER], tool_call_parser="glm47")
    chunk = "Sure." + _glm_call("glm47", "Paris") + " Mid " + _glm_call("glm47", "Rome") + " End"
    assert _segments(parser, chunk) == [
        ("Sure.", ["get_weather"], {"city": "Paris"}),
        (" Mid ", ["get_weather"], {"city": "Rome"}),
        (" End", [], None),
    ]


@pytest.mark.parametrize("tool_call_parser", ["glm47", "glm45"])
def test_glm_chunk_with_two_whole_calls_emits_both(tool_call_parser):
    parser = FunctionCallParser(tools=[WEATHER], tool_call_parser=tool_call_parser)
    chunk = _glm_call(tool_call_parser, "Paris") + _glm_call(tool_call_parser, "Rome")
    _, calls = parser.parse_stream_chunk(chunk)
    _, end_calls = parser.parse_stream_end()
    calls += end_calls
    assert [c.name for c in calls if c.name] == ["get_weather", "get_weather"]


def test_json_array_streams_the_arguments_of_whole_calls_once():
    detector = JsonArrayParser()
    text = (
        '[{"name": "get_weather", "parameters": {"city": "Tokyo"}}, '
        '{"name": "search", "parameters": {"query": "restaurants"}}]'
    )
    calls = [
        call
        for result in detector.parse_streaming_segments(text, [WEATHER, SEARCH])
        for call in result.calls
    ]
    calls += detector.finish([WEATHER, SEARCH]).calls

    names, args = {}, {}
    for call in calls:
        if call.name:
            names[call.tool_index] = call.name
        args[call.tool_index] = args.get(call.tool_index, "") + (call.parameters or "")
    assert names == {0: "get_weather", 1: "search"}
    assert {i: json.loads(a) for i, a in args.items()} == {
        0: {"city": "Tokyo"},
        1: {"query": "restaurants"},
    }


def test_chunk_stops_when_a_step_resends_its_buffer():
    # Several detectors' error paths send their whole buffer as text and keep it,
    # so stepping again would send it again.
    detector = JsonArrayParser()

    def resend(new_text, tools):
        detector._buffer += new_text
        return StreamingParseResult(normal_text=detector._buffer)

    with patch.object(detector, "parse_streaming_increment", resend):
        results = detector.parse_streaming_segments("<tool_call>{", [WEATHER])
        results += detector.parse_streaming_segments("", [WEATHER])
    assert [r.normal_text for r in results] == ["<tool_call>{", ""]
