"""`/v1/completions` request checks (OpenAIServingCompletion._validate_request) on long token-id prompts."""

from types import SimpleNamespace

from decoupled_engine.srt.entrypoints.openai.protocol import CompletionRequest
from decoupled_engine.srt.entrypoints.openai.serving_completions import (
    OpenAIServingCompletion,
)


class _CountingIds(list):
    """A prompt that counts the tokens read from it."""

    def __init__(self, ids):
        super().__init__(ids)
        self.read = 0

    def __iter__(self):
        for token in list.__iter__(self):
            self.read += 1
            yield token


def _serving():
    serving = OpenAIServingCompletion.__new__(OpenAIServingCompletion)
    serving.template_manager = SimpleNamespace(completion_template_name=None)
    return serving


def _audited(prompt):
    forced = [5, 6, 7]
    request = CompletionRequest(
        model="m", prompt=[1, 2, 3], stream=True, return_token_ids=True, ignore_eos=True,
        temperature=0.0, top_p=1.0, top_k=1, n=1, max_tokens=len(forced),
        forced_output_token_ids=forced, strict_replay_deadline_audit=True,
        disconnect_abort_delay_seconds=0.0, rid="rid_" + "0" * 32,
    )
    request.prompt = prompt
    return request


def test_a_request_without_the_audit_does_not_walk_its_prompt():
    n = 20_000
    prompt = _CountingIds(range(1, n + 1))
    request = CompletionRequest(model="m", prompt=[1], stream=True, max_tokens=8)
    request.prompt = prompt
    assert _serving()._validate_request(request) is None
    assert prompt.read < 100, f"the checks read {prompt.read} of {n} prompt tokens"


def test_the_audit_still_checks_every_prompt_token():
    serving = _serving()
    assert serving._validate_request(_audited(list(range(1, 1000)))) is None
    for bad in (True, 1.5, "7"):
        ids = list(range(1, 1000))
        ids[-1] = bad
        error = serving._validate_request(_audited(ids))
        assert error is not None and "strict_replay_deadline_audit" in error


def test_an_empty_prompt_is_still_refused():
    request = CompletionRequest(model="m", prompt=[1], max_tokens=8)
    for empty in ([], [0, 0], ""):
        request.prompt = empty
        assert _serving()._validate_request(request) == "Prompt cannot be empty"
