from typing import List, Sequence, Tuple


class AnswerFrame:
    """Native message framing a reasoning format wraps around constrained output.

    A frame owns the whole turn: an optional thinking message, then the answer
    message holding the constrained content.
    """

    framed_key_types: Tuple[str, ...] = ()

    def framing_token_ids(self) -> List[int]:
        """Token IDs that may only match as frame tokens, never as content text."""
        raise NotImplementedError()

    def ends_in_open_answer_block(self, input_ids: Sequence[int]) -> bool:
        """Whether the prompt already opened the answer block (continuation)."""
        raise NotImplementedError()

    def structural_tag(
        self, content: dict, *, in_answer_block: bool, max_think_tokens: int
    ) -> dict:
        """XGrammar structural tag framing ``content``; ``max_think_tokens < 0``
        leaves thinking unbounded."""
        raise NotImplementedError()

    def owns_turn(self, structural_tag: str) -> bool:
        """Whether this structural tag already frames the whole turn itself."""
        raise NotImplementedError()
