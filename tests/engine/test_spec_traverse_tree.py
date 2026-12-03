# SPDX-FileCopyrightText: Copyright (c) 2026 The evolving-infra Authors
# SPDX-License-Identifier: MIT
"""Speculative grammar verify: a draft token the matcher rejects prunes its branch.

Backport of sgl-project/sglang#48117. Needs the engine (``decoupled-engine``).
"""
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch", reason="needs the engine (decoupled-engine)")
pytest.importorskip("decoupled_engine", reason="needs the engine (decoupled-engine)")

from decoupled_engine.srt.speculative.spec_utils import traverse_tree  # noqa: E402


def test_grammar_reject_prunes_branch_without_raising():
    # Tree: root 0 with children 1 and 2 (siblings). The matcher rejects token 11
    # although the root's mask row allowed it.
    retrieve_next_token = torch.tensor([1, -1, -1], dtype=torch.int32)
    retrieve_next_sibling = torch.tensor([-1, 2, -1], dtype=torch.int32)
    draft_tokens = torch.tensor([100, 11, 22], dtype=torch.int64)
    bitmask = torch.full((3, 4), -1, dtype=torch.int32)

    accepted, filled = [], []

    def accept(token):
        accepted.append(token)
        if token == 11:
            raise ValueError(f"Tokens not accepted: {token}")

    grammar = MagicMock()
    grammar.is_terminated.return_value = False
    grammar.accept_token.side_effect = accept
    grammar.fill_vocab_mask.side_effect = lambda _mask, idx: filled.append(idx)

    traverse_tree(retrieve_next_token, retrieve_next_sibling, draft_tokens, grammar, bitmask)

    assert accepted == [11, 22]
    assert filled == [0, 2]
    # The rejected token is cleared in its parent's row, so verify cannot accept it.
    assert int(bitmask[0, 11 // 32] & (1 << (11 % 32))) == 0
    # Only the accepted sibling is rolled back.
    assert grammar.rollback.call_count == 1
