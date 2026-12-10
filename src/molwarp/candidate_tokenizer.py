"""Track A autoresearch candidate tokenizer.

The Stage 4 Wave 2 verified winner has been promoted to
:class:`molwarp.tokenizer.MolWarpTokenizer`.  ``CandidateTokenizer`` is kept as
a thin, behaviour-identical subclass so the frozen Track A evaluator
(``autoresearch/eval_track_a.py``) and downstream tooling keep importing the
same name.
"""

from __future__ import annotations

from .tokenizer import MOLWARP_STATIC_VOCAB, STATIC_VOCAB, MolWarpTokenizer

__all__ = [
    "CandidateTokenizer",
    "MolWarpTokenizer",
    "MOLWARP_STATIC_VOCAB",
    "STATIC_VOCAB",
]


class CandidateTokenizer(MolWarpTokenizer):
    """Backwards-compatible alias of the promoted :class:`MolWarpTokenizer`."""
