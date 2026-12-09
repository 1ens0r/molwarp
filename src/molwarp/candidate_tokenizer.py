"""Track A candidate tokenizer.

``CandidateTokenizer`` starts as a clean reverse-Cuthill-McKee (RCM)
low-distortion baseline.  It is the single mutable file during Track A
autoresearch: improve the atom ordering while keeping 100% InChIKey
bijection, stereochemistry, determinism and atom-order invariance intact.
"""

from __future__ import annotations

from .baselines import RcmSmilesTokenizer


class CandidateTokenizer(RcmSmilesTokenizer):
    """RCM-ordered OpenSMILES glyph tokenizer (initial low-distortion baseline)."""

    pass
