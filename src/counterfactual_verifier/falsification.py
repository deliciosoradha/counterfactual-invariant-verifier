"""Deterministic zero-LLM falsification commitment state machine.

Enforces that hypotheses are resolved strictly via deterministic checks with
zero LLM escalation unless explicit ambiguity is declared, binding every
decision to a SHA-256 manifest commitment hash.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum


class FalsificationDisposition(str, Enum):
    """Deterministic pre-escalation state machine outcomes."""

    FAST_PASS = "FAST_PASS"
    FAST_BRAKE_DENY = "FAST_BRAKE_DENY"
    ESCALATE_TO_LLM_AMBIGUOUS = "ESCALATE_TO_LLM_AMBIGUOUS"


@dataclass(frozen=True)
class FalsificationClaim:
    """Hypothesis claim checked before any stochastic model escalation."""

    hypothesis: str = (
        "Candidate transition complies with conservation, stability, and budget bounds"
    )
    falsification_condition: str = (
        "Reject if hard criterion < 0.50, weighted mean < 0.55, or budget > 1.0 unit"
    )
    deterministic_checks_passed: bool = True
    ambiguous: bool = False


@dataclass(frozen=True)
class FalsificationDecision:
    """Verifiable SHA-256 commitment and deterministic disposition."""

    manifest_hash: str
    disposition: FalsificationDisposition
    llm_escalation_required: bool
    reason: str


def resolve_falsification(claim: FalsificationClaim) -> FalsificationDecision:
    """Resolve `claim` deterministically with zero LLM escalation unless `ambiguous`."""
    hyp = claim.hypothesis.strip()
    fals = claim.falsification_condition.strip()
    manifest_input = f"hypothesis={hyp}\nfalsification={fals}"
    manifest_hash = hashlib.sha256(manifest_input.encode("utf-8")).hexdigest()

    if not hyp or not fals:
        return FalsificationDecision(
            manifest_hash=manifest_hash,
            disposition=FalsificationDisposition.FAST_BRAKE_DENY,
            llm_escalation_required=False,
            reason="Missing hypothesis or falsification condition",
        )

    if not claim.deterministic_checks_passed:
        return FalsificationDecision(
            manifest_hash=manifest_hash,
            disposition=FalsificationDisposition.FAST_BRAKE_DENY,
            llm_escalation_required=False,
            reason="Deterministic falsification check failed",
        )

    if claim.ambiguous:
        return FalsificationDecision(
            manifest_hash=manifest_hash,
            disposition=FalsificationDisposition.ESCALATE_TO_LLM_AMBIGUOUS,
            llm_escalation_required=True,
            reason="Explicit ambiguity flagged; escalating off fast lane",
        )

    return FalsificationDecision(
        manifest_hash=manifest_hash,
        disposition=FalsificationDisposition.FAST_PASS,
        llm_escalation_required=False,
        reason="Deterministic falsification check verified with zero LLM calls",
    )
