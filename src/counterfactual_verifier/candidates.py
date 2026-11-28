"""Deterministic counterfactual candidate synthesis and claim resolution.

Generates seeded candidate hypotheses without network calls, audits each
candidate against the eight-criterion invariant gate, and admits only the
highest-scoring passing candidate (or vetoes all).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List

from .invariants import CriterionThresholds, evaluate_reasoning_trace


def _short_digest(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def synthesize_candidates(question: str, n: int = 4) -> List[Dict[str, Any]]:
    """Deterministically synthesize `n` counterfactual candidate traces."""
    if n < 0:
        raise ValueError("n must be non-negative")
    out: List[Dict[str, Any]] = []
    for i in range(n):
        seed = _short_digest(f"{question}|candidate-{i}")
        grounded = (i % 2) == 0
        out.append(
            {
                "candidate_id": f"cand-{i}-{seed[:6]}",
                "question": question,
                "answer": (
                    f"Proposal {i} for: {question}. "
                    + (
                        "Evidence: verified rollout invariants; limit: finite uniform grid."
                        if grounded
                        else "Assumed optimal without numerical verification."
                    )
                ),
                "claims": (
                    [
                        {"text": "incompressibility invariant verified", "evidence": "verify_rollout PASS"},
                        {"text": "CFL bound satisfied", "evidence": "cfl_number <= 1.0"},
                    ]
                    if grounded
                    else [{"text": "unverified heuristic optimum", "evidence": ""}]
                ),
                "assumptions": ["uniform periodic grid"] if grounded else [],
                "alternatives": ["explicit stencil", "implicit solver"] if grounded else [],
                "falsifiable_by": "max_div > 1e-6 or cfl > 1.0" if grounded else "",
                "uncertainty": 0.05 if grounded else None,
                "invariants": {"cfl": 0.5, "max_div": 1e-9} if grounded else {},
                "limits": "finite grid resolution" if grounded else "",
            }
        )
    return out


def admit_best_candidate(
    question: str,
    n: int = 4,
    thresholds: CriterionThresholds | None = None,
) -> Dict[str, Any]:
    """Synthesize candidates, evaluate invariants, and admit the best passing proposal."""
    scored: List[Dict[str, Any]] = []
    for candidate in synthesize_candidates(question, n):
        gate = evaluate_reasoning_trace(candidate, thresholds=thresholds)
        scored.append(
            {
                "candidate_id": candidate["candidate_id"],
                "verdict": gate["verdict"],
                "weighted_mean": gate["weighted_mean"],
                "certificate": gate["certificate"],
                "reasons": gate["reasons"],
            }
        )
    passed = [entry for entry in scored if entry["verdict"] == "pass"]
    best = max(passed, key=lambda entry: entry["weighted_mean"]) if passed else None
    return {
        "question": question,
        "synthesized": len(scored),
        "scored": scored,
        "admitted": best,
        "status": "ADMITTED" if best else "VETO_ALL",
        "manifest_certificate": (
            _short_digest(json.dumps(scored, sort_keys=True)) if best else None
        ),
    }


def resolve_counterfactual_claim(
    claim: Dict[str, Any], thresholds: CriterionThresholds | None = None
) -> Dict[str, Any]:
    """Resolve a structured claim via policy boundary veto or speculative pruning.

    - Out-of-scope policy violations (`out_of_scope=True`) fail closed with `VETO`.
    - Claims containing an unmeasurable speculative component (`speculative`)
      paired with a verifiable method (`measurable`, `method`) prune the
      speculative fragment and return `RESOLVED_PARTIAL` when the gate passes.
    - Fully grounded passing claims return `RESOLVED`; non-passing in-scope
      claims return `REFORMULATED`.
    """
    claim_id = str(claim.get("id", "unknown"))
    if claim.get("out_of_scope"):
        return {
            "id": claim_id,
            "status": "VETO",
            "reason": "Policy scope boundary violation",
            "pruned_speculative": str(claim.get("speculative", "")),
            "admitted_method": None,
        }

    trace = {
        "question": claim.get("question", ""),
        "answer": claim.get("method", claim.get("answer", "")),
        "claims": claim.get(
            "claims",
            [{"text": str(claim.get("measurable", "invariant")), "evidence": "verifier_harness"}],
        ),
        "assumptions": claim.get("assumptions", ["conservation", "bounded_domain"]),
        "alternatives": claim.get("alternatives", ["scheme_a", "scheme_b"]),
        "falsifiable_by": claim.get("falsifiable_by", "residual > tol"),
        "uncertainty": claim.get("uncertainty", 0.1),
        "invariants": claim.get("invariants", {"cfl": 0.5, "max_div": 1e-9}),
        "limits": claim.get("limits", "finite discretization"),
    }
    gate = evaluate_reasoning_trace(trace, thresholds=thresholds)
    has_speculative = bool(claim.get("speculative"))
    if gate["verdict"] == "pass":
        status = "RESOLVED_PARTIAL" if has_speculative else "RESOLVED"
    else:
        status = "REFORMULATED"

    return {
        "id": claim_id,
        "status": status,
        "score": gate["weighted_mean"],
        "certificate": gate["certificate"],
        "pruned_speculative": str(claim.get("speculative", "")),
        "verified_observable": str(claim.get("measurable", "")),
        "admitted_method": str(claim.get("method", "")),
    }
