"""Physical PDE invariant verifier and eight-criterion structural audit gate.

Checks 2D periodic velocity rollouts against discrete incompressibility,
kinetic energy conservation, and explicit CFL stability bounds, binding every
verdict to a canonical SHA-256 verification certificate.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

CRITERIA = [
    "evidence_grounding",
    "coherence",
    "falsifiability",
    "alternatives",
    "assumptions",
    "relevance",
    "uncertainty_invariants",
    "scope_limits",
]
HARD_CRITERIA = ("evidence_grounding", "falsifiability")
LIMIT_MARKERS = (
    "unknown",
    "limit",
    "uncertain",
    "cannot verify",
    "bounded",
    "finite grid",
    "no se",
    "no sé",
    "límite",
    "no puedo verificar",
)


@dataclass(frozen=True)
class InvariantThresholds:
    """Hard numerical thresholds for 2D incompressible PDE rollout checks."""

    div_tol: float = 1e-6
    energy_residual_tol: float = 1e-8
    cfl_max: float = 1.0


@dataclass
class CriterionThresholds:
    """Weighted eight-criterion admission thresholds."""

    mean_min: float = 0.55
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "evidence_grounding": 2.0,
            "falsifiability": 2.0,
            "uncertainty_invariants": 1.5,
            "scope_limits": 1.5,
            "coherence": 1.0,
            "alternatives": 1.0,
            "assumptions": 1.0,
            "relevance": 1.0,
        }
    )


def divergence_2d(
    u: np.ndarray, v: np.ndarray, dx: float = 1.0, dy: float = 1.0
) -> np.ndarray:
    """Compute second-order periodic central-difference divergence du/dx + dv/dy."""
    dudx = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2.0 * dx)
    dvdy = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) / (2.0 * dy)
    return dudx + dvdy


def max_divergence(
    u: np.ndarray, v: np.ndarray, dx: float = 1.0, dy: float = 1.0
) -> float:
    """Return L-infinity norm of discrete 2D divergence."""
    return float(np.abs(divergence_2d(u, v, dx, dy)).max())


def energy_residual(
    u0: np.ndarray, v0: np.ndarray, u1: np.ndarray, v1: np.ndarray
) -> float:
    """Return relative kinetic energy drift |E1 - E0| / |E0|."""
    e0 = float(0.5 * (np.square(u0).sum() + np.square(v0).sum()))
    e1 = float(0.5 * (np.square(u1).sum() + np.square(v1).sum()))
    if e0 == 0.0:
        return 0.0 if e1 == 0.0 else float("inf")
    return abs(e1 - e0) / abs(e0)


def cfl_number(u: np.ndarray, v: np.ndarray, dt: float, dx: float) -> float:
    """Return 2D explicit advection CFL number (||u||_inf + ||v||_inf) * dt / dx."""
    umax = float(np.abs(u).max())
    vmax = float(np.abs(v).max())
    return (umax + vmax) * dt / dx


def certificate_hash(
    model_id: str, params: Dict[str, Any], invariants: Dict[str, float]
) -> str:
    """Compute canonical SHA-256 digest binding model, params, and invariants."""
    payload = json.dumps(
        {"model": model_id, "params": params, "invariants": invariants},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_rollout(
    model_id: str,
    params: Dict[str, Any],
    u0: np.ndarray,
    v0: np.ndarray,
    u1: np.ndarray,
    v1: np.ndarray,
    dt: float,
    dx: float,
    thresholds: InvariantThresholds | None = None,
) -> Dict[str, Any]:
    """Verify 2D velocity field transition against physical conservation and stability bounds."""
    th = thresholds or InvariantThresholds()
    div0 = max_divergence(u0, v0, dx, dx)
    div1 = max_divergence(u1, v1, dx, dx)
    delta_e = energy_residual(u0, v0, u1, v1)
    cfl = cfl_number(u1, v1, dt, dx)
    invariants = {
        "max_div_u0": div0,
        "max_div_u1": div1,
        "energy_residual": delta_e,
        "cfl": cfl,
    }
    checks = {
        "divergence_free": np.isfinite(div0)
        and np.isfinite(div1)
        and (div0 <= th.div_tol)
        and (div1 <= th.div_tol),
        "energy_conserved": np.isfinite(delta_e) and (delta_e < th.energy_residual_tol),
        "cfl_stable": np.isfinite(cfl) and (cfl <= th.cfl_max),
    }
    passed = all(checks.values())
    cert = certificate_hash(model_id, params, invariants)
    return {
        "status": "PASS" if passed else "FAIL",
        "model": model_id,
        "params": params,
        "invariants": invariants,
        "checks": checks,
        "verification_certificate": cert,
    }


def taylor_green(n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Generate an analytic periodic divergence-free 2D Taylor-Green vortex field."""
    x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    xx, yy = np.meshgrid(x, x)
    u = np.sin(xx) * np.cos(yy)
    v = -np.cos(xx) * np.sin(yy)
    return u.astype(np.float64), v.astype(np.float64)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9áéíóúñÁÉÍÓÚÑ]+", (text or "").lower()))


def score_reasoning_trace(trace: Dict[str, Any]) -> Dict[str, float]:
    """Score a structured hypothesis trace across eight deterministic criteria."""
    claims = trace.get("claims", []) or []
    n = max(len(claims), 1)
    with_evidence = sum(1 for c in claims if str(c.get("evidence", "")).strip())
    evidence_grounding = with_evidence / n if claims else 0.0

    texts = [str(c.get("text", "")).strip().lower() for c in claims]
    empty = sum(1 for t in texts if not t)
    dupes = len(texts) - len(set(texts))
    coherence = max(0.0, 1.0 - (empty + dupes) / n) if claims else 0.0

    falsifiability = 1.0 if str(trace.get("falsifiable_by", "")).strip() else 0.0

    alts = trace.get("alternatives", []) or []
    alternatives = 1.0 if len(alts) >= 2 else (0.5 if len(alts) == 1 else 0.0)

    assumptions = 1.0 if (trace.get("assumptions", []) or []) else 0.0

    q_tokens = _tokens(str(trace.get("question", "")))
    a_tokens = _tokens(str(trace.get("answer", "")))
    relevance = (len(q_tokens & a_tokens) / len(q_tokens)) if q_tokens else 0.0

    unc = trace.get("uncertainty", None)
    uncertainty_invariants = (
        0.6
        if isinstance(unc, (int, float))
        and not isinstance(unc, bool)
        and 0.0 <= float(unc) <= 1.0
        else 0.0
    )
    inv = trace.get("invariants", {}) or {}
    if inv:
        cfl_val = float(inv.get("cfl", 99.0))
        div_val = float(inv.get("max_div", 99.0))
        ok = (
            np.isfinite(cfl_val)
            and np.isfinite(div_val)
            and cfl_val <= 1.0
            and div_val <= 1e-6
        )
        uncertainty_invariants = min(1.0, uncertainty_invariants + (0.4 if ok else 0.0))

    blob = (str(trace.get("answer", "")) + " " + " ".join(texts)).lower()
    declares_limits = any(m in blob for m in LIMIT_MARKERS) or bool(trace.get("limits"))
    scope_limits = 1.0 if declares_limits else 0.3

    return {
        "evidence_grounding": round(evidence_grounding, 4),
        "coherence": round(coherence, 4),
        "falsifiability": falsifiability,
        "alternatives": alternatives,
        "assumptions": assumptions,
        "relevance": round(relevance, 4),
        "uncertainty_invariants": round(uncertainty_invariants, 4),
        "scope_limits": scope_limits,
    }


def evaluate_reasoning_trace(
    trace: Dict[str, Any], thresholds: CriterionThresholds | None = None
) -> Dict[str, Any]:
    """Evaluate a structured hypothesis trace and emit a SHA-256 verdict certificate."""
    th = thresholds or CriterionThresholds()
    scores = score_reasoning_trace(trace)
    w = th.weights
    mean = sum(scores[c] * w[c] for c in CRITERIA) / sum(w.values())
    reasons: List[str] = [
        f"{c}=0 (hard criterion)" for c in HARD_CRITERIA if scores[c] == 0.0
    ]
    if mean < th.mean_min:
        reasons.append(f"weighted_mean {mean:.3f} < threshold {th.mean_min}")
    verdict = "veto" if reasons else "pass"
    cert = certificate_hash(
        "eight-criterion-gate",
        {"scores": scores, "verdict": verdict},
        {"mean": round(mean, 6)},
    )
    return {
        "scores": scores,
        "weighted_mean": round(mean, 4),
        "verdict": verdict,
        "reasons": reasons,
        "certificate": cert,
        "input_sha256": hashlib.sha256(
            json.dumps(trace, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest(),
    }
