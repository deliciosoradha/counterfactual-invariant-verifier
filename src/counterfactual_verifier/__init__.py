"""Counterfactual candidate synthesis and physical invariant verification."""

from .boundary_injector import (
    InjectionConfig,
    binarize_mask,
    build_launch_params,
    mask_to_boundary_tensors,
    resize_nearest,
    save_injection_bundle,
    synthetic_ring_mask,
)
from .candidates import (
    admit_best_candidate,
    resolve_counterfactual_claim,
    synthesize_candidates,
)
from .falsification import (
    FalsificationClaim,
    FalsificationDecision,
    FalsificationDisposition,
    resolve_falsification,
)
from .invariants import (
    CriterionThresholds,
    InvariantThresholds,
    certificate_hash,
    cfl_number,
    divergence_2d,
    energy_residual,
    evaluate_reasoning_trace,
    max_divergence,
    score_reasoning_trace,
    taylor_green,
    verify_rollout,
)

__all__ = [
    "CriterionThresholds",
    "FalsificationClaim",
    "FalsificationDecision",
    "FalsificationDisposition",
    "InjectionConfig",
    "InvariantThresholds",
    "admit_best_candidate",
    "binarize_mask",
    "build_launch_params",
    "certificate_hash",
    "cfl_number",
    "divergence_2d",
    "energy_residual",
    "evaluate_reasoning_trace",
    "mask_to_boundary_tensors",
    "max_divergence",
    "resize_nearest",
    "resolve_counterfactual_claim",
    "resolve_falsification",
    "save_injection_bundle",
    "score_reasoning_trace",
    "synthesize_candidates",
    "synthetic_ring_mask",
    "taylor_green",
    "verify_rollout",
]
