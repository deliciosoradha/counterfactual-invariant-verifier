"""Offline unit and property tests for counterfactual-invariant-verifier."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from counterfactual_verifier import (
    CriterionThresholds,
    FalsificationClaim,
    FalsificationDisposition,
    InjectionConfig,
    InvariantThresholds,
    admit_best_candidate,
    build_launch_params,
    certificate_hash,
    evaluate_reasoning_trace,
    mask_to_boundary_tensors,
    max_divergence,
    resolve_counterfactual_claim,
    resolve_falsification,
    save_injection_bundle,
    synthesize_candidates,
    synthetic_ring_mask,
    taylor_green,
    verify_rollout,
)


def test_taylor_green_identity_rollout_passes_and_is_deterministic() -> None:
    u0, v0 = taylor_green(64)
    dx = 2.0 * np.pi / 64.0
    assert max_divergence(u0, v0, dx, dx) < 1e-13

    params = {"domain": "taylor-green", "n": 64, "dt": 0.001, "dx": dx}
    r1 = verify_rollout("solver-v1", params, u0, v0, u0.copy(), v0.copy(), 0.001, dx)
    r2 = verify_rollout("solver-v1", params, u0, v0, u0.copy(), v0.copy(), 0.001, dx)

    assert r1["status"] == "PASS"
    assert all(r1["checks"].values())
    assert r1["invariants"]["energy_residual"] == 0.0
    assert r1["invariants"]["cfl"] <= 1.0
    assert r1["verification_certificate"] == r2["verification_certificate"]
    assert len(r1["verification_certificate"]) == 64


def test_rollout_fails_on_divergence_energy_or_cfl_violation() -> None:
    u0, v0 = taylor_green(32)
    dx = 2.0 * np.pi / 32.0

    # Divergent field u1 = u0 + 0.1 * sin(x)
    x = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    xx, _ = np.meshgrid(x, x)
    u_div = u0 + 0.1 * np.sin(xx)
    res_div = verify_rollout("solver-v1", {"case": "div"}, u0, v0, u_div, v0, 0.001, dx)
    assert res_div["status"] == "FAIL"
    assert not res_div["checks"]["divergence_free"]

    # Energy-violating scaled divergence-free field
    res_energy = verify_rollout(
        "solver-v1", {"case": "energy"}, u0, v0, u0 * 1.01, v0 * 1.01, 0.001, dx
    )
    assert res_energy["status"] == "FAIL"
    assert res_energy["checks"]["divergence_free"]
    assert not res_energy["checks"]["energy_conserved"]

    # CFL-violating huge timestep
    res_cfl = verify_rollout(
        "solver-v1", {"case": "cfl"}, u0, v0, u0.copy(), v0.copy(), 1.0, dx
    )
    assert res_cfl["status"] == "FAIL"
    assert not res_cfl["checks"]["cfl_stable"]


def test_certificate_hash_changes_on_any_mutation() -> None:
    c1 = certificate_hash("m1", {"n": 64}, {"cfl": 0.1})
    c2 = certificate_hash("m1", {"n": 64}, {"cfl": 0.2})
    c3 = certificate_hash("m2", {"n": 64}, {"cfl": 0.1})
    assert len({c1, c2, c3}) == 3


def test_counterfactual_synthesis_and_admission_determinism() -> None:
    q = "Is the 2D periodic Taylor-Green vortex stable under explicit advection?"
    cands_a = synthesize_candidates(q, n=4)
    cands_b = synthesize_candidates(q, n=4)
    assert cands_a == cands_b
    assert len(cands_a) == 4

    res_a = admit_best_candidate(q, n=4)
    res_b = admit_best_candidate(q, n=4)
    assert res_a == res_b
    assert res_a["status"] == "ADMITTED"
    assert res_a["admitted"] is not None
    assert res_a["admitted"]["verdict"] == "pass"
    # Odd candidates are ungrounded and must be vetoed
    verdicts = [s["verdict"] for s in res_a["scored"]]
    assert verdicts == ["pass", "veto", "pass", "veto"]

    # Impossible threshold vetoes all candidates
    strict = CriterionThresholds(mean_min=1.01)
    veto_all = admit_best_candidate(q, n=4, thresholds=strict)
    assert veto_all["status"] == "VETO_ALL"
    assert veto_all["admitted"] is None
    assert veto_all["manifest_certificate"] is None


def test_resolve_counterfactual_claim_paths() -> None:
    vetoed = resolve_counterfactual_claim(
        {"id": "c-veto", "out_of_scope": True, "speculative": "out-of-bounds action"}
    )
    assert vetoed["status"] == "VETO"
    assert vetoed["admitted_method"] is None

    partial = resolve_counterfactual_claim(
        {
            "id": "c-partial",
            "question": "Check periodic divergence",
            "method": "Check periodic divergence via central difference; limit: finite grid",
            "measurable": "max_div <= 1e-6",
            "speculative": "unverified global claim",
        }
    )
    assert partial["status"] == "RESOLVED_PARTIAL"
    assert partial["pruned_speculative"] == "unverified global claim"
    assert len(partial["certificate"]) == 64

    clean = resolve_counterfactual_claim(
        {
            "id": "c-clean",
            "question": "Check CFL stability",
            "method": "Compute explicit CFL stability bound; limit: uniform spacing",
            "measurable": "cfl <= 1.0",
        }
    )
    assert clean["status"] == "RESOLVED"

    reform = resolve_counterfactual_claim(
        {
            "id": "c-reform",
            "question": "Check stability",
            "method": "unsupported claim",
            "claims": [{"text": "no evidence", "evidence": ""}],
            "falsifiable_by": "",
        }
    )
    assert reform["status"] == "REFORMULATED"


def test_boundary_injector_tensors_and_bundle_persistence(tmp_path: Path) -> None:
    soft = synthetic_ring_mask(64, 64)
    cfg = InjectionConfig(
        grid_h=128,
        grid_w=128,
        dirichlet_value=2.5,
        neumann_value=-1.0,
        mask_threshold=0.5,
    )
    tensors = mask_to_boundary_tensors(soft[None, :, :], cfg)
    omega = tensors["omega_mask"]
    assert omega.shape == (128, 128)
    assert set(np.unique(omega)).issubset({0, 1})
    assert np.allclose(tensors["dirichlet"][omega == 1], 2.5)
    assert np.allclose(tensors["dirichlet"][omega == 0], 0.0)
    assert np.allclose(tensors["neumann"][omega == 0], -1.0)
    assert np.allclose(tensors["neumann"][omega == 1], 0.0)
    assert set(np.unique(tensors["signed_distance_sign"])) == {-1.0, 1.0}

    launch = build_launch_params(tensors, block=16)
    assert launch["tile_grid"] == (8, 8)
    assert 0.0 < launch["mask_coverage"] < 1.0

    npz_path = save_injection_bundle(tensors, launch, out_dir=str(tmp_path), tag="vortex")
    assert Path(npz_path).is_file()
    meta = json.loads((tmp_path / "vortex.json").read_text(encoding="utf-8"))
    assert meta["num_masked_cells"] == int(omega.sum())


def test_falsification_state_machine_zero_llm_unless_ambiguous() -> None:
    ok = resolve_falsification(FalsificationClaim())
    assert ok.disposition is FalsificationDisposition.FAST_PASS
    assert not ok.llm_escalation_required
    assert len(ok.manifest_hash) == 64

    # Identical input produces identical commitment hash
    assert resolve_falsification(FalsificationClaim()).manifest_hash == ok.manifest_hash

    denied_check = resolve_falsification(
        FalsificationClaim(deterministic_checks_passed=False, ambiguous=True)
    )
    assert denied_check.disposition is FalsificationDisposition.FAST_BRAKE_DENY
    assert not denied_check.llm_escalation_required

    denied_empty = resolve_falsification(FalsificationClaim(falsification_condition="   "))
    assert denied_empty.disposition is FalsificationDisposition.FAST_BRAKE_DENY
    assert not denied_empty.llm_escalation_required

    escalated = resolve_falsification(FalsificationClaim(ambiguous=True))
    assert escalated.disposition is FalsificationDisposition.ESCALATE_TO_LLM_AMBIGUOUS
    assert escalated.llm_escalation_required


def test_reasoning_gate_vetoes_missing_hard_criteria() -> None:
    bad_trace = {
        "question": "Check energy residual",
        "answer": "Check energy residual",
        "claims": [{"text": "claim without evidence", "evidence": ""}],
        "falsifiable_by": "",
    }
    res = evaluate_reasoning_trace(bad_trace)
    assert res["verdict"] == "veto"
    assert any("evidence_grounding=0" in r for r in res["reasons"])
    assert any("falsifiability=0" in r for r in res["reasons"])


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        synthesize_candidates("q", n=-1)
    with pytest.raises(ValueError):
        build_launch_params({"omega_mask": np.zeros((8, 8), dtype=np.uint8)}, block=0)
