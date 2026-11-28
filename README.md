# Counterfactual Invariant Verifier

Deterministic counterfactual candidate synthesis, eight-criterion structural verification, 2D physical PDE invariant checking, segmentation-mask boundary tensor projection, and fail-closed zero-LLM falsification gating.

## Architecture

This standalone reproducibility package decouples stochastic or heuristic hypothesis generation from deterministic physical and structural admission:

1. **Counterfactual Candidate Synthesis (`counterfactual_verifier.candidates`)**
   - Deterministically synthesizes candidate hypotheses seeded by `SHA-256(question | candidate_idx)`.
   - Evaluates each candidate through an eight-criterion weighted gate before admission; emits either the highest-scoring admissible candidate (`ADMITTED`) with a SHA-256 manifest digest or `VETO_ALL`.
   - Implements claim resolution (`resolve_counterfactual_claim`) that vetoes out-of-scope policy violations (`VETO`), prunes unmeasurable speculative fragments while preserving verifiable methods (`RESOLVED_PARTIAL` / `RESOLVED`), or flags non-passing claims for reformulation (`REFORMULATED`).

2. **Physical PDE Invariant Verifier (`counterfactual_verifier.invariants`)**
   - Checks 2D periodic velocity fields $\mathbf{u} = (u, v)$ against hard numerical conservation and stability bounds before solver dispatch:
     - Discrete incompressibility: $\max |\nabla \cdot \mathbf{u}| \le 10^{-6}$ (second-order central finite differences; analytic 2D Taylor-Green vortex satisfies $|\nabla \cdot \mathbf{u}|_{\max} \approx 10^{-15}$).
     - Relative kinetic energy residual: $|E_1 - E_0| / |E_0| < 10^{-8}$.
     - Explicit Courant-Friedrichs-Lewy bound: $\text{CFL} = (\|u\|_\infty + \|v\|_\infty)\,\Delta t / \Delta x \le 1.0$.
   - Binds model identifier, rollout parameters, and computed invariant vector into a canonical SHA-256 verification certificate.

3. **Boundary Tensor Injector (`counterfactual_verifier.boundary_injector`)**
   - Projects 2D soft segmentation masks onto target finite-difference / GPU stencil grids using pure NumPy nearest-neighbor resampling.
   - Generates binary domain mask $\Omega \in \{0,1\}^{H \times W}$, Dirichlet boundary tensor, Neumann complement tensor, signed indicator field $\{-1, +1\}^{H \times W}$, and 2D tile-launch geometry metadata.

4. **Zero-LLM Falsification State Machine (`counterfactual_verifier.falsification`)**
   - Deterministic pre-escalation brake requiring non-empty hypothesis and refutation predicate (`falsification_condition`).
   - Emits `FAST_PASS` when deterministic checks succeed without ambiguity, `FAST_BRAKE_DENY` when checks fail or predicates are missing, and `ESCALATE_TO_LLM_AMBIGUOUS` strictly when explicit ambiguity is flagged, bound to a SHA-256 commitment digest.

## Scope & Scientific Honesty

- All checks are deterministic and run fully offline using Python + NumPy with zero network calls or external API keys.
- Trivial synthetic state-counting placeholders are intentionally excluded; only executable physical invariant checks, boundary tensor projections, structural verification gates, and falsification state transitions are included.

## Quickstart & Verification

```bash
pytest -v
```

```python
from counterfactual_verifier import (
    admit_best_candidate,
    taylor_green,
    verify_rollout,
    mask_to_boundary_tensors,
    synthetic_ring_mask,
    FalsificationClaim,
    resolve_falsification,
)

u0, v0 = taylor_green(64)
cert = verify_rollout(
    model_id="reference-pde-solver",
    params={"domain": "taylor-green", "n": 64, "dt": 0.001, "dx": 0.098},
    u0=u0, v0=v0, u1=u0.copy(), v1=v0.copy(),
    dt=0.001, dx=0.098,
)
assert cert["status"] == "PASS"
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).
