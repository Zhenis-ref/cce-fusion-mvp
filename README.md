
```markdown
# CCE-Fusion-MVP: Stabilization of a Plasma-Like System Based on the ΔN–ΔD Model

**CCE-Fusion-MVP** is an MVP simulation of the **Combinatorial Compression Engine (CCE)** architecture for plasma-like control tasks based on the **ΔN–ΔD model**.

The project studies a practical question: can a bounded-budget action-selection architecture reduce the combinatorial cost of control **without losing stabilization quality**, while remaining effective in a nonlinear regime with delayed control and dangerous-mode growth.

## Core idea

In the current prototype, plasma-like dynamics are represented through a reduced-order state with variables:

- `E` — resource / available control capacity
- `a` — dangerous mode amplitude
- `D` — internal connectivity / stabilizing structure
- `N` — external pressure / nonequilibrium load
- `t` — time step

The model dynamics include:

- nonlinear structural response `alpha(N, D_eff)`
- imbalance-driven mode growth
- effective connectivity
- control lag

Instead of performing full search at every step, CCE acts as an architectural action-selection and compression layer:
it prioritizes candidate actions, keeps strategically important rescue scenarios visible, and deeply evaluates only a structured subset of the action space.

## What is implemented in the current MVP

### 1. Plasma-like dynamics based on the ΔN–ΔD model

The environment includes nonlinear dynamics in which dangerous-mode growth depends on imbalance and effective connectivity. This makes stabilization sensitive to the quality of action selection.

### 2. Anchor-aware action prioritization

CCE always evaluates structurally important actions first — minimum action, near-zero action, and maximum action. This prevents the controller from missing rescue actions under a limited evaluation budget.

### 3. Threat-aware branching lookahead

CCE performs short-horizon branching rollout and preserves rescue branches in dangerous states, instead of blindly scanning the first values in the action grid.

## Benchmark summary

Two controllers are compared:

- **Brute-force baseline** — evaluates the full action grid within its budget
- **CCE** — evaluates a compressed subset of candidates using structured prioritization and lookahead

## Demo result

In the current demo run:

- **Brute-force**: stabilized, no meltdown, 8 steps, 808 evaluated nodes
- **CCE**: stabilized, no meltdown, 8 steps, 200 evaluated nodes
- **Compression ratio**: **4.04x**

At the same time, CCE remains close to brute-force in risk and stability-margin metrics, while using a slightly lower control cost.

## Stress-test results

In the current stress test over action grids `{21, 41, 61, 81, 101}`:

- `cce_melt = 0` for all tested grid sizes
- `bf_melt = 0` for all tested grid sizes
- `Q_steps = 1.000` across all tested cases
- `Q_risk ≈ 1.03–1.06`
- `Q_margin ≈ 0.993–0.997`
- `Q_cost ≈ 0.87–0.94`
- the compression ratio grows with action-space size and reaches **4.04x** at 101 actions

## Interpretation

These results suggest that CCE can maintain near-parity stabilization quality relative to brute-force while using substantially fewer action evaluations.

The main MVP claim is:

> In a plasma-like model with nonlinear dynamics and a bounded evaluation budget, structured candidate compression can preserve stabilization quality while significantly reducing combinatorial evaluation cost.

## Why this matters

In wider action spaces, brute-force remains expensive because it scales with the number of available options.

CCE becomes especially useful where the controller must remain selective, yet cannot afford to miss strategically important rescue actions under a limited evaluation budget.

This prototype therefore serves as a proof-of-concept for the idea that control quality depends not only on compute volume, but also on how the action space is structured before search begins.

## Repository structure

```text
config/
cce/
plasma/
experiments/
run_demo.py
run_stress_test.py

## License

This repository is source-available for research, educational, and non-commercial use only.
Commercial use requires a separate written agreement with the author.
See `LICENSE` and `PATENT_NOTICE.md` for details.

## Citation and archive

Zenodo DOI for this release:

[https://doi.org/10.5281/zenodo.19202117](https://doi.org/10.5281/zenodo.19202117)
