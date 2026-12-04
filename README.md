# Build Now or Wait? Timing Electric Grid Upgrades Under Speculative Data Center Load

AA228/CS238 Decision Making Under Uncertainty final project, Stanford University, Fall 2026

## Overview

When should a planner approve a long-lead transmission upgrade if much of the data center load in the interconnection queue may never materialize? This project models that decision for a stylized South Bay (San José) zone:

- **Queue:** 1,000 MW of pending data center load, discretized in 100 MW blocks
- **Existing spare transmission capacity:** 200 MW
- **Transmission upgrade:** adds 500 MW of transmission capacity, costs $800M (~$1.6M/MW), 6-year lead time
- **Decision/Action space:** each year, wait or start the upgrade (once); 15-year horizon, discount factor 0.95
- **Costs:** capital cost of transmission upgrade, penalty for ready-to-energize load that cannot interconnect (swept as a parameter)

## Files

| File | Contents |
|---|---|
| `phase1.jl` | Phase 1 MDP: completion rate known (each pending block becomes ready to energize with probability 0.1 or withdraws from the interconnection queue with probability 0.2 per year, so 1/3 eventually connect, matching the CEC's 33% confidence level). Solved exactly by backward induction (528 states). Includes the penalty sweep and year-0 decision checks. |
| `phase2.jl` | Phase 2 Bayes-adaptive MDP: completion rate unknown, with a Beta(1, 2) prior updated using observed energizations and withdrawals. The posterior is determined by counts already in the state, so the model stays at 528 states and is solved exactly. Also contains the Monte Carlo simulator and policy evaluation. |
| `figures.jl` | Generates both figures. |
| `fig_threshold.png` | Build threshold vs. cost of delayed interconnection, with published reference points marked. |
| `fig_simulation.png` | Mean and 90th-percentile cost of three policies (build now, Phase 1, Phase 2) across simulated worlds. |

## How to run

Requires Julia 1.12 and two packages:

    ] add Distributions Plots

Then, from this folder in the Julia REPL:

    include("phase1.jl")    # Phase 1 results (penalty sweep, year-0 decisions)
    include("figures.jl")   # Runs Phase 2 simulations and regenerates both figures

## Key results

- With known attrition/completion rate, the optimal policy is a threshold rule: wait while load is uncertain, then build once enough load is ready. The build threshold falls from 700 MW to a 300 MW floor as the cost of delay rises.
- The year-0 decision flips from wait to build near the published lease-revenue reference point (~$1.65–1.8M per MW-year), so the decision is highly sensitive to the cost of delay assumption.
- Learning the completion rate (Phase 2) widens the range where waiting is optimal and lowers expected cost by up to ~5%, but raises tail (90th-percentile) cost: no policy wins on both mean cost and tail risk. This presents a tradeoff for planners/policymakers with varying levels of risk aversion.

## Data sources

Parameters are calibrated to public sources: the California Energy Commission's 2025 IEPR data center forecast methodology (confidence levels), CAISO Transmission Plans and recent South Bay transmission upgrade projects (cost and lead time), data center lease and compute revenue figures (delay-cost reference points), and an ERCOT value-of-lost-load study (upper bound). Full citations are in the project video.

## Note

Developed with assistance from Claude (Opus 5.5); full AI disclosure in course submission.
