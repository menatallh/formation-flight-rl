# Experiment 14: Scaled Bounded Reward with Adaptive Weighting

## Objective

Investigate the performance of a scaled, bounded reward function with adaptive component weighting in a curriculum learning setup for spacecraft control via PPO. The reward encourages precision in position and velocity tracking, penalizes thrust usage, and dynamically adjusts emphasis across training stages.

## Setup

### Starting State
Initialized through a curriculum-driven sampling function. Early stages constrain initial state perturbations; as training progresses, broader state deviations are introduced proportionally to curriculum stage.

### Target State
Fixed across all training episodes.

### Reward Function

A composite reward bounded within `[0, 1]`, with the following components:

1. **Position Reward** — Quadratic decay based on position error norm, clipped to maintain numerical stability.
2. **Velocity Reward** — A hybrid metric combining cosine similarity for directional alignment and exponential decay of magnitude difference, normalized to `[0, 1]`.
3. **Thrust Penalty** — Quadratic penalty on normalized thrust usage.

Adaptive weights are applied based on curriculum stage and observed variance in reward components. An additional bonus is provided when both position and velocity errors fall below tight thresholds, incentivizing fine control.

### Curriculum Strategy

Curriculum stage increases linearly up to a maximum, influencing both initial state sampling and adaptive reward weights. This facilitates gradual policy refinement, from basic stabilization to complex maneuvering.

## Metrics

Evaluation includes:
- Reward convergence
- Variance tracking of reward components
- Position/velocity alignment
- Thrust minimization across curriculum stages
- Generalization on unseen high-deviation states

## Results

### Position Convergence

<!-- ADD IMAGE: position convergence plot -->
<p align="center">
  <img src="e15_p2.png" alt="Position Convergence" width="600">
</p>

### Velocity Convergence

<!-- ADD IMAGE: velocity convergence plot -->
<p align="center">
  <img src="e15_v.png" alt="Velocity Convergence" width="600">
</p>

## Citation

