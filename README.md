# 🛰️ Formation-Flight-RL

**Reinforcement learning for low-thrust spacecraft rendezvous and formation flying, built on Clohessy–Wiltshire (HCW) relative orbital dynamics.**

This repository implements a modular `gym`-compatible environment in which a chaser satellite learns a continuous-thrust control policy to rendezvous with a target on a nearby orbit, using **PPO** and **SAC** (Stable-Baselines3) with curriculum learning over increasingly difficult initial separations and precision tolerances.

---

## Overview

Formation flying and rendezvous & proximity operations (RPO) require a controller that can steer a chaser satellite from an arbitrary relative state to a target state — safely, fuel-efficiently, and under the influence of orbital relative dynamics (differential gravity, Coriolis-like coupling between axes, etc.). This project frames that problem as a continuous-control RL task:

- **Dynamics**: relative motion is propagated with the **Hill–Clohessy–Wiltshire (HCW)** equations, either continuously integrated (RK45) or as a discretized linear state-space model.
- **Environment**: a custom `HCWGym` environment exposes the standard `reset()` / `step()` interface expected by Stable-Baselines3.
- **Curriculum**: initial relative separations start small and grow (or precision thresholds start loose and tighten) as training progresses, avoiding the sparse-reward problem of starting an agent from long range with tight docking tolerances.
- **Reward shaping**: a bounded, axis-weighted reward combines position error, velocity error, and a directional term that rewards velocity vectors pointing "downhill" toward the target.

---

## ✨ Key Features

- 📐 Analytic **periodic force-free HCW initial-state generator** (`rtn_periodic_force_free_motion`) for sampling physically consistent relative orbits
- 🔁 Two interchangeable dynamics back-ends: continuous **RK45 integration** and a **discretized linear state-space model** (`scipy.signal.StateSpace.to_discrete`)
- 🎯 Pluggable **reward functions** and **success/failure checkers** via small ABC interfaces, so reward shaping can be iterated on without touching the environment
- 🎓 **Curriculum learning** — both on the *initial-state sampler* (growing separation) and the *success checker* (shrinking precision thresholds), driven by an SB3 `BaseCallback`
- 🧮 **State normalization** via a `LinearScaler` mapping physical states to `[-1, 1]`
- 🤖 Training scripts for both **PPO** and **SAC**
- 📊 Built-in plotting for trajectories, reward-component breakdowns, and curriculum-stage state distributions

---

## 🧠 How It Works

```mermaid
flowchart LR
    subgraph Curriculum
        CI["Curriculum-aware\nInitial State Sampler"]
        CB["CurriculumCallback\n(advances stage every N steps)"]
    end

    subgraph Env["HCWGym (gym.Env)"]
        S["Relative State\n(x, y, z, vx, vy, vz)"]
        DYN["HCW Dynamics\n(RK45 or discrete A/B)"]
        RW["Reward Function\n(position + velocity + directional)"]
        SC["Success / Failure\nChecker"]
    end

    AGENT["RL Agent\n(PPO or SAC)"]

    CI -- "sampled initial state" --> S
    AGENT -- "thrust action ∈ [-1,1]³" --> DYN
    S --> DYN
    DYN -- "next state" --> S
    S --> RW
    RW -- "reward" --> AGENT
    S --> SC
    SC -- "done / success" --> AGENT
    SC -. "advance stage" .-> CB
    CB -. "harder init states\ntighter tolerances" .-> CI
```

Each training step: the agent observes the scaled relative state, outputs a normalized 3-axis thrust command, the dynamics model propagates the state forward one timestep (default `dt = 60 s`), and the reward function scores the result against the target state.

---

## 🪐 Relative Motion Model (HCW / Clohessy–Wiltshire)

The chaser's state relative to the target is the 6-vector $\mathbf{x} = [x, y, z, \dot{x}, \dot{y}, \dot{z}]^\top$ expressed in the target's local RTN (radial / along-track / cross-track) frame. For a circular reference orbit with mean motion $n = \sqrt{\mu / a^3}$, the linearized equations of motion are:

$$
\ddot{x} - 2n\dot{y} - 3n^2x = u_x, \qquad
\ddot{y} + 2n\dot{x} = u_y, \qquad
\ddot{z} + n^2z = u_z
$$

which the code encodes as a continuous-time state-space system $\dot{\mathbf{x}} = A\mathbf{x} + Bu$:

```python
n = sqrt(mu / a**3)
A = [[0, 0, 0, 1, 0, 0],
     [0, 0, 0, 0, 1, 0],
     [0, 0, 0, 0, 0, 1],
     [3n², 0, 0, 0, 2n, 0],
     [0, 0, 0, -2n, 0, 0],
     [0, 0, -n², 0, 0, 0]]
B = [[0,0,0], [0,0,0], [0,0,0], [1,0,0], [0,1,0], [0,0,1]]
```

This is discretized (`scipy.signal.StateSpace.to_discrete`) for fast rollouts, or integrated continuously with `RK45` when finer fidelity per control step is needed.

**Initial states** are sampled from the closed-form *periodic, force-free* solution of the HCW equations (a bounded relative orbit with no along-track drift), parameterized by relative eccentricity/inclination-like amplitudes $(\delta_e, \delta_i, \delta_u)$ and phase angles $(\alpha, \beta)$:

$$
x = -a\,\delta_e\cos(nt-\alpha), \quad
y = 2a\,\delta_e\sin(nt-\alpha) + a\,\delta_u, \quad
z = a\,\delta_i\sin(nt-\beta)
$$

This lets the curriculum sampler dial the *amplitude* of these parameters up or down to control how far apart the chaser and target start out.

---

## 🏗️ Project Structure

| Component | Class(es) | Responsibility |
|---|---|---|
| **Dynamics** | `HCWDynamics`, `HCWDynamicsDiscrete` | Propagate the relative state forward one timestep (RK45 or discrete linear model) |
| **Initial-state sampling** | `ForceFreeHCWInitializer`, `generate_random_force_free_initial_state` | Sample physically valid, periodic relative orbits, curriculum-scaled |
| **Reward** | `BaseRewardFunction`, `BoundedRewardFunctionScaled` | Shape reward from position error, velocity error, and directional velocity alignment |
| **Success / failure** | `BaseSuccessChecker`, `ProximitySuccessChecker`, `CurriculumSuccessChecker` | Detect docking success, bound violations, and curriculum-tightening thresholds |
| **State scaling** | `LinearScaler` | Normalize/unnormalize physical states to `[-1, 1]` for the policy network |
| **Target sampling** | `BaseStartingState`, `FixedStartingState` | Define the target relative state (fixed at the origin by default) |
| **Environment** | `HCWGym(gym.Env)` | Wires the above into a standard Gym `reset()`/`step()` interface |
| **Curriculum driver** | `CurriculumCallback(BaseCallback)` | SB3 callback that advances the curriculum stage every *N* timesteps during training |

---

## 🎓 Curriculum Learning

Training starts with the chaser spawned close to the target and progressively increases task difficulty:

```mermaid
flowchart LR
    S1["Stage 1\nsmall separation\nloose tolerance"] --> S2["Stage 2..N-1\ngrowing separation\ntightening tolerance"] --> SN["Final Stage\nfull separation\nprecision docking"]
```

`CurriculumCallback` ticks the stage forward on a fixed timestep schedule, while `CurriculumSuccessChecker` independently tightens position/velocity success thresholds as the agent demonstrates sustained precision — so the definition of "success" gets stricter in step with the agent's growing competence.

---

## 🎯 Reward Shaping

The reward combines three bounded terms:

- **Position reward** — `exp(-weighted_pos_error)`, axis-weighted (along-track weighted higher) squared position error, smoothly bounded in `[0, 1]`
- **Velocity reward** — same construction for velocity error
- **Directional reward** — cosine similarity between the velocity vector and the direction toward the target, rewarding "closing" trajectories over drifting ones
- **Success bonus** — an additive bonus once position/velocity error drop under tight thresholds

```mermaid
flowchart TD
    PE["Position Error"] --> PR["Position Reward (exp, bounded)"]
    VE["Velocity Error"] --> VR["Velocity Reward (exp, bounded)"]
    PE --> DR["Directional Reward\n(cosine similarity of v and -error)"]
    VE --> DR
    PR --> TOT["Weighted Sum"]
    VR --> TOT
    DR --> TOT
    TOT --> BONUS{"Within precision\nthreshold?"}
    BONUS -- yes --> FINAL["+ Success Bonus"]
    BONUS -- no --> FINAL
```

The repo includes a couple of iterations on this reward (weighting schemes, threshold shrinking logic) — see the source for the exact variant currently wired into training.

---

## 🚀 Getting Started

### Install

```bash
pip install stable-baselines3 gymnasium shimmy numpy scipy matplotlib
```

### Quickstart

```python
from stable_baselines3 import PPO

env = HCWGym(
    success_checker=ProximitySuccessChecker(scaler_low, scaler_high, threshold=0.01),
    reward_function=BoundedRewardFunctionScaled(),
    dynamics=HCWDynamics(),
    target_state=FixedStartingState(state_dim=6, fixed_state=np.zeros(6)),
    state_scaler=LinearScaler(scaler_low, scaler_high),
    observation_space=spaces.Box(low=scaler_low, high=scaler_high, shape=(6,), dtype=np.float32),
    max_steps=1000,
)

model = PPO("MlpPolicy", env, learning_rate=3e-4, gamma=0.99, n_steps=4096, batch_size=512)
model.learn(total_timesteps=1_000_000, callback=curriculum_callback)
```

---

## 🏋️ Training Configurations

| | **PPO** | **SAC** |
|---|---|---|
| Learning rate | `3e-4` | `3e-4` |
| Gamma | `0.99` | `0.99` |
| Batch size | `512` | `256` |
| Rollout / other | `n_steps=4096`, `n_epochs=10`, `ent_coef=0.01` | `tau=0.005` |
| Total timesteps | `1,000,000` | `700,000` |

Both are trained against the same curriculum-driven `HCWGym` environment, with `CurriculumCallback` advancing the difficulty stage on a fixed timestep interval.

---

## 📊 Results & Visualization

The repo includes plotting utilities to inspect training and rollout behavior:

- **Chaser position / velocity vs. time** — per-axis trajectory plots for evaluation rollouts
- **Reward component evolution** — position / velocity / directional reward contributions over an episode
- **Adaptive reward weight logging** — how curriculum-driven weighting terms shift over training
- **State distribution per curriculum stage** — box plots of sampled position/velocity ranges at each stage, useful for sanity-checking the curriculum sampler

> Add generated plots or a short GIF of a rollout here once available — it makes a big difference for anyone skimming the repo.

---

## 🧩 Notes

This module set was consolidated from exploratory notebook work, so a few things worth knowing before extending it:

- Several reward-function variants are defined in sequence in the source; the **last definition in the file** is the one actually used at import time — worth splitting into separate, named classes/files.
- A couple of dynamics/config constants (max thrust, in particular) are set inconsistently across classes — confirm the active value before drawing conclusions from thrust magnitudes.
- Originally built against `gym` + `shimmy` for Stable-Baselines3 compatibility; migrating fully to `gymnasium`'s 5-tuple `step()` API is a natural next step.
- Model checkpoint paths currently point at a Colab session (`/content/...`) and should be parameterized for local/cluster use.

---

## 📄 License

Add a license (MIT/Apache-2.0 are common choices for research code) before making the repo public, if not already present.
