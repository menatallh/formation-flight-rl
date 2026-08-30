# Spacecraft Rendezvous Training and Visualization
## Problem formulation and state space

This project considers a **close-proximity spacecraft rendezvous problem**.
A chaser spacecraft begins with a position and velocity offset relative to a
follower spacecraft. The objective is to bring the chaser close to the
follower while also matching its velocity, so that the two spacecraft remain
near one another instead of merely crossing paths.

The problem is expressed in the follower-centered
**Radial–Tangential–Normal (RTN)** frame, also commonly called the
local-vertical/local-horizontal frame. All quantities therefore describe the
motion of the chaser **relative to the follower**.

### State space

The state is a six-dimensional relative state vector:

$$
\mathbf{s}_t =
\begin{bmatrix}
x_t & y_t & z_t & v_{x,t} & v_{y,t} & v_{z,t}
\end{bmatrix}^{\mathsf T}
\in \mathbb{R}^{6}.
$$

| State component | Meaning | Unit |
|---|---|---|
| $x$ | Radial separation between the chaser and follower | m |
| $y$ | Along-track separation | m |
| $z$ | Cross-track separation | m |
| $v_x$ | Relative radial velocity | m/s |
| $v_y$ | Relative along-track velocity | m/s |
| $v_z$ | Relative cross-track velocity | m/s |

The rendezvous target is the zero relative state:

$$
\mathbf{s}_{\mathrm{target}} =
\begin{bmatrix}
0 & 0 & 0 & 0 & 0 & 0
\end{bmatrix}^{\mathsf T}.
$$

Reaching this state means that the chaser is colocated with the follower and
has matched its relative velocity.


A Python project for training, evaluating, and visualizing a chaser spacecraft approaching a moving follower in a relative-orbit simulation.


<p align="center">
  <img src="all_models_rendezvous.gif" alt="Animated spacecraft rendezvous comparison" width="900">
</p>

The repository includes reusable training scripts, saved model checkpoints, comparison tools, an animated demonstration, a final-frame image, and machine-readable rollout results.

## Highlights

- Train curriculum and non-curriculum policies.
- Evaluate several saved models in the same rendezvous scenario.
- Compare chaser trajectories, position error, and velocity error.
- Export an animated GIF, a high-resolution final frame, and a JSON report.
- Train optional SAC or PPO checkpoints with Stable-Baselines3.
- Reproduce runs with a configurable random seed.

## Repository contents

| File | Purpose |
|---|---|
| `rendezvous_all_models_suite.py` | Main training, evaluation, and comparison entry point. |
| `rendezvous_success_visualization.py` | Creates rendezvous animations and can load optional SAC/PPO checkpoints. |
| `train_curriculum_sb3_template.py` | Standalone Stable-Baselines3 training script. |
| `curriculum_policy.pt` | Saved curriculum-policy checkpoint. |
| `non_curriculum_policy.pt` | Saved non-curriculum-policy checkpoint. |
| `all_models_rendezvous.gif` | Animated comparison of successful models. |
| `all_models_rendezvous_final.png` | Final high-resolution visualization frame. |
| `all_models_rollout_report.json` | Evaluation summary for every tested model. |
| `rl.py` | Original experimental code. |
| `rl_test.py` | Original testing and development code. |
| `run_rl.py` | Original training entry point. |

## Requirements

The main comparison suite requires:

- Python 3.10 or newer
- NumPy
- SciPy
- Matplotlib
- Pillow
- PyTorch

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv

# Linux or macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install numpy scipy matplotlib pillow torch
```

For the optional Stable-Baselines3 scripts, also install:

```bash
pip install stable-baselines3 gymnasium shimmy
```

## Quick start

### Recreate the animation from the bundled checkpoints

Run this command from the repository root:

```bash
python rendezvous_all_models_suite.py \
  --mode visualize \
  --output-dir . \
  --seed 0
```


```bash
python rendezvous_success_visualization.py --help
```

## Generated outputs

### Animation

`all_models_rendezvous.gif` shows the moving follower, the chaser trajectories, and the error histories for the successful models.

### Final frame

<p align="center">
  <img src="all_models_rendezvous_final.png" alt="Final spacecraft rendezvous comparison frame" width="900">
</p>

### Evaluation report

`all_models_rollout_report.json` records, for each evaluated model:

- success status;
- capture time;
- final position error;
- final velocity error;
- accumulated delta-v estimate;
- failure reason, when applicable.

Example:

```json
{
  "name": "Curriculum neural policy",
  "success": true,
  "success_time_pretty": "1h 35m",
  "final_position_error_m": 0.718351,
  "final_velocity_error_mps": 0.002152909,
  "delta_v_mps": 1.084519,
  "failure_reason": null
}
```

## Bundled example results

The following values come from the included example scenario and should not be treated as a general benchmark.

| Model | Success | Capture time | Final position error | Final velocity error | Delta-v estimate |
|---|---:|---:|---:|---:|---:|
| HCW full-state LQR | Yes | 1 h 52 min | 0.735760 m | 0.001490569 m/s | 1.096110 m/s |
| Curriculum neural policy | Yes | 1 h 35 min | 0.718351 m | 0.002152909 m/s | 1.084519 m/s |
| Non-curriculum neural policy | Yes | 1 h 56 min | 0.862589 m | 0.001964101 m/s | 1.411738 m/s |

## Reproducibility

Use the same checkpoint files, command-line arguments, output directory, and seed when reproducing a run:

```bash
python rendezvous_all_models_suite.py \
  --mode all \
  --output-dir outputs \
  --seed 0
```
Demo 

<p align="center">
  <img src="successful_models_rendezvous.gif" alt="All successful rendezvous models" width="900">
  <br><br>
  <img src="bh_rendezvous_success.gif" alt="Successful rendezvous simulation" width="900">
</p>


## Checkpoint compatibility

Use checkpoints with the script and configuration that created them. A checkpoint trained with different observation dimensions, action dimensions, scaling, or library versions may not load correctly.



## License

