# 🛰️ Formation-Flight-RL

**Reinforcement learning for low-thrust spacecraft rendezvous and formation flying.**

This repository implements a `gym`-compatible environment in which a chaser satellite learns a continuous-thrust control policy to rendezvous with a target on a nearby orbit. The agent is trained with modern RL algorithms (PPO and SAC via Stable-Baselines3), using a curriculum that increases task difficulty over the course of training.

---

## Overview

Formation flying and rendezvous & proximity operations (RPO) require a controller that can steer a chaser satellite from an arbitrary relative state to a target state — safely, fuel-efficiently, and under the influence of orbital relative dynamics. This project frames that problem as a continuous-control reinforcement learning task, built around a custom environment that exposes the standard Gym `reset()` / `step()` interface expected by Stable-Baselines3.

Training difficulty ramps up over time: the agent starts with easier configurations (small separations, loose precision requirements) and progresses toward the full rendezvous task as it demonstrates competence. This staged approach helps avoid the sparse-reward problem that comes with dropping an agent straight into the hardest version of a task.

---

## ✨ Key Features

- 🔁 A modular environment with pluggable components — dynamics, reward shaping, and success/failure criteria — that can each be iterated on independently
- 🎓 Curriculum learning that scales task difficulty as training progresses
- 🧮 State normalization for stable policy learning
- 🤖 Training scripts for both **PPO** and **SAC**
- 📊 Built-in plotting for trajectories, reward breakdowns, and curriculum progress

---

## 🚀 Getting Started

### Install

```bash
pip install stable-baselines3 gymnasium shimmy numpy scipy matplotlib
```

From there, the environment can be instantiated and trained with either PPO or SAC using Stable-Baselines3's standard training workflow.

---

## 📊 Results & Visualization

The repo includes plotting utilities to inspect training and rollout behavior:

- **Chaser position / velocity vs. time** — per-axis trajectory plots for evaluation rollouts
- **Reward component evolution** — how different reward contributions evolve over an episode
- **Adaptive reward weight logging** — how curriculum-driven weighting terms shift over training
- **State distribution per curriculum stage** — useful for sanity-checking the curriculum sampler

> Add generated plots or a short GIF of a rollout here once available — it makes a big difference for anyone skimming the repo.

---

## 📄 License

Add a license (MIT/Apache-2.0 are common choices for research code) before making the repo public, if not already present.
