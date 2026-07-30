# Reinforcement Learning Parameter Sensitivity Analysis — Reacher-v5

A reinforcement learning project training and analyzing PPO control policies on a simulated 2-link robotic reaching arm (MuJoCo's Reacher-v5), with a focus on how physical and control parameters affect learning speed and final performance.

## Overview

This project builds a full RL pipeline (MuJoCo + Gymnasium + Stable-Baselines3/PPO) to train an arm to reach randomly placed targets, then systematically investigates how changing joint damping, actuator gear (motor strength), and action noise affects training. A stretch-goal experiment also tests domain randomization for improved robustness to unseen conditions.

Full write-up, methodology, and results: see [`report/project1_report.docx`](report/project1_report.docx).

## Key finding

Damping and gear ratio mainly affect **learning speed** — the baseline configuration eventually catches up given more training time. Action noise, by contrast, imposes a **persistent performance cost** that additional training cannot fully overcome, since it represents irreducible randomness rather than learnable dynamics. Domain randomization trades some peak performance for substantially improved robustness across unseen conditions.

## Repo structure

## Experiments

| Experiment | Script | Description |
|---|---|---|
| Baseline | `train_reacher.py` | Unmodified Reacher-v5, 100k timesteps |
| Extended baseline | `train_reacher_baseline_300k.py` | Unmodified Reacher-v5, 300k timesteps |
| High damping | `train_reacher_high_damping.py` | Joint damping increased 1 → 5 |
| Low gear | `train_reacher_low_gear.py` | Actuator gear reduced 200 → 50 |
| Action noise | `train_reacher_action_noise.py` | Gaussian noise (std=0.2) added to every action |
| Action noise (300k) | `train_reacher_action_noise_300k.py` | Same as above, extended training |
| Domain randomization | `train_reacher_domain_randomization.py` | Noise std randomized per episode (0.0–0.4) |
| Generalization evaluation | `evaluate_generalization.py` | Tests all noise-related agents across unseen noise levels |

## Setup

Requires Python 3.14, MuJoCo, Gymnasium, Stable-Baselines3, PyTorch, pandas, and matplotlib:

## Running an experiment

Each training script saves its trained model to `models/`, logs episode rewards to `logs/`, and (where applicable) opens a MuJoCo render window to visualize the trained agent.