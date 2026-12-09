# GIST — Benchmarks, Baselines, and Simulation Results

Formerly known as nSGS.

This repository hosts the public robotics curriculum-learning **benchmarks**, **non-neural curriculum baselines**, **main simulation results**, and a **SharpaWave dexterous in-hand manipulation demo** for **GIST** (adaptive curriculum learning for large-scale robot reinforcement learning).

> **Release Scope:** This public release provides the **ANYmal-D quadruped locomotion** and **SharpaWave 22-DoF dexterous in-hand manipulation** benchmark environments, the unified non-neural baseline sampler library (`gist_baselines`), main multi-seed simulation results, and a SharpaWave demo video. The core GIST algorithm implementation and manuscript code are withheld while the manuscript is in preparation. All results reported here are conducted in simulation.

## Demo

**SharpaWave 22-DoF Dexterous In-Hand Manipulation (Simulation):**

- [Download / Watch SharpaWave Demo (`assets/demos/sharpawave_demo.mp4`)](assets/demos/sharpawave_demo.mp4)

## Main Simulation Results

### 1. ANYmal-D Quadruped Locomotion

Simulated in Isaac Lab across **13 procedural 3D terrain families**, **104,000** training task configurations, and **2,080** disjoint held-out routes (`4,096` parallel environments, `5,000` PPO updates, `4` paired seeds). Full summary JSON: [results/anymal_locomotion_main_results.json](results/anymal_locomotion_main_results.json).

| Method | Held-out Success (4 seeds) | Clean Success @5k | AUC |
| :--- | :---: | :---: | :---: |
| Uniform | 57.6 ± 3.9% | 56.5 ± 3.6% | 0.435 |
| PLR | 57.3 ± 4.6% | 55.8 ± 4.5% | 0.435 |
| SGS-default | 62.8 ± 7.2% | 60.0 ± 6.5% | 0.477 |
| SGS | 63.3 ± 3.3% | 62.0 ± 3.3% | 0.470 |
| Grid-SGS | 58.4 ± 5.0% | 56.9 ± 4.9% | 0.463 |
| kNN-SGS | 58.3 ± 4.2% | 56.9 ± 3.8% | 0.464 |
| GIST-Opt | 73.6 ± 1.9% | 63.6 ± 15.4% | 0.585 |
| **GIST** | **75.2 ± 1.9%** | **72.4 ± 3.7%** | **0.598** |

GIST outperforms the strongest non-neural baseline (`SGS`) by **+11.9 percentage points** and surpasses all non-neural baselines' final held-out success by **2,000 PPO updates**.

### 2. SharpaWave 22-DoF Dexterous In-Hand Manipulation

Simulated in Isaac Lab across **5 in-hand manipulation task families** (`axial_roll`, `fingertip_lift`, `polyhedron_reorientation`, `in_hand_translation`, `planar_spin`), **1,000,000** task configurations, and **5,120** hard held-out tasks (`10,000` PPO updates, `3` seeds). Full summary JSON: [results/sharpawave_inhand_main_results.json](results/sharpawave_inhand_main_results.json).

| Method | Held-out Macro Success (3 seeds) | AUC |
| :--- | :---: | :---: |
| Uniform | 39.0 ± 4.0% | 0.284 |
| PLR | 36.7 ± 2.1% | 0.285 |
| SGS-default | 34.8 ± 6.3% | 0.256 |
| SGS | 37.4 ± 4.1% | 0.256 |
| Grid-SGS | 37.1 ± 1.1% | 0.258 |
| kNN-SGS | 41.4 ± 0.3% | 0.309 |
| GIST-Opt | 40.8 ± 5.2% | 0.297 |
| **GIST** | **45.8 ± 0.7%** | **0.324** |

GIST improves macro success by **+4.4 percentage points** over the strongest non-neural baseline (`kNN-SGS`), with **+18.4 pp** on fingertip lift and **+9.3 pp** on polyhedron reorientation.

## Installation

### Baseline Library & CPU Verification

Requires Python `>= 3.11`, NumPy `>= 1.24`, and PyTorch `>= 2.6`:

```bash
git clone https://github.com/chao142857/GIST.git
cd GIST
pip install -e .
```

### Simulation Environment (GPU)

Full training and held-out evaluation on ANYmal-D and SharpaWave require an NVIDIA GPU environment with **Isaac Sim 5.1**, **Isaac Lab**, and **RSL-RL** (SharpaWave catalog utilities additionally use `scipy`).

## Quick Start

### 1. Run CPU Unit Tests (No Simulator Required)

```bash
PYTHONPATH=src:benchmarks/sharpawave_inhand OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

### 2. Use the Public Curriculum Baselines (`gist_baselines`)

```python
from gist_baselines import TaskPool, build_sampler

pool = TaskPool.from_raw(raw_features, bounds=bounds, periodic_dims=(1,))
sampler = build_sampler("tabular_sgs", pool, seed=42, kernel="sharp", history=100)

task_ids = sampler.sample(256)
sampler.record(task_ids, episode_successes, update=1)
diagnostics = sampler.step_update(1)
```

Built-in public baselines: `uniform`, `tabular_sgs`, `grid_sgs`, `knn_sgs`, `plr`. External `TaskSampler` implementations can be registered via `gist_baselines.register_sampler(name, factory)`.

### 3. Run Benchmarks

- **ANYmal-D 13-Terrain Locomotion**: see [benchmarks/anymal_locomotion/README.md](benchmarks/anymal_locomotion/README.md)
- **SharpaWave 22-DoF Dexterous In-Hand Manipulation**: see [benchmarks/sharpawave_inhand/README.md](benchmarks/sharpawave_inhand/README.md)

## Repository Structure

```text
GIST/
├── pyproject.toml                       # Package definition (`gist-benchmarks`)
├── src/gist_baselines/                  # Unified non-neural curriculum baselines
│   ├── base.py, kernels.py              # TaskPool, TaskSampler interface & SGS Beta kernels
│   ├── uniform.py, tabular.py           # Uniform & Tabular-SGS baselines
│   ├── grid.py, knn.py, plr.py          # Grid-SGS, kNN-SGS & PLR baselines
│   └── registry.py                      # build_sampler() & register_sampler()
├── benchmarks/
│   ├── anymal_locomotion/               # ANYmal-D 13-terrain 3D Trimesh benchmark
│   └── sharpawave_inhand/               # SharpaWave 22-DoF in-hand manipulation benchmark
├── results/                             # Main multi-seed simulation result summaries
├── assets/demos/                        # SharpaWave simulation demo video
└── tests/                               # Standalone CPU tests for baselines & benchmarks
```

## Status

**Manuscript in Preparation.**

## Acknowledgements & License

This benchmark suite builds on [A Balanced Data Diet (SGS)](https://arxiv.org/abs/2610.12465v1), [LeggedManip_Lab](https://github.com/zzzJie-Robot/LeggedManip_Lab), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), and [RSL-RL](https://github.com/leggedrobotics/rsl_rl).

Original code is released under [Apache-2.0](LICENSE). Upstream implementations and external robot assets remain subject to their respective licenses. See [THIRD_PARTY.md](THIRD_PARTY.md), [NOTICE](NOTICE), and [LICENSES](LICENSES).
