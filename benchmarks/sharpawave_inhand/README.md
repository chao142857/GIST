# SharpaWave 22-DoF Dexterous In-Hand Manipulation Benchmark

Simulated in Isaac Lab across **5 in-hand manipulation task families** (`axial_roll`, `fingertip_lift`, `polyhedron_reorientation`, `in_hand_translation`, `planar_spin`) over a continuous pool of **1,000,000** task configurations, evaluated on **5,120** disjoint hard held-out episodes (`1,024` per family).

## Source Files

| Component | Files |
| :--- | :--- |
| Task family specs, symmetry & contact mechanics | [specs.py](dexbench/specs.py), [symmetry.py](dexbench/symmetry.py), [mechanics.py](dexbench/mechanics.py) |
| Parametric object assets & grasp templates | [assets_and_grasps.py](dexbench/assets_and_grasps.py) |
| Task catalog builder, block baselines & budget router | [catalog.py](dexbench/catalog.py) |
| Multi-task Isaac Lab environment & PPO module | [multi_task_env.py](dexbench/multi_task_env.py), [ppo_multitask.py](dexbench/ppo_multitask.py) |

## Public Baselines Supported

Built-in non-neural samplers via `make_sampler_v3(...)`:
`uniform`, `plr`, `tabular_sgs_default`, `tabular_sgs_sharp`, `grid_sgs`, `knn_sgs`.

Custom `TaskSampler` implementations can be plugged in via `gist_baselines.register_sampler(...)`.
