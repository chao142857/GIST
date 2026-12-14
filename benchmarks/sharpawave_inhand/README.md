# SharpaWave in-hand manipulation

The 22-joint right hand performs five tasks. It reorients a polyhedron, spins a rod in the palm, rolls a cylinder around its axis, translates a block and lifts an object with its fingertips. Each family has 12 collision geometries and eight reset grasps per geometry.

[Watch the skill showcase](https://gist-rl.github.io/#dexhand) · [View aggregate results](../../results/sharpawave_inhand_main_results.json)

## Generate the task splits

From this directory, use the CPU dependencies listed in [requirements.txt](../../requirements.txt).

```bash
python -c "from dexbench.catalog import freeze_catalog_v3; freeze_catalog_v3()"
```

This writes `catalog_v3_1m/` with one million training configurations, 640 calibration configurations, 1,280 hard holdout configurations and a checksum manifest. Each family contributes 200,000 training and 256 holdout configurations. Training is split across easy, bridge and hard tiers in proportions of 20%, 35% and 45%.

## Prepare simulation assets

Supply the SharpaWave right-hand model separately. Set `SHARPA_ROOT` to the folder containing `wave_01/right_sharpa_wave/`, including `right_sharpa_wave.xml`, `right_sharpa_wave.usda` and their dependencies. Use MuJoCo with the Python `MjSpec` API to build and validate the grasp bank.

```bash
export SHARPA_ROOT=/path/to/sharpa-urdf-usd-xml
python -m dexbench.assets_and_grasps
```

[Object and grasp generation](dexbench/assets_and_grasps.py) writes the procedural assets and initial grasp bank to `assets_v3/`. Keep the same hand model and environment variable for simulation.

## Evaluate a controller

Start a GPU-enabled Isaac Lab application with the hand assets and MuJoCo available. The callable `controller` receives the [175-component observation](dexbench/observations.py) and returns 22 actions per row.

```python
from dexbench.catalog import load_tasks_v3
from dexbench.multi_task_env import make_dexbench_v3_env, evaluate_multitask_paired_v2

rows = load_tasks_v3(split="holdout", passive=True)
env = make_dexbench_v3_env(num_envs=120)
try:
    metrics, outcomes = evaluate_multitask_paired_v2(env, controller, rows)
    print(metrics["macro_win_rate"])
finally:
    env.close()
```

The [environment](dexbench/multi_task_env.py) assigns each row to a matching collision asset. Four fixed grasp indices (0, 2, 4, 6) produce 5,120 episodes. Macro success gives the five families equal weight. The [task definitions](dexbench/specs.py), [mechanics](dexbench/mechanics.py) and [symmetries](dexbench/symmetry.py) define the outcome criteria.
