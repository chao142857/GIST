# ANYmal-D locomotion

A quadruped must reach a goal on one of 13 terrain families. The scene contains two terrain seeds and ten difficulty levels per family, for 260 tiles. Each 10 m × 10 m tile contributes 400 training routes and eight held-out crossings. Train and holdout endpoints are disjoint.

[Watch the terrain clips](https://gist-rl.github.io/#anymal) · [View aggregate results](../../results/anymal_locomotion_main_results.json)

## Build the catalog

Run from this directory in a GPU-enabled Isaac Lab environment with the ANYmal-D assets, Warp, NumPy, SciPy and trimesh. The scene uses the first visible CUDA device.

```bash
python src/build_catalog_v4.py
```

[Terrain generation](src/trimesh_terrains.py) produces the collision meshes. The [catalog builder](src/build_catalog_v4.py) uses GPU ray casting to check foot and base clearance. It writes the route banks, training tiers, raw task descriptors, maze distance fields, and a hash manifest to `catalog_v4/`.

Each route stores the tile index, start position, start yaw and goal position. Positions are in meters and yaw is in radians. The training tiers contain 40 easy, 140 bridge and 220 full-crossing routes per tile. The 2,080 evaluation routes all require a full crossing.

## Evaluate a controller

Run the following in an Isaac Lab process launched from this directory. Launch Kit before importing simulator modules. Supply a callable `controller` that takes the batched observation tensor and returns 12 joint commands per row.

```python
from pathlib import Path
import sys
sys.path.insert(0, "src")

from trimesh_scene import TrimeshBatchedScene
from evaluate import evaluate_holdout

world = TrimeshBatchedScene(Path("catalog_v4"), num_envs=2080)
labels = evaluate_holdout(world, controller)
success_rate = (labels == 1).mean()
```

[Evaluation](src/evaluate.py) records the first terminal outcome of each route. Label 1 is stable arrival, 2 is a drop, 3 is a base collision and 4 is timeout. The [scene](src/trimesh_scene.py) computes observations and rewards, and the [arrival predicate](src/diagnostics.py) checks body orientation, motion, foot support and contact. [Gait diagnostics](src/gait_observables_v1.py) provide additional trajectory measurements.
