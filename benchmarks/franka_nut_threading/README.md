# Franka nut threading

A Franka arm starts with a nut in its gripper and must thread it onto a bolt. M12, M16 and M20 sizes, two pitches, and two clearances produce 12 geometries. Each has three starting conditions. The threads may already be engaged, the nut may be near the bolt entrance, or it may start in free space.

[Interactive scaling plot](https://gist-rl.github.io/?robot=arm#results) · [View aggregate results](../../results/franka_nut_threading_main_results.json)

## Prepare the assets

Use Python 3.11 or later, a compatible GPU-enabled Isaac Lab installation, its USD Python bindings (`pxr`), PyTorch and NumPy. Run from this directory. Set `FACTORY_DIR` to your local Isaac Lab Factory asset directory containing `factory_bolt_m16.usd`, `factory_nut_m16.usd` and `franka_mimic.usd`.

```bash
export FACTORY_DIR=/path/to/Isaac/IsaacLab/Factory
python prepare_assets.py
```

The [asset builder](prepare_assets.py) checks the three source SHA-256 digests, generates collision geometry with the specified pitches and clearances, and checks radial overlap. It writes a manifest and 25 USD files to `assets/collision/`. The source USDs must match the digests listed in the script.

## Generate the task pools

The [catalog builder](build_catalog.py) uses one visible GPU and four logical random streams per stratum. Try a small catalog before building the full pools. Use a new output directory for each invocation.

```bash
python build_catalog.py train pools/check --size 72 --num-envs 128
python build_catalog.py holdout pools/holdout
python build_catalog.py train pools/train
```

Each split contains structured reset states in `tasks.npy`, 19 raw physical descriptors in `features.npy`, and a `catalog.json` file with stratum boundaries. The four-million-task training pool also includes nested index arrays for 32,768 and 1,000,000 tasks. Apply each array to the same full pool. The holdout uses independent seeds and 96 tasks for each of the 36 geometry and start-condition pairs.

[Reset generation](franka_catalog_v6.py) solves inverse kinematics and checks initial contact, grasp stability and passive motion. Engaged resets also undergo a full passive episode. The recorded mass scale is metadata. The scene uses each variant's baked nominal mass. Physics-based generation can produce different accepted states across simulator builds and batch sizes. The original task arrays and run snapshots are excluded.

## Evaluate a controller

After starting a headless Isaac Lab application, pass a callable `controller` that maps policy observations to six pose deltas and one incremental gripper command per environment.

```python
import numpy as np
from evaluate import evaluate_holdout
from franka_v6_scene import FrankaV6Scene
from franka_geometry import TERMINAL_SUCCESS

rows = np.load("pools/holdout/tasks.npy", mmap_mode="r", allow_pickle=False)
scene = FrankaV6Scene(len(rows))
labels = evaluate_holdout(scene, rows, controller)
print((labels == TERMINAL_SUCCESS).mean())
```

The [scene](franka_v6_scene.py) checks radial and axial errors, tilt, and coupled rotation and descent. A successful episode must satisfy both geometric and helical conditions for ten consecutive steps. Each episode allows up to 250 control steps at 25 Hz. [Evaluation](evaluate.py) keeps the first terminal outcome per task.
