# ANYmal-D 13-Terrain Quadruped Locomotion Benchmark

Simulated in Isaac Lab across **13 procedural 3D triangle-mesh terrain families** (`gap`, `pit`, `radial_beam`, `stairs`, `parallel_box`, `balance_beam`, `stepping_stones`, `jump_box`, `maze`, `contour`, `islands`, `climb_box`, `inverted_slope`), with **104,000** training task configurations (`260` tiles of `10m x 10m`) and **2,080** disjoint held-out full-crossing routes (`160` per family).

## Source Files

| Component | Files |
| :--- | :--- |
| Procedural 3D Trimesh terrains | [trimesh_terrains.py](src/trimesh_terrains.py) |
| Task catalog builder (`104,000` train + `2,080` held-out) | [build_catalog_v4.py](src/build_catalog_v4.py), [build_catalog.py](src/build_catalog.py) |
| Isaac Lab batched physics scene, observations & rewards | [trimesh_scene.py](src/trimesh_scene.py), [navigation.py](src/navigation.py) |
| PPO trainer (public non-neural baselines) | [ppo_smoke.py](src/ppo_smoke.py), [trimesh_train.py](src/trimesh_train.py) |
| Deterministic 2,080-route evaluation & gait diagnostics | [eval_haa_full.py](src/eval_haa_full.py), [eval_common_panel.py](src/eval_common_panel.py), [diagnostics.py](src/diagnostics.py), [gait_observables_v1.py](src/gait_observables_v1.py) |

## Usage (Isaac Lab GPU Environment)

```bash
# 1. Build the frozen 260-tile v6 task catalog (104,000 train + 2,080 held-out routes)
python benchmarks/anymal_locomotion/src/build_catalog_v4.py

# 2. Train a public baseline (--method: uniform, plr, tabular_sgs_default, tabular_sgs_sharp, grid_sgs, knn_sgs)
python benchmarks/anymal_locomotion/src/trimesh_train.py \
  --catalog benchmarks/anymal_locomotion/catalog_v4 \
  --method tabular_sgs_sharp \
  --seed 73205 \
  --updates 5000 \
  --num-envs 4096 \
  --recipe recipe-13t-v6-agile \
  --out runs/s73205/tabular_sgs_sharp

# 3. Deterministic 2,080-route held-out evaluation
python benchmarks/anymal_locomotion/src/eval_haa_full.py \
  --catalog benchmarks/anymal_locomotion/catalog_v4 \
  --checkpoint runs/s73205/tabular_sgs_sharp/checkpoint-5000.pt \
  --panel-mode catalog_holdout \
  --out runs/s73205/tabular_sgs_sharp/eval_u5000
```
