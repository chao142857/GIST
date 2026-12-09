"""Independent evaluator & paired mean-vs-stochastic diagnostic on the 2,042 common panel.

Key guarantees (addressing AUDIT_WAVE1_20261124.md):
- Independently verifies source, index, and float32 array SHA256 of the ACTUAL evaluated panel
  (never copies catalog_holdout_sha256 from checkpoint metadata).
- Saves per-route source indices, labels, entered_radius, ever_near, max_hold_ticks,
  max_disp_from_start_m, min_dist_m, and start->goal region-transfer flags to routes.npz.
- Reports equal-terrain-weighted mean (mean of 13 terrain rates) alongside raw count.
- Supports --mode mean (deterministic actor mean) AND --mode stochastic (paired rollout using
  checkpoint's own Gaussian distribution std across one or more --action-seeds) on either
  --bank common2042 or --bank train_sample (stratified 2,042 routes from checkpoint's train bank).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic
import numpy as np

HERE = Path(__file__).resolve().parent
EXP_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from trimesh_terrains import TERRAIN_NAMES
from build_catalog import region_id


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_common_panel(exp_root: Path, panel_json: Path):
    spec = json.loads(panel_json.read_text())
    src_path = exp_root / spec["source"]
    src = np.load(src_path, allow_pickle=False)
    src_sha = hashlib.sha256(src.tobytes()).hexdigest()
    assert src_sha == spec["source_array_sha256"], f"Source SHA mismatch: {src_sha}"
    excl = set(int(i) for i in spec["exclude_source_rows"])
    keep = np.array([i for i in range(len(src)) if i not in excl], dtype="<i8")
    assert len(keep) == int(spec["n_retained"])
    idx_sha = hashlib.sha256(keep.tobytes()).hexdigest()
    assert idx_sha == spec["retained_source_indices_sha256_le_int64"], f"Index SHA mismatch: {idx_sha}"
    arr = np.ascontiguousarray(src[keep], dtype="<f4")
    arr_sha = hashlib.sha256(arr.tobytes()).hexdigest()
    assert arr_sha == spec["retained_array_sha256_c_order_le_float32"], f"Array SHA mismatch: {arr_sha}"
    per_ter = [int(np.sum((arr[:, 0].astype(int) // 20) == k)) for k in range(len(TERRAIN_NAMES))]
    if "n_retained_per_terrain_in_catalog_order" in spec:
        assert per_ter == spec["n_retained_per_terrain_in_catalog_order"], f"Terrain count mismatch: {per_ter}"
    return arr, keep, dict(
        panel_file=str(panel_json),
        panel_source=spec["source"],
        source_array_sha256=src_sha,
        actual_indices_sha256=idx_sha,
        actual_panel_sha256=arr_sha,
        n_routes=int(len(arr)),
    )


def load_train_sample(catalog_dir: Path, n_per_terrain: int = 157, seed: int = 20261124):
    """Deterministic stratified sample across 13 terrains (13 * 157 = 2,041 routes) from a train bank."""
    tr = np.load(catalog_dir / "train_tasks.npy", allow_pickle=False)
    kinds = tr[:, 0].astype(np.int64) // 20
    rng = np.random.default_rng(seed)
    chosen = []
    for k in range(len(TERRAIN_NAMES)):
        idxs = np.where(kinds == k)[0]
        pick = np.sort(rng.choice(idxs, size=n_per_terrain, replace=False))
        chosen.append(pick)
    keep = np.concatenate(chosen).astype("<i8")
    arr = np.ascontiguousarray(tr[keep], dtype="<f4")
    return arr, keep, dict(
        panel_file=str(catalog_dir / "train_tasks.npy"),
        panel_source=f"{catalog_dir.name}/train_tasks.npy (stratified seed={seed})",
        source_array_sha256=hashlib.sha256(tr.tobytes()).hexdigest(),
        actual_indices_sha256=hashlib.sha256(keep.tobytes()).hexdigest(),
        actual_panel_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
        n_routes=int(len(arr)),
    )


def compute_region_ids(arr: np.ndarray):
    n = len(arr)
    s_reg = np.empty(n, dtype=np.int32)
    g_reg = np.empty(n, dtype=np.int32)
    for i in range(n):
        tidx = int(arr[i, 0])
        k = tidx // 20
        l = tidx % 10
        name = TERRAIN_NAMES[k]
        d = l / 9.0
        s_reg[i] = region_id(name, float(arr[i, 1]), float(arr[i, 2]), float(arr[i, 3]), d)
        g_reg[i] = region_id(name, float(arr[i, 5]), float(arr[i, 6]), float(arr[i, 7]), d)
    return s_reg, g_reg


def rollout_once(world, alg, eval_arr: np.ndarray, *, hygiene: bool, recipe: str, fwd_mode: str,
                 ckpt_update: int, mode: str, action_seed: int | None, deadline: int):
    import torch
    from ppo_smoke import obs

    n = len(eval_arr)
    world.banks["diag"] = torch.tensor(eval_arr, device=world.device, dtype=torch.float32)
    world.select_bank("diag")
    world.place(world.env_ids, world.env_ids)

    # ALWAYS keep eval_mode() so EmpiricalNormalization stats are 100% frozen in both mean & stochastic modes!
    alg.eval_mode()
    if mode != "mean":
        assert action_seed is not None
        torch.manual_seed(action_seed)
        torch.cuda.manual_seed_all(action_seed)

    start_xy = world.robot.data.root_pos_w[:, :2].detach().cpu().numpy().copy()
    origins_xy = world.origins[:, :2].detach().cpu().numpy().copy()
    start_reg, goal_reg = compute_region_ids(eval_arr)
    tile_ids = eval_arr[:, 0].astype(np.int32)
    kinds = tile_ids // 20
    levels = tile_ids % 10

    done_label = np.zeros(n, dtype=np.int8)
    done_tick = np.full(n, deadline, dtype=np.int32)
    min_dist = np.full(n, np.inf, dtype=np.float32)
    max_hold = np.zeros(n, dtype=np.int32)
    max_disp = np.zeros(n, dtype=np.float32)
    ever_radius = np.zeros(n, dtype=np.bool_)
    ever_near = np.zeros(n, dtype=np.bool_)
    ever_stable = np.zeros(n, dtype=np.bool_)
    left_start_reg = np.zeros(n, dtype=np.bool_)
    entered_goal_reg = np.zeros(n, dtype=np.bool_)

    with torch.no_grad():
        for tick in range(1, deadline + 1):
            td = obs(world, clip_height=hygiene)
            if mode == "mean":
                action = alg.actor(td)
            else:
                # Sample directly from checkpoint's Gaussian actor distribution without mutating PPO storage
                action = alg.actor(td, stochastic_output=True)
            labels, sig = world.step(action, training_iteration=ckpt_update, recipe=recipe, fwd_mode=fwd_mode)
            lbl_np = labels.cpu().numpy()
            dist_np = sig["distance"].cpu().numpy()
            near_np = sig["near"].cpu().numpy()
            stable_np = sig["stable"].cpu().numpy()
            hold_np = world.hold.cpu().numpy()
            pos_w = world.robot.data.root_pos_w.detach().cpu().numpy()

            active = (done_label == 0)
            disp = np.hypot(pos_w[:, 0] - start_xy[:, 0], pos_w[:, 1] - start_xy[:, 1])
            min_dist[active] = np.minimum(min_dist[active], dist_np[active])
            max_hold[active] = np.maximum(max_hold[active], hold_np[active])
            max_disp[active] = np.maximum(max_disp[active], disp[active])
            ever_radius[active] |= (dist_np[active] <= 0.40)
            ever_near[active] |= near_np[active]
            ever_stable[active] |= stable_np[active]

            # Track region transition every 5 ticks or on episode end
            newly = active & (lbl_np != 0)
            if tick % 5 == 0 or np.any(newly):
                check_idx = np.where(active)[0]
                for idx in check_idx:
                    lx = float(pos_w[idx, 0] - origins_xy[idx, 0])
                    ly = float(pos_w[idx, 1] - origins_xy[idx, 1])
                    lz = float(pos_w[idx, 2] - 0.60)
                    r_now = region_id(TERRAIN_NAMES[kinds[idx]], lx, ly, lz, levels[idx] / 9.0)
                    if r_now != start_reg[idx]:
                        left_start_reg[idx] = True
                    if r_now == goal_reg[idx] and start_reg[idx] != goal_reg[idx]:
                        entered_goal_reg[idx] = True

            if np.any(newly):
                done_label[newly] = lbl_np[newly]
                done_tick[newly] = tick
            if np.all(done_label != 0):
                break

    done_label[done_label == 0] = 4
    return dict(
        label=done_label,
        end_tick=done_tick,
        min_dist_m=min_dist,
        max_hold_ticks=max_hold,
        max_disp_m=max_disp,
        ever_entered_radius=ever_radius,
        ever_near=ever_near,
        ever_stable=ever_stable,
        left_start_region=left_start_reg,
        entered_goal_region=entered_goal_reg,
    )


def summarize(eval_arr: np.ndarray, res: dict):
    kinds = eval_arr[:, 0].astype(np.int64) // 20
    lbl = res["label"]
    by_ter = []
    ter_rates = []
    ter_rad_rates = []
    for k, name in enumerate(TERRAIN_NAMES):
        m = (kinds == k)
        n_k = int(m.sum())
        succ = int((lbl[m] == 1).sum())
        rad = int(res["ever_entered_radius"][m].sum())
        near = int(res["ever_near"][m].sum())
        stab = int(res["ever_stable"][m].sum())
        reg_tr = int(res["entered_goal_region"][m].sum())
        rate = succ / n_k if n_k else 0.0
        rad_rate = rad / n_k if n_k else 0.0
        ter_rates.append(rate)
        ter_rad_rates.append(rad_rate)
        by_ter.append(dict(
            terrain=name, n=n_k,
            success=succ, rate=round(rate, 4),
            drop=int((lbl[m] == 2).sum()),
            base_contact=int((lbl[m] == 3).sum()),
            timeout=int((lbl[m] == 4).sum()),
            ever_entered_radius=rad, radius_rate=round(rad_rate, 4),
            ever_near=near, ever_stable=stab,
            entered_goal_region=reg_tr,
            med_disp_m=round(float(np.median(res["max_disp_m"][m])), 3),
            med_min_dist_m=round(float(np.median(res["min_dist_m"][m])), 3),
            med_max_hold_if_radius=(round(float(np.median(res["max_hold_ticks"][m & res["ever_entered_radius"]])), 1)
                                    if rad > 0 else 0.0),
        ))
    n = len(eval_arr)
    tot_succ = int((lbl == 1).sum())
    tot_rad = int(res["ever_entered_radius"].sum())
    tot_near = int(res["ever_near"].sum())
    tot_stab = int(res["ever_stable"].sum())
    agg = dict(
        n_routes=n,
        raw_success=tot_succ,
        raw_rate=round(tot_succ / n, 4),
        equal_terrain_mean_rate=round(float(np.mean(ter_rates)), 4),
        equal_terrain_radius_rate=round(float(np.mean(ter_rad_rates)), 4),
        ever_entered_radius=tot_rad,
        ever_near=tot_near,
        ever_stable=tot_stab,
        entered_goal_region=int(res["entered_goal_region"].sum()),
        drops=int((lbl == 2).sum()),
        base_contacts=int((lbl == 3).sum()),
        timeouts=int((lbl == 4).sum()),
        med_disp_m=round(float(np.median(res["max_disp_m"])), 3),
        med_min_dist_m=round(float(np.median(res["min_dist_m"])), 3),
        med_max_hold_if_radius=(round(float(np.median(res["max_hold_ticks"][res["ever_entered_radius"]])), 1)
                                if tot_rad > 0 else 0.0),
    )
    return agg, by_ter


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bank", choices=["common2042", "train_sample"], default="common2042")
    p.add_argument("--panel-json", type=Path, default=EXP_ROOT / "common_panel_v1_v2_2042.json")
    p.add_argument("--catalog", type=Path, default=EXP_ROOT / "catalog_v2")
    p.add_argument("--mode", choices=["mean", "stochastic", "paired"], default="mean",
                   help="paired runs mean + every seed in --action-seeds in one Isaac Lab session.")
    p.add_argument("--action-seeds", type=int, nargs="*", default=[101, 202, 303])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = monotonic()

    if args.bank == "common2042":
        eval_arr, src_idx, panel_meta = load_common_panel(EXP_ROOT, args.panel_json)
    else:
        eval_arr, src_idx, panel_meta = load_train_sample(args.catalog)

    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True)
    _app = launcher.app

    import torch
    from ppo_smoke import make_algorithm, obs, fingerprint
    from trimesh_scene import TrimeshBatchedScene

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if args.bank == "train_sample":
        expected_tr_sha = ck["initial"]["catalog_train_sha256"]
        if panel_meta["source_array_sha256"] != expected_tr_sha:
            raise ValueError(
                f"train_sample catalog mismatch! --catalog {args.catalog} has train_sha256="
                f"{panel_meta['source_array_sha256']}, but checkpoint was trained on {expected_tr_sha}"
            )
    init = ck["initial"]
    ckpt_sha = file_sha256(args.checkpoint)
    eval_sha = file_sha256(Path(__file__).resolve())

    world = TrimeshBatchedScene(args.catalog, len(eval_arr), terrain_friction=init["terrain_friction"],
                                max_episode_steps=init["max_episode_steps"])
    assert world.catalog_meta["collision_sha256"] == init["catalog_collision_sha256"], (
        f"Collision mesh mismatch: world={world.catalog_meta['collision_sha256']} ckpt={init['catalog_collision_sha256']}"
    )
    # Place once so obs shapes are valid for make_algorithm
    world.banks["diag"] = torch.tensor(eval_arr, device=world.device, dtype=torch.float32)
    world.select_bank("diag")
    world.place(world.env_ids, world.env_ids)

    readings = obs(world, clip_height=bool(init["hygiene"]))
    alg = make_algorithm(world, readings, init["updates"], gamma=init["gamma"],
                         hygiene=bool(init["hygiene"]), entropy_coef=init["entropy_coef"])
    alg.load(ck["ppo"], load_cfg=None, strict=True)
    actor_sha = fingerprint(alg.actor.state_dict())
    def _read_actor_std(actor) -> float:
        dist = getattr(actor, "distribution", None)
        if dist is None:
            return float("nan")
        if hasattr(dist, "std_param") and dist.std_param is not None:
            return float(dist.std_param.detach().abs().mean().item())
        if hasattr(dist, "log_std_param") and dist.log_std_param is not None:
            return float(dist.log_std_param.detach().exp().mean().item())
        try:
            return float(dist.std.detach().mean().item())
        except Exception:
            return float("nan")
    std_mean = _read_actor_std(alg.actor)

    # Verify stochastic action sampling path safely (rsl_rl MLPModel uses actor(td, stochastic_output=True) or forward)
    runs_to_do = []
    if args.mode in ("mean", "paired"):
        runs_to_do.append(("mean", None))
    if args.mode in ("stochastic", "paired"):
        for s in args.action_seeds:
            runs_to_do.append(("stochastic", int(s)))

    all_summaries = []
    for run_mode, aseed in runs_to_do:
        tag = "mean" if run_mode == "mean" else f"stoch_s{aseed}"
        res = rollout_once(
            world, alg, eval_arr,
            hygiene=bool(init["hygiene"]), recipe=init["recipe"], fwd_mode=init["fwd_mode"],
            ckpt_update=int(ck["update"]), mode=run_mode, action_seed=aseed,
            deadline=int(init["max_episode_steps"]),
        )
        agg, by_ter = summarize(eval_arr, res)
        summary = dict(
            tag=tag, mode=run_mode, action_seed=aseed,
            method=ck["method"], update=int(ck["update"]), train_seed=int(ck["seed"]),
            checkpoint=str(args.checkpoint), checkpoint_sha256=ckpt_sha,
            actor_sha256=actor_sha, action_std_mean=round(std_mean, 4),
            evaluator_sha256=eval_sha,
            panel=panel_meta,
            metrics=agg,
            wall_s=round(monotonic() - t0, 1),
        )
        all_summaries.append(summary)
        actor_sha_after = fingerprint(alg.actor.state_dict())
        assert actor_sha_after == actor_sha, f"Actor/normalizer mutated during {tag} replay! {actor_sha} != {actor_sha_after}"
        summary["actor_sha256_after"] = actor_sha_after
        sub = args.out / tag if len(runs_to_do) > 1 else args.out
        assert agg["raw_success"] + agg["drops"] + agg["base_contacts"] + agg["timeouts"] == agg["n_routes"], (
            f"Termination count closure failed: {agg}"
        )
        sub.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(sub / "routes.npz", source_row=src_idx, **res)
        (sub / "by_terrain.json").write_text(json.dumps(by_ter, indent=2) + "\n")
        tmp_sum = sub / "summary.json.tmp"
        tmp_sum.write_text(json.dumps(summary, indent=2) + "\n")
        tmp_sum.replace(sub / "summary.json")
        print(
            f"[COMMON-EVAL] {ck['method']:11s} u{int(ck['update']):04d} {tag:10s} ({args.bank}) | "
            f"eq_ter={100*agg['equal_terrain_mean_rate']:5.1f}% raw={agg['raw_success']:4d}/{agg['n_routes']} | "
            f"rad={agg['ever_entered_radius']:4d} ({100*agg['equal_terrain_radius_rate']:5.1f}%) "
            f"near={agg['ever_near']:4d} stab={agg['ever_stable']:4d} hold_if_rad={agg['med_max_hold_if_radius']:.1f} "
            f"med_disp={agg['med_disp_m']:.2f}m",
            flush=True,
        )

    if len(runs_to_do) > 1:
        (args.out / "paired_summary.json").write_text(json.dumps(all_summaries, indent=2) + "\n")
    os._exit(0)


if __name__ == "__main__":
    main()
