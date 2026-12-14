"""Evaluate a caller-supplied, stateless observation-to-action function."""

import torch

from franka_catalog_v6 import reset_rows
from franka_protocol_v6 import EPISODE_STEPS


@torch.no_grad()
def evaluate_holdout(scene, rows, controller):
    """Return the first terminal reason per task, preserving catalog order."""
    if len(rows) != scene.count:
        raise ValueError("Use one environment per task in this panel")
    reset_rows(scene, scene.ids, rows)
    terminal = torch.zeros_like(scene.ids)
    for _ in range(EPISODE_STEPS):
        observation, _ = scene.observations()
        actions = controller(observation)
        if actions.shape != (scene.count, 7) or not torch.isfinite(actions).all():
            raise ValueError("Expected finite pose and gripper commands per robot")
        reason, *_ = scene.step(actions, keep_joint_mask=terminal != 0)
        terminal = torch.where(terminal == 0, reason, terminal)
        if torch.all(terminal != 0):
            return terminal.cpu().numpy()
    raise RuntimeError("Incomplete holdout panel")
