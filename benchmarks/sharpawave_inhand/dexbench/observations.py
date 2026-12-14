"""Pack the fixed palm-frame observation layout."""

import torch

from .specs import FINGERS, OBS_SLICES


def build_unified_observation(
    q_norm: torch.Tensor,
    qd_scaled: torch.Tensor,
    target_norm: torch.Tensor,
    prev_action: torch.Tensor,
    fingertip_rel_obj: torch.Tensor,
    finger_contact_bin: torch.Tensor,
    finger_contact_force: torch.Tensor,
    palm_contact: torch.Tensor,
    gravity_palm: torch.Tensor,
    time_frac: torch.Tensor,
    task_onehot: torch.Tensor,
    obj_pos_rel_anchor: torch.Tensor,
    obj_rot6d_palm: torch.Tensor,
    obj_linvel_palm: torch.Tensor,
    obj_angvel_palm: torch.Tensor,
    goal_and_progress: torch.Tensor,
    priv_phys_and_geom: torch.Tensor,
) -> torch.Tensor:
    """Pack a batch of palm-frame features using the frozen observation slices."""
    inputs = locals()
    n = q_norm.shape[0]
    blocks = []
    for name, (start, stop) in OBS_SLICES.items():
        block = inputs[name]
        if name == "fingertip_rel_obj" and block.shape == (n, len(FINGERS), 3):
            block = block.flatten(1)
        if name == "time_frac" and block.shape == (n,):
            block = block.unsqueeze(-1)
        if block.shape != (n, stop - start):
            raise ValueError(f"{name} must have shape {(n, stop - start)}, got {tuple(block.shape)}")
        blocks.append(block)
    return torch.cat(blocks, dim=-1).nan_to_num().clamp(-10.0, 10.0)
