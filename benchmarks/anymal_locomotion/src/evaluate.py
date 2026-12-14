"""Evaluate a caller-supplied, stateless observation-to-action function."""

import torch


@torch.no_grad()
def evaluate_holdout(world, controller):
    """Return the first terminal label per held-out route in catalog order."""
    count = len(world.banks["holdout"])
    if world.n != count:
        raise ValueError(f"Use {count} environments for this holdout panel")
    world.select_bank("holdout")
    world.place(world.env_ids, world.env_ids)
    terminal = torch.zeros_like(world.env_ids)
    for _ in range(world.max_episode_steps):
        actions = controller(world.observations())
        if actions.shape != (count, 12) or not torch.isfinite(actions).all():
            raise ValueError("Expected a finite 12-joint action per robot")
        labels, _ = world.step(actions)
        terminal = torch.where(terminal == 0, labels, terminal)
        if torch.all(terminal != 0):
            return terminal.cpu().numpy()
    raise RuntimeError("Incomplete holdout panel")
