"""Shared PPO and the simulator-independent V2 observation layout."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn

from .specs import ACTION_DIM, FINGERS, NUM_TASKS, OBS_DIM, OBS_SLICES

HORIZON = 24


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


class RunningNorm(nn.Module):
    def __init__(self, dim: int = OBS_DIM):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("variance", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.int64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.shape[0]:
            var, mean = torch.var_mean(x, dim=0, unbiased=False)
            self._merge(x.shape[0], mean, var)

    def _merge(self, count, mean, var) -> None:
        total = self.count + count
        fraction = count / total.clamp_min(1)
        delta = mean - self.mean
        self.mean.add_(fraction * delta)
        self.variance.lerp_(var + (1 - fraction) * delta.square(), fraction)
        self.count.copy_(total)

    @property
    def std(self) -> torch.Tensor:
        return self.variance.clamp_min(1e-4).sqrt()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean


def _group_moments(x: torch.Tensor, task_id: torch.Tensor, num_tasks: int):
    x, task_id = x.reshape(-1), task_id.reshape(-1).long()
    mask = task_id[:, None] == torch.arange(num_tasks, device=task_id.device)
    counts = mask.sum(dim=0)
    denom = counts.clamp_min(1)
    means = torch.where(mask, x[:, None], 0.0).sum(dim=0) / denom
    centered = x[:, None] - means
    variances = torch.where(mask, centered.square(), 0.0).sum(dim=0) / denom
    return counts, means, variances


class PerTaskRunningNorm(RunningNorm):
    def __init__(self, num_tasks: int = NUM_TASKS):
        super().__init__(num_tasks)
        self.count = self.count.new_zeros(num_tasks)

    @torch.no_grad()
    def update(self, returns: torch.Tensor, task_id: torch.Tensor) -> None:
        self._merge(*_group_moments(returns, task_id, self.mean.numel()))

    def forward(self, x: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        ids = task_id.reshape(x.shape).long()
        return (x - self.mean[ids]) / self.std[ids]

    def unnormalize(self, x: torch.Tensor, task_id: torch.Tensor) -> torch.Tensor:
        ids = task_id.reshape(x.shape).long()
        return x * self.std[ids] + self.mean[ids]


def normalize_task_advantages(
    advantages: torch.Tensor, task_id: torch.Tensor, num_tasks: int = NUM_TASKS
) -> torch.Tensor:
    """Center each task and use the batch standard deviation for sparse groups."""
    counts, means, variances = _group_moments(advantages, task_id, num_tasks)
    ids = task_id.reshape(advantages.shape).long()
    std = torch.where(counts >= 8, variances.sqrt(), advantages.std(unbiased=False))
    return (advantages - means[ids]) / std[ids].clamp_min(1e-8)


def _mlp(obs_dim: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(obs_dim, 512), nn.ELU(),
        nn.Linear(512, 512), nn.ELU(),
        nn.Linear(512, 256), nn.ELU(),
        nn.Linear(256, outputs),
    )


def state_sha(state) -> str:
    """Hash tensor bits and the nested structure of a checkpoint."""
    digest = hashlib.sha256()

    def write(item):
        if isinstance(item, torch.Tensor):
            data = item.detach().cpu().contiguous()
            write(("tensor", str(data.dtype), tuple(data.shape)))
            digest.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            digest.update(f"dict:{len(item)}:".encode())
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                write(key)
                write(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(f"{type(item).__name__}:{len(item)}:".encode())
            for value in item:
                write(value)
        else:
            value = repr(item).encode()
            digest.update(f"{type(item).__name__}:{len(value)}:".encode())
            digest.update(value)

    write(state)
    return digest.hexdigest()


class MultiTaskPPO(nn.Module):
    def __init__(
        self, device="cpu", obs_dim=OBS_DIM, action_dim=ACTION_DIM, num_tasks=NUM_TASKS,
        *, seed=None, learning_rate=3e-4, epochs=5, minibatches=4,
    ):
        super().__init__()
        self.actor = _mlp(obs_dim, action_dim)
        self.critic = _mlp(obs_dim, num_tasks)
        self.log_std = nn.Parameter(torch.full((action_dim,), math.log(0.5)))
        self.actor_obs_norm = RunningNorm(obs_dim)
        self.critic_obs_norm = RunningNorm(obs_dim)
        self.value_norm = PerTaskRunningNorm(num_tasks)
        self.num_tasks = num_tasks
        self.epochs, self.minibatches = epochs, minibatches
        if min(epochs, minibatches) < 1:
            raise ValueError("epochs and minibatches must be positive")
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        self.generator = torch.Generator(device=self.log_std.device)
        self.generator.manual_seed(torch.initial_seed() if seed is None else seed)
        self.iter_num = self.agent_steps = 0

    @property
    def lr(self):
        return self.optimizer.param_groups[0]["lr"]

    def _normalized_value(self, critic_input, task_id):
        heads = self.critic(critic_input)
        ids = task_id.reshape(heads.shape[:-1]).long().unsqueeze(-1)
        return heads.gather(-1, ids).squeeze(-1)

    def value(self, obs, task_id):
        values = self._normalized_value(self.critic_obs_norm(obs), task_id)
        return self.value_norm.unnormalize(values, task_id)

    def distribution(self, actor_input):
        mean = self.actor(actor_input)
        std = self.log_std.clamp(math.log(0.08), 0.0).exp().expand_as(mean)
        return torch.distributions.Normal(mean, std, validate_args=False)

    def act(self, obs):
        return self.actor(self.actor_obs_norm(obs))

    def forward(self, obs, task_id):
        return self.act(obs), self.value(obs, task_id)

    def full_state(self):
        return {
            "model": self.state_dict(), "optimizer": self.optimizer.state_dict(),
            "lr": self.lr, "iter_num": self.iter_num, "agent_steps": self.agent_steps,
            "generator": self.generator.get_state(), "epochs": self.epochs,
            "minibatches": self.minibatches,
        }

    def state_sha(self):
        return state_sha(self.full_state())

    def save_full_checkpoint(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
        try:
            torch.save(self.full_state(), temp)
            temp.chmod(0o644)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    def load_full_checkpoint(self, path):
        self.load_full_state(torch.load(path, map_location="cpu", weights_only=True))

    def load_full_state(self, state):
        self.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.generator.set_state(state["generator"].cpu())
        self.iter_num, self.agent_steps = state["iter_num"], state["agent_steps"]
        self.epochs, self.minibatches = state["epochs"], state["minibatches"]
        if self.state_sha() != state_sha(state):
            raise RuntimeError("PPO checkpoint did not restore bit-exactly")

    @staticmethod
    def _task_ids(obs):
        start, stop = OBS_SLICES["task_onehot"]
        return obs[:, start:stop].argmax(-1)

    @torch.no_grad()
    def _update_return_norm(self, returns, task_id):
        old_std, old_mean = self.value_norm.std, self.value_norm.mean.clone()
        self.value_norm.update(returns, task_id)
        new_std = self.value_norm.std
        # Preserve raw value predictions when the normalized targets move.
        head = self.critic[-1]
        head.weight.mul_((old_std / new_std).unsqueeze(1))
        head.bias.copy_((head.bias * old_std + old_mean - self.value_norm.mean) / new_std)

    @staticmethod
    def _completed_plr_scores(env, td_errors, done_ids_by_step):
        totals, counts = env._plr_td_sum, env._plr_td_count
        finished = []
        for errors, done_ids in zip(td_errors, done_ids_by_step):
            totals.add_(errors)
            counts.add_(1)
            if done_ids is not None:
                finished.append(totals[done_ids] / counts[done_ids])
                totals[done_ids] = 0
                counts[done_ids] = 0
        return torch.cat(finished).cpu().numpy() if finished else totals[:0].cpu().numpy()

    def train_iteration(self, env, obs, horizon=HORIZON, max_agent_steps=None, *, track_plr_scores=False):
        if horizon < 1 or len(obs) < 1:
            raise ValueError("PPO needs a positive horizon and at least one environment")
        width = len(obs)
        capacity = width * horizon
        sample_count = capacity if max_agent_steps is None else min(max_agent_steps, capacity)
        if sample_count < 1:
            raise ValueError("PPO needs at least one interaction")
        horizon = math.ceil(sample_count / width)
        obs_buf, actions, logps, means, stds, values, rewards, dones, task_ids = (
            [] for _ in range(9)
        )
        gamma, gae_lambda = 0.99, 0.95
        episode_env_ids = []
        with torch.no_grad():
            for _ in range(horizon):
                task_id = self._task_ids(obs)
                dist = self.distribution(self.actor_obs_norm(obs))
                noise = torch.randn(
                    dist.mean.shape, device=dist.mean.device, dtype=dist.mean.dtype, generator=self.generator,
                )
                action = dist.mean + dist.stddev * noise
                obs_buf.append(obs.clone())
                values.append(self.value(obs, task_id))
                next_obs, reward, terminated, truncated, extras = env.step(action)
                obs = next_obs["policy"]
                reward = reward.clone()
                timeout = extras.get("timeout_obs")
                if timeout is not None:
                    ids, last_obs, last_task_ids = timeout
                    reward[ids] += gamma * self.value(last_obs, last_task_ids)
                actions.append(action)
                logps.append(dist.log_prob(action).sum(-1))
                means.append(dist.mean)
                stds.append(dist.stddev)
                rewards.append(reward)
                dones.append(terminated | truncated)
                task_ids.append(task_id)
                if track_plr_scores:
                    episode_env_ids.append(extras["episode_env_ids"])

            advantage = torch.empty_like(torch.stack(values))
            if track_plr_scores:
                td_errors = torch.empty_like(advantage)
                value_std = self.value_norm.std.clamp_min(1e-4)
            next_value = self.value(obs, self._task_ids(obs))
            gae = torch.zeros_like(next_value)
            last_count = sample_count - (horizon - 1) * width
            for t in reversed(range(horizon)):
                alive = ~dones[t]
                delta = rewards[t] + gamma * next_value * alive - values[t]
                if track_plr_scores:
                    td_errors[t] = (delta / value_std[task_ids[t]]).abs()
                gae = delta + gamma * gae_lambda * alive * gae
                if t == horizon - 1:
                    gae[last_count:] = 0
                advantage[t] = gae
                next_value = values[t]

            if track_plr_scores:
                plr_scores = self._completed_plr_scores(env, td_errors, episode_env_ids)
            advantage = advantage.flatten()[:sample_count]
            old_value = torch.cat(values)[:sample_count]
            tasks = torch.cat(task_ids)[:sample_count]
            returns = advantage + old_value
            self._update_return_norm(returns, tasks)
            norm_returns = self.value_norm(returns, tasks)
            norm_old = self.value_norm(old_value, tasks)
            advantage = normalize_task_advantages(advantage, tasks, self.num_tasks)
            batch = torch.cat(obs_buf)[:sample_count]
            actor_input = self.actor_obs_norm(batch)
            critic_input = self.critic_obs_norm(batch)

        action, old_logp, old_mean, old_std = (
            torch.cat(buffer)[:sample_count] for buffer in (actions, logps, means, stds)
        )
        stats = []
        for _ in range(self.epochs):
            shuffle = torch.randperm(sample_count, device=batch.device, generator=self.generator)
            for ids in shuffle.tensor_split(min(self.minibatches, sample_count)):
                dist = self.distribution(actor_input[ids])
                with torch.no_grad():
                    old_dist = torch.distributions.Normal(old_mean[ids], old_std[ids], validate_args=False)
                    kl = torch.distributions.kl_divergence(old_dist, dist).sum(-1).mean()
                ratio = (dist.log_prob(action[ids]).sum(-1) - old_logp[ids]).exp()
                adv = advantage[ids]
                policy_loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                pred = self._normalized_value(critic_input[ids], tasks[ids])
                clipped = norm_old[ids] + (pred - norm_old[ids]).clamp(-0.2, 0.2)
                target = norm_returns[ids]
                value_loss = 0.5 * torch.maximum((pred - target).square(), (clipped - target).square()).mean()
                bound_loss = 0.05 * (dist.mean.abs() - 1).clamp_min(0).square().mean()
                loss = policy_loss + value_loss + bound_loss - 0.005 * dist.entropy().sum(-1).mean()
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                self.optimizer.step()
                stats.append(torch.stack((policy_loss.detach(), value_loss.detach(), kl)))

        policy_loss, value_loss, kl = torch.stack(stats).mean(0).tolist()
        if kl > 0.024:
            self.optimizer.param_groups[0]["lr"] = max(5e-5, self.lr / 1.3)
        elif 0 < kl < 0.006:
            self.optimizer.param_groups[0]["lr"] = min(1e-3, self.lr * 1.3)

        self.actor_obs_norm.update(batch)
        self.critic_obs_norm.update(batch)
        self.iter_num += 1
        self.agent_steps += sample_count
        metrics = {
            "iteration": self.iter_num, "agent_steps": self.agent_steps, "samples": sample_count,
            "policy_loss": policy_loss, "value_loss": value_loss, "kl": kl, "lr": self.lr,
            "realized_env_steps_by_task": torch.bincount(tasks, minlength=self.num_tasks).tolist(),
        }
        if track_plr_scores:
            metrics["plr_scores"] = plr_scores
        return obs, metrics
