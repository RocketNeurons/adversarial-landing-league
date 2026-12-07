"""Generalized advantage estimation and the PPO update for a recurrent policy.

Each rollout gives every environment one 128-step sequence. A minibatch is a
set of whole sequences, replayed through the MinGRU from the memory it had at
the start of the rollout (`initial_state`), with episode resets inside the
sequence (`reset_before`). Standard clipped PPO with a clipped value loss, an
entropy bonus, an optional retention term (KL to a frozen anchor on the nominal
lanes) and early stopping when the approximate KL exceeds `target_kl`.
"""
from __future__ import annotations

from typing import Any

import torch

from league.policy import MinGRUPolicy, assert_finite_tensors


def gaussian_gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
                 next_value: torch.Tensor, gamma: float,
                 gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Advantages and returns, shape [agents, horizon]; `dones` cut the bootstrap."""
    agents, horizon = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_advantage = torch.zeros(agents, device=rewards.device)
    for step in reversed(range(horizon)):
        next_values = next_value if step == horizon - 1 else values[:, step + 1]
        nonterminal = 1.0 - dones[:, step]
        delta = rewards[:, step] + gamma * next_values * nonterminal - values[:, step]
        last_advantage = delta + gamma * gae_lambda * nonterminal * last_advantage
        advantages[:, step] = last_advantage
    return advantages, advantages + values


def ppo_update(policy: MinGRUPolicy, optimizer: torch.optim.Optimizer,
               batch: dict[str, torch.Tensor | None], config: dict[str, Any]) -> dict[str, float]:
    """Up to `update_epochs` passes over the rollout; returns the mean losses."""
    observations = batch["observations"]
    actions = batch["actions"]
    old_logprobs = batch["logprobs"]
    old_values = batch["values"]
    advantages = batch["advantages"]
    returns = batch["returns"]
    reset_before = batch["reset_before"]
    initial_state = batch["initial_state"]

    train = config["train"]
    agents, horizon = old_logprobs.shape
    sequences_per_minibatch = max(1, int(train["minibatch_size"]) // horizon)
    update_epochs = int(train.get("update_epochs", 4))
    clip_coef = float(train["clip_coef"])
    value_clip = float(train["vf_clip_coef"])
    value_coef = float(train["vf_coef"])
    entropy_coef = float(train["ent_coef"])
    max_grad_norm = float(train["max_grad_norm"])
    target_kl = float(train.get("target_kl", 0.0))
    retention_coef = float(train.get("retention_kl_coef", 0.0))

    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    stat_names = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
                  "grad_norm", "retention_kl")
    # Accumulated on the device: at most one host sync per minibatch (the KL test).
    totals = torch.zeros(len(stat_names), device=observations.device)
    all_finite = torch.ones((), dtype=torch.bool, device=observations.device)
    updates = 0
    stop = False

    for _ in range(update_epochs):
        permutation = torch.randperm(agents, device=observations.device)
        for start in range(0, agents, sequences_per_minibatch):
            indexes = permutation[start:start + sequences_per_minibatch]
            state = None if initial_state is None else initial_state[:, indexes].detach()
            retention_kl = torch.zeros((), device=observations.device)
            if batch.get("anchor_means") is not None:
                distribution, new_value, _ = policy.forward_sequence(
                    observations[indexes], initial_state=state,
                    reset_before=reset_before[indexes])
                new_logprob = distribution.log_prob(actions[indexes]).sum(-1)
                entropy = distribution.entropy().sum(-1)
                teacher = torch.distributions.Normal(batch["anchor_means"][indexes],
                                                     batch["anchor_std"])
                divergences = torch.distributions.kl_divergence(teacher, distribution).sum(-1)
                mask = batch["anchor_mask"][indexes]
                retention_kl = (divergences * mask).sum() / mask.sum().clamp_min(1)
            else:
                new_logprob, entropy, new_value, _ = policy.evaluate_sequence(
                    observations[indexes], actions[indexes], initial_state=state,
                    reset_before=reset_before[indexes])
            logratio = new_logprob - old_logprobs[indexes]
            ratio = logratio.exp()

            mb_advantage = advantages[indexes]
            clipped_ratio = ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
            policy_loss = torch.maximum(-mb_advantage * ratio, -mb_advantage * clipped_ratio).mean()
            value_delta = new_value - old_values[indexes]
            clipped_value = old_values[indexes] + value_delta.clamp(-value_clip, value_clip)
            value_loss = 0.5 * torch.maximum((new_value - returns[indexes]).square(),
                                             (clipped_value - returns[indexes]).square()).mean()
            entropy_mean = entropy.mean()
            loss = (policy_loss + value_coef * value_loss - entropy_coef * entropy_mean
                    + retention_coef * retention_kl)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            # A non-finite loss or gradient is caught below before any checkpoint is
            # written; the job then fails and restarts from its last good checkpoint.
            finite = torch.isfinite(loss) & torch.isfinite(grad_norm)
            all_finite &= finite
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - logratio).mean()
                clip_fraction = ((ratio - 1.0).abs() > clip_coef).float().mean()
                totals += torch.stack((policy_loss, value_loss, entropy_mean, approx_kl,
                                       clip_fraction, grad_norm, retention_kl)).detach()
            updates += 1
            if target_kl > 0.0:
                kl_value, ok = torch.stack((approx_kl, finite.float())).tolist()
                if not ok:
                    raise FloatingPointError("non-finite PPO loss, keeping the last checkpoint")
                if kl_value > target_kl:
                    stop = True
                    break
        if not bool(all_finite):
            raise FloatingPointError("non-finite PPO loss, keeping the last checkpoint")
        assert_finite_tensors(policy.parameters(), "PPO parameters")
        if stop:
            break

    means = (totals / max(updates, 1)).tolist()
    return dict(zip(stat_names, means))
