"""Step the C simulator with a lander and an adversary, and collect PPO rollouts.

`pufferlib._C.create_vec(config)` builds thousands of simulator instances in C
and returns a handle whose observation, reward and done arrays live in shared
memory. This module wraps those arrays as torch tensors without copying, asks
both policies for actions, concatenates them into the 44-value action vector
and calls the C step. One process trains exactly one role (the "active" role);
the other role is frozen and runs under torch.inference_mode().

Memory contract of the recurrent policies (paper Sec. III.B):
  - the lander's memory is cleared every `recurrent_reset_interval` steps
    (128 = one rollout), in training and in evaluation alike;
  - an adversary keeps its memory until its episode ends (interval 0).
"""
from __future__ import annotations

import ctypes
import hashlib
import math
from typing import Any

import torch

from pufferlib import _C

from league.layout import Layout
from league.opponents import FrozenLanderPool, OpponentPool
from league.policy import MinGRUPolicy, assert_finite_tensors, clone_state, mask_recurrent_state
from league.ppo import gaussian_gae


class _CudaPointer:
    """Expose a raw device pointer to torch through __cuda_array_interface__."""

    def __init__(self, pointer: int, shape: tuple[int, ...], typestr: str):
        self.__cuda_array_interface__ = {"data": (pointer, False), "shape": shape,
                                         "typestr": typestr, "version": 2}


def cpu_tensor(pointer: int, shape: tuple[int, ...]) -> torch.Tensor:
    """A float32 torch view of a C array in host memory (no copy)."""
    count = math.prod(shape)
    array = (ctypes.c_float * count).from_address(pointer)
    return torch.frombuffer(array, dtype=torch.float32).reshape(shape)


class DualPolicyRunner:
    def __init__(
        self,
        config: dict[str, Any],
        layout: Layout,
        lander: MinGRUPolicy,
        adversary: MinGRUPolicy | None,
        device: torch.device,
        train_role: str,
        deterministic_frozen: bool,
        zero_adversary: bool,
        opponent_pool: OpponentPool | None = None,
        lander_pool: FrozenLanderPool | None = None,
        recurrent_reset_interval: int = 0,
        adversary_reset_interval: int | None = None,
        stochastic_lander_eval: bool = False,
    ):
        self.config = config
        self.layout = layout
        self.device = device
        self.train_role = train_role
        self.deterministic_frozen = deterministic_frozen
        self.zero_adversary = zero_adversary
        self.opponent_pool = opponent_pool
        self.lander_pool = lander_pool
        self.recurrent_reset_interval = int(recurrent_reset_interval)
        self.adversary_reset_interval = self.recurrent_reset_interval
        if adversary_reset_interval is not None:
            self.adversary_reset_interval = int(adversary_reset_interval)
        self.stochastic_lander_eval = bool(stochastic_lander_eval)
        assert self.recurrent_reset_interval >= 0 and self.adversary_reset_interval >= 0
        self.lander = lander
        self.adversary = adversary
        assert opponent_pool is None or train_role == "lander"
        assert lander_pool is None or train_role == "adversary"
        assert getattr(_C, "sixdof_cohort_seed_api", 0) >= 1, "PufferLib is not patched"

        self.vec = vec = _C.create_vec(config, _C.gpu)
        assert vec.obs_size == layout.adversary_obs, (vec.obs_size, layout)
        assert vec.num_atns == layout.total_actions, (vec.num_atns, layout)
        self.agents = agents = vec.total_agents
        if vec.gpu:
            self.vector_observations = torch.as_tensor(
                _CudaPointer(vec.gpu_obs_ptr, (agents, vec.obs_size), "<f4"))
            self.vector_rewards = torch.as_tensor(
                _CudaPointer(vec.gpu_rewards_ptr, (agents,), "<f4"))
            self.vector_dones = torch.as_tensor(
                _CudaPointer(vec.gpu_terminals_ptr, (agents,), "<f4"))
        else:
            self.vector_observations = cpu_tensor(vec.obs_ptr, (agents, vec.obs_size))
            self.vector_rewards = cpu_tensor(vec.rewards_ptr, (agents,))
            self.vector_dones = cpu_tensor(vec.terminals_ptr, (agents,))

        self.vec.reset()
        # Two jobs with the same seed see the same initial states; this hash proves it.
        self.initial_observation_sha256 = hashlib.sha256(
            self.vector_observations.detach().cpu().numpy().tobytes()).hexdigest()
        self.lander_state = None
        if lander_pool is None:
            self.lander_state = lander.initial_state(self.agents, device)
        self.adversary_state = None
        if adversary is not None:
            self.adversary_state = adversary.initial_state(self.agents, device)
        self.pending_done = torch.zeros(self.agents, device=device)
        self.previous_adversary_action = torch.zeros(self.agents, layout.adversary_actions,
                                                     device=device)
        self.global_step = 0
        self.evaluation_step_count = 0
        self.anchor = None  # frozen copy of the lander for the retention KL term (train.py)
        self.anchor_state = None
        adversarial = config.get("adversarial", {})
        # The last observation slot carries the outcome of the episode that just
        # ended (+1 landed, -1 failed). It feeds the adversary's reward and is
        # zeroed before any policy sees it.
        self.outcome_index = None
        if int(adversarial.get("outcome_observation", 0)):
            self.outcome_index = self.vec.obs_size - 1
        self.adversary_dense_weight = float(adversarial.get("adversary_dense_weight", 1.0))
        # PufferLib's native trainer clamps rewards to [-1, 1]; a natively trained
        # lander's critic predicts clipped returns, so fine-tuning (and the
        # adversary's -lander_reward) must see the same clipped reward.
        self.reward_clamp = float(config["train"].get("reward_clamp", 0.0))
        self.adversary_failure_bonus = float(adversarial.get("adversary_failure_bonus", 0.0))
        assert self.outcome_index is not None or not self.adversary_failure_bonus

    # Memory and stepping
    def reset_recurrent_states(self, lander: bool = True, adversary: bool = True) -> None:
        """Clear policy memory at a rollout boundary (the native PPO contract)."""
        if lander:
            if self.lander_pool is not None:
                self.lander_pool.reset_states()
                self.lander_state = None
            else:
                self.lander_state = self.lander.initial_state(self.agents, self.device)
        if adversary:
            self.adversary_state = None
            if self.adversary is not None:
                self.adversary_state = self.adversary.initial_state(self.agents, self.device)
            if self.opponent_pool is not None:
                self.opponent_pool.states = [p.initial_state(self.agents, self.device)
                                             for p in self.opponent_pool.policies]

    def _observations_on_device(self) -> torch.Tensor:
        if self.outcome_index is None:
            return self.vector_observations.to(self.device)
        observations = self.vector_observations.to(self.device, copy=True)
        observations[:, self.outcome_index] = 0.0
        return observations

    def last_outcomes(self) -> torch.Tensor:
        """+1 landed / -1 failed for lanes whose episode just ended, else 0."""
        return self.vector_observations[:, self.outcome_index].to(self.device).clone()

    def _step_environment(self, actions: torch.Tensor) -> None:
        assert_finite_tensors([actions], "policy actions")
        actions = actions.float().contiguous()
        if self.vec.gpu:
            if actions.device.type != "cuda":
                actions = actions.cuda()
            self.vec.gpu_step(actions.data_ptr())
            torch.cuda.synchronize()
        else:
            actions = actions.detach().cpu().contiguous()
            self.vec.cpu_step(actions.data_ptr())

    def _policy_actions(self, observations: torch.Tensor, deterministic_all: bool = False,
                        sample_lander: bool = False):
        """Actions, log-probabilities and values of both players for one step."""
        self.lander_state = mask_recurrent_state(self.lander_state, self.pending_done)
        self.adversary_state = mask_recurrent_state(self.adversary_state, self.pending_done)
        # The lander's on-off RCS valves fire on the sign of a Gaussian sample,
        # so sampling is part of how it flies, in evaluation too.
        frozen_deterministic = self.deterministic_frozen
        lander_deterministic = not sample_lander and (
            deterministic_all or (self.train_role != "lander" and frozen_deterministic))
        adversary_deterministic = deterministic_all or (
            self.train_role != "adversary" and frozen_deterministic)

        if self.lander_pool is not None:
            lander_action, lander_logprob, lander_value = self.lander_pool.act(
                observations, self.pending_done)
        else:
            context = torch.inference_mode
            if self.train_role == "lander" and not deterministic_all:
                context = torch.no_grad
            with context():
                lander_action, lander_logprob, lander_value, self.lander_state = self.lander.act(
                    observations[:, :self.layout.lander_obs], self.lander_state,
                    deterministic=lander_deterministic)

        if self.opponent_pool is not None:
            adversary_action = self.opponent_pool.act(observations, self.pending_done)
            adversary_logprob = torch.zeros(self.agents, device=self.device)
            adversary_value = torch.zeros(self.agents, device=self.device)
        elif self.zero_adversary:
            adversary_action = torch.zeros(self.agents, self.layout.adversary_actions,
                                           device=self.device)
            adversary_logprob = torch.zeros(self.agents, device=self.device)
            adversary_value = torch.zeros(self.agents, device=self.device)
        else:
            context = torch.inference_mode
            if self.train_role == "adversary" and not deterministic_all:
                context = torch.no_grad
            with context():
                (adversary_action, adversary_logprob, adversary_value,
                 self.adversary_state) = self.adversary.act(
                    observations, self.adversary_state, deterministic=adversary_deterministic)
        return (lander_action, lander_logprob, lander_value,
                adversary_action, adversary_logprob, adversary_value)

    # Training rollouts
    def collect(self, horizon: int) -> dict[str, torch.Tensor | None]:
        """One rollout of `horizon` steps in every environment, with GAE for the active role."""
        layout = self.layout
        for interval in (self.recurrent_reset_interval, self.adversary_reset_interval):
            assert interval in (0, horizon), f"memory reset every {interval}, rollout {horizon}"
        if self.recurrent_reset_interval or self.adversary_reset_interval:
            self.reset_recurrent_states(lander=bool(self.recurrent_reset_interval),
                                        adversary=bool(self.adversary_reset_interval))

        lander_role = self.train_role == "lander"
        role_obs = layout.lander_obs if lander_role else layout.adversary_obs
        role_actions = layout.lander_actions if lander_role else layout.adversary_actions
        observations = torch.zeros(self.agents, horizon, role_obs, device=self.device)
        actions = torch.zeros(self.agents, horizon, role_actions, device=self.device)
        logprobs = torch.zeros(self.agents, horizon, device=self.device)
        values = torch.zeros(self.agents, horizon, device=self.device)
        rewards = torch.zeros(self.agents, horizon, device=self.device)
        dones = torch.zeros(self.agents, horizon, device=self.device)
        reset_before = torch.zeros(self.agents, horizon, device=self.device, dtype=torch.bool)
        anchor_means = anchor_mask = None
        if self.anchor is not None:
            anchor_means = torch.zeros_like(actions)
            anchor_mask = torch.zeros(self.agents, horizon, device=self.device, dtype=torch.bool)
            if self.recurrent_reset_interval:
                self.anchor_state = self.anchor.initial_state(self.agents, self.device)

        # The initial state is taken after any reset caused by the last step of the previous
        # rollout.
        state = self.lander_state if lander_role else self.adversary_state
        initial_state = clone_state(mask_recurrent_state(state, self.pending_done))
        effort_coef = float(self.config["adversarial"]["adversary_effort_coef"])
        delta_coef = float(self.config["adversarial"]["adversary_delta_coef"])

        for step in range(horizon):
            reset_before[:, step] = self.pending_done.bool()
            current_obs = self._observations_on_device()
            if self.anchor is not None:
                # Retention: the frozen anchor's actions on the nominal lanes of this rollout.
                self.anchor_state = mask_recurrent_state(self.anchor_state, self.pending_done)
                with torch.inference_mode():
                    mean, _, _, self.anchor_state = self.anchor.act(
                        current_obs[:, :layout.lander_obs], self.anchor_state, deterministic=True)
                anchor_means[:, step] = mean
                if self.opponent_pool is not None:
                    pool = self.opponent_pool
                    for category_id, category in enumerate(pool.categories):
                        if category["kind"] == "nominal":
                            anchor_mask[:, step] |= pool.assignment == category_id
                elif self.zero_adversary:
                    anchor_mask[:, step] = True
            (lander_action, lander_logprob, lander_value, adversary_action, adversary_logprob,
             adversary_value) = self._policy_actions(current_obs)

            if lander_role:
                observations[:, step] = current_obs[:, :layout.lander_obs]
                actions[:, step] = lander_action
                logprobs[:, step] = lander_logprob
                values[:, step] = lander_value
            else:
                observations[:, step] = current_obs
                actions[:, step] = adversary_action
                logprobs[:, step] = adversary_logprob
                values[:, step] = adversary_value

            self._step_environment(torch.cat((lander_action, adversary_action), dim=-1))
            lander_reward = self.vector_rewards.to(self.device).clone()
            if self.reward_clamp > 0:
                lander_reward = lander_reward.clamp(-self.reward_clamp, self.reward_clamp)
            done = self.vector_dones.to(self.device).clone().float()

            if lander_role:
                role_reward = lander_reward
            else:
                # Zero-sum in intent: the adversary earns minus the lander's reward,
                # pays for jerky commands, and earns a bonus when the lander fails.
                applied = adversary_action.clamp(-1.0, 1.0)
                effort = applied.square().mean(dim=-1)
                delta = (applied - self.previous_adversary_action).square().mean(dim=-1)
                role_reward = (-self.adversary_dense_weight * lander_reward - effort_coef * effort
                               - delta_coef * delta)
                if self.adversary_failure_bonus:
                    role_reward = role_reward - self.adversary_failure_bonus * self.last_outcomes()
                self.previous_adversary_action = torch.where(
                    done[:, None].bool(), torch.zeros_like(applied), applied)

            rewards[:, step] = role_reward
            dones[:, step] = done
            self.pending_done = done
            self.global_step += self.agents

        # Bootstrap value of the state after the rollout, without touching the live memory.
        next_obs = self._observations_on_device()
        if lander_role:
            policy, interval, state = self.lander, self.recurrent_reset_interval, self.lander_state
            next_obs = next_obs[:, :layout.lander_obs]
        else:
            policy, interval = self.adversary, self.adversary_reset_interval
            state = self.adversary_state
        if interval:
            bootstrap_state = policy.initial_state(self.agents, self.device)
        else:
            bootstrap_state = mask_recurrent_state(clone_state(state), self.pending_done)
        with torch.inference_mode():
            _, _, next_value, _ = policy.act(next_obs, bootstrap_state, deterministic=True)

        train = self.config["train"]
        advantages, returns = gaussian_gae(rewards, values, dones, next_value,
                                           float(train["gamma"]), float(train["gae_lambda"]))
        anchor_std = None
        if self.anchor is not None:
            anchor_std = self.anchor.logstd.detach().exp().clone()
        return {
            "observations": observations, "actions": actions, "logprobs": logprobs,
            "values": values, "rewards": rewards, "dones": dones, "reset_before": reset_before,
            "initial_state": initial_state, "advantages": advantages, "returns": returns,
            "anchor_means": anchor_means, "anchor_mask": anchor_mask, "anchor_std": anchor_std,
        }

    # Evaluation
    def evaluation_step(self):
        """One step with frozen policies: the lander sampled if stochastic_lander_eval,
        the adversary deterministic."""
        k = self.evaluation_step_count
        lander_interval, adversary_interval = (self.recurrent_reset_interval,
                                               self.adversary_reset_interval)
        reset_lander = bool(lander_interval) and k % lander_interval == 0
        reset_adversary = bool(adversary_interval) and k % adversary_interval == 0
        if reset_lander or reset_adversary:
            self.reset_recurrent_states(lander=reset_lander, adversary=reset_adversary)
        observations = self._observations_on_device()
        lander_action, _, _, adversary_action, _, _ = self._policy_actions(
            observations, deterministic_all=True, sample_lander=self.stochastic_lander_eval)
        self._step_environment(torch.cat((lander_action, adversary_action), -1))
        reward = self.vector_rewards.to(self.device).clone()
        done = self.vector_dones.to(self.device).clone().float()
        self.pending_done = done
        self.evaluation_step_count += 1
        return reward, done

    def close(self) -> None:
        self.vector_observations = None
        self.vector_rewards = None
        self.vector_dones = None
        self.vec.close()
