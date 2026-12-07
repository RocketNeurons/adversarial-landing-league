"""The policy network: a small recurrent MinGRU with a Gaussian action head.

Lander and adversaries use the same architecture, only the sizes differ:

    observation -> encoder (linear, no bias) -> 3 MinGRU layers of 128 units
                -> decoder (linear, no bias) -> [action means ... | value]
    action ~ Normal(mean, exp(logstd)), with one learned logstd per action that
    does not depend on the state. The simulator clips every action to [-1, 1].

The layout of the weights is exactly that of PufferLib's native CUDA trainer,
so a lander trained natively (stage 1) loads here, and a policy trained here can
be exported back (save_flat_bin). That is why the class keeps the "native"
alignment logic: the native trainer pads each tensor to a 16-byte boundary.

A MinGRU layer updates its memory h with a gate z and a candidate h~:
    h_t = (1 - z_t) * h_{t-1} + z_t * h~_t,     z = sigmoid(gate),
    h~  = hidden + 0.5 if hidden >= 0 else sigmoid(hidden)
and mixes its output with its input through a learned "highway" projection.
Because the update is linear in h, a whole training sequence is computed with
a parallel scan (forward_sequence) instead of a Python loop over time.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn


def _linear_scan(decay: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
    """Inclusive scan of h_t = decay_t * h_{t-1} + drive_t over dim 1, h_{-1} = 0.

    Hillis-Steele doubling: log2(T) elementwise passes. Uses only products of
    values in [0, 1] and sums, so episode resets (decay = 0) need no division
    or logarithms.
    """
    steps = decay.shape[1]
    offset = 1
    while offset < steps:
        drive = torch.cat(
            (drive[:, :offset], decay[:, offset:] * drive[:, :-offset] + drive[:, offset:]),
            dim=1,
        )
        decay = torch.cat((decay[:, :offset], decay[:, offset:] * decay[:, :-offset]), dim=1)
        offset *= 2
    return drive


class MinGRUPolicy(nn.Module):
    """Recurrent Gaussian policy with the exact weight layout of PufferLib's native trainer.

    Native layout, in this order:
        encoder.weight   (hidden, obs_size)
        decoder.weight   (num_actions + 1, hidden), the last row is the value head
        logstd           (1, num_actions)
        mingru.i.weight  (3 * hidden, hidden), one per layer: hidden, gate, projection
    """

    def __init__(self, obs_size: int, num_actions: int, hidden_size: int, num_layers: int,
                 native_alignment: int = 8):
        super().__init__()
        assert native_alignment in (1, 4, 8), "native_alignment is 1, 4 or 8 floats"
        self.obs_size = obs_size
        self.num_actions = num_actions
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.native_alignment = native_alignment
        self._native_raw_template: np.ndarray | None = None
        self.encoder = nn.Linear(obs_size, hidden_size, bias=False)
        self.decoder = nn.Linear(hidden_size, num_actions + 1, bias=False)
        self.logstd = nn.Parameter(torch.zeros(1, num_actions))
        self.mingru = nn.ModuleList(
            nn.Linear(hidden_size, 3 * hidden_size, bias=False) for _ in range(num_layers))

    # Native weight files
    def expected_float_count(self) -> int:
        count = self.obs_size * self.hidden_size
        count += (self.num_actions + 1) * self.hidden_size
        count += self.num_actions
        count += self.num_layers * 3 * self.hidden_size * self.hidden_size
        return count

    def native_storage_float_count(self) -> int:
        counts = [self.obs_size * self.hidden_size, (self.num_actions + 1) * self.hidden_size,
                  self.num_actions]
        counts.extend(3 * self.hidden_size * self.hidden_size for _ in range(self.num_layers))
        alignment = self.native_alignment
        offset = 0
        for count in counts:
            offset = (offset + alignment - 1) // alignment * alignment
            offset += count
        return offset

    def compatible_checkpoint_bytes(self) -> set[int]:
        """File sizes of the native .bin weights that fit this network."""
        return {self.expected_float_count() * 4, self.native_storage_float_count() * 4}

    def load_flat_bin(self, path: str) -> "MinGRUPolicy":
        """Load a headerless float32 weight file written by the native trainer."""
        flat = np.fromfile(path, dtype=np.float32)
        expected = self.expected_float_count()
        storage = self.native_storage_float_count()
        assert flat.size in (expected, storage), f"{path}: {flat.size} floats, not {expected}"
        # Native tensor starts are 16-byte aligned: 8 float slots for bf16 builds
        # and 4 for --float. Older files wrote only sum(numel) float slots,
        # keeping the internal padding but dropping the tail.
        self._native_raw_template = flat.copy()
        padded = np.pad(flat, (0, storage - flat.size), mode="constant")
        offset = 0

        def take(count, shape):
            nonlocal offset
            alignment = self.native_alignment
            offset = (offset + alignment - 1) // alignment * alignment
            chunk = padded[offset:offset + count].reshape(shape)
            offset += count
            return torch.from_numpy(chunk.copy())

        obs, hidden, actions = self.obs_size, self.hidden_size, self.num_actions
        with torch.no_grad():
            self.encoder.weight.copy_(take(obs * hidden, (hidden, obs)))
            self.decoder.weight.copy_(take((actions + 1) * hidden, (actions + 1, hidden)))
            self.logstd.copy_(take(actions, (1, actions)))
            for layer in self.mingru:
                layer.weight.copy_(take(3 * hidden * hidden, (3 * hidden, hidden)))
        assert offset == storage, (offset, flat.size, self.native_alignment)
        return self

    def flat_native_parameters(self) -> np.ndarray:
        weights = [self.encoder.weight, self.decoder.weight, self.logstd]
        weights += [layer.weight for layer in self.mingru]
        tensors = [w.detach().float().cpu().reshape(-1).numpy() for w in weights]
        raw_size = self.native_storage_float_count()
        raw = np.zeros(raw_size, dtype=np.float32)
        if self._native_raw_template is not None:
            template_size = min(raw_size, self._native_raw_template.size)
            raw[:template_size] = self._native_raw_template[:template_size]
        offset = 0
        for tensor in tensors:
            alignment = self.native_alignment
            offset = (offset + alignment - 1) // alignment * alignment
            raw[offset:offset + tensor.size] = tensor
            offset += tensor.size
        return raw[:raw_size].astype(np.float32, copy=False)

    def save_flat_bin(self, path: str) -> None:
        """Write the weights in the native trainer's file format."""
        self.flat_native_parameters().tofile(path)

    # One step (rollouts)
    def initial_state(self, batch: int, device="cpu") -> torch.Tensor:
        return torch.zeros(self.num_layers, batch, self.hidden_size, device=device)

    def _mingru_step(self, x: torch.Tensor,
                     state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One MinGRU step through every layer, including the highway projection."""
        next_layers = []
        for index, layer in enumerate(self.mingru):
            hidden, gate, projection = layer(x).chunk(3, dim=-1)
            hidden_tilde = torch.where(hidden >= 0, hidden + 0.5, torch.sigmoid(hidden))
            output = torch.lerp(state[index], hidden_tilde, torch.sigmoid(gate))
            next_layers.append(output)
            projection = torch.sigmoid(projection)
            x = projection * output + (1.0 - projection) * x
        return x, torch.stack(next_layers, dim=0)

    def forward_eval(self, obs: torch.Tensor, state: torch.Tensor):
        hidden = self.encoder(obs.float())
        hidden, next_state = self._mingru_step(hidden, state)
        output = self.decoder(hidden)
        head, value = output[..., :-1], output[..., -1]  # action means first, value last
        std = self.logstd.exp().expand_as(head)
        return (head, std), value, next_state

    def act(self, obs: torch.Tensor, state: torch.Tensor, deterministic: bool = False):
        """Return (action, log-probability, value, next memory) for one step."""
        (mean, std), value, next_state = self.forward_eval(obs, state)
        distribution = torch.distributions.Normal(mean, std)
        action = mean if deterministic else distribution.sample()
        logprob = distribution.log_prob(action).sum(dim=-1)
        return action, logprob, value, next_state

    # Whole sequences (PPO update)
    def forward_sequence(self, observations: torch.Tensor,
                         initial_state: torch.Tensor | None = None,
                         reset_before: torch.Tensor | None = None):
        """Evaluate [batch, time, obs] in one pass, honoring episode resets inside the sequence.

        Each layer's gates depend only on that layer's input, so the memory update
        h_t = (1 - z_t) * keep_t * h_{t-1} + z_t * h~_t is linear in h and is
        solved for all time steps with a parallel scan. Matches
        forward_sequence_reference to float32 round-off.
        """
        batch, horizon, _ = observations.shape
        state = initial_state
        if state is None:
            state = self.initial_state(batch, observations.device)
        if reset_before is None:
            keep = torch.ones(batch, horizon, 1, device=observations.device)
        else:
            keep = (~reset_before.bool()).to(torch.float32).unsqueeze(-1)
        x = self.encoder(observations.float())
        final_states = []
        for index, layer in enumerate(self.mingru):
            hidden, gate, projection = layer(x).chunk(3, dim=-1)
            hidden_tilde = torch.where(hidden >= 0, hidden + 0.5, torch.sigmoid(hidden))
            update = torch.sigmoid(gate)
            decay = (1.0 - update) * keep
            drive = update * hidden_tilde
            first = drive[:, :1] + decay[:, :1] * state[index].unsqueeze(1)
            drive = torch.cat((first, drive[:, 1:]), dim=1)
            output = _linear_scan(decay, drive)
            final_states.append(output[:, -1])
            projection = torch.sigmoid(projection)
            x = projection * output + (1.0 - projection) * x
        head = self.decoder(x)
        mean, values = head[..., :-1], head[..., -1]
        std = self.logstd.exp().expand_as(mean)
        return torch.distributions.Normal(mean, std), values, torch.stack(final_states, dim=0)

    def forward_sequence_reference(self, observations: torch.Tensor,
                                   initial_state: torch.Tensor | None = None,
                                   reset_before: torch.Tensor | None = None):
        """Step-by-step version of forward_sequence, used by the tests to check the scan."""
        batch, horizon, _ = observations.shape
        state = initial_state
        if state is None:
            state = self.initial_state(batch, observations.device)
        if reset_before is None:
            reset_before = torch.zeros(batch, horizon, device=observations.device,
                                       dtype=torch.bool)
        means, stds, values = [], [], []
        for step in range(horizon):
            keep = (~reset_before[:, step].bool()).to(observations.dtype)
            state = state * keep.view(1, batch, 1)
            (mean, std), value, state = self.forward_eval(observations[:, step], state)
            means.append(mean)
            stds.append(std)
            values.append(value)
        distribution = torch.distributions.Normal(torch.stack(means, dim=1),
                                                  torch.stack(stds, dim=1))
        return distribution, torch.stack(values, dim=1), state

    def evaluate_sequence(self, observations: torch.Tensor, actions: torch.Tensor,
                          initial_state: torch.Tensor | None = None,
                          reset_before: torch.Tensor | None = None):
        distribution, values, final_state = self.forward_sequence(
            observations, initial_state, reset_before)
        logprob = distribution.log_prob(actions).sum(dim=-1)
        entropy = distribution.entropy().sum(dim=-1)
        return logprob, entropy, values, final_state


def make_policy(spec: dict[str, Any], device: torch.device) -> MinGRUPolicy:
    """Build a policy from a [lander_policy] or [adversary_policy] config section."""
    assert spec.get("architecture", "native_mingru") in ("native_mingru", "mingru"), spec
    args = [int(spec[k]) for k in ("observation_size", "action_size", "hidden_size", "num_layers")]
    alignment = int(spec.get("checkpoint_alignment", 4))
    return MinGRUPolicy(*args, native_alignment=alignment).to(device)


def assert_finite_tensors(values, context: str) -> None:
    if any(isinstance(v, torch.Tensor) and not torch.isfinite(v).all() for v in values):
        raise FloatingPointError(f"non-finite tensor in {context}, keeping the last checkpoint")


def freeze(policy: nn.Module) -> None:
    """Evaluation mode, no gradients: the opponent of the role being trained."""
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)


def activate(policy: nn.Module) -> None:
    """Training mode with gradients: the role being trained."""
    policy.train()
    for parameter in policy.parameters():
        parameter.requires_grad_(True)


def mask_recurrent_state(state: torch.Tensor | None, done: torch.Tensor) -> torch.Tensor | None:
    """Zero the memory of every environment whose episode just ended."""
    if state is None:
        return None
    keep = (1.0 - done.float()).view(1, done.shape[0], 1)
    return state * keep


def clone_state(state: torch.Tensor | None) -> torch.Tensor | None:
    return None if state is None else state.detach().clone()


def deterministic_repeatability_check(policy: MinGRUPolicy, observation_size: int,
                                      batch: int, device: torch.device) -> None:
    """A frozen opponent must give the same output twice for the same input."""
    generator = torch.Generator(device=device)
    generator.manual_seed(12345)
    observations = torch.randn(batch, observation_size, generator=generator, device=device)
    state = policy.initial_state(batch, device)
    state_a, state_b = clone_state(state), clone_state(state)
    with torch.inference_mode():
        action_a, _, value_a, next_a = policy.act(observations, state_a, deterministic=True)
        action_b, _, value_b, next_b = policy.act(observations, state_b, deterministic=True)
    assert torch.equal(action_a, action_b) and torch.equal(value_a, value_b), "not repeatable"
    assert torch.equal(next_a, next_b), "recurrent state transition is not repeatable"
