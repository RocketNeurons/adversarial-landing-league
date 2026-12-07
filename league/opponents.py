"""Pools of frozen opponents that share one vectorized rollout.

A training or evaluation job steps thousands of environments at once. Each
environment ("lane") is assigned for the whole job to one opponent category:
    OpponentPool      opponents of a lander: nominal (no disturbance), random
                      disturbance families, or frozen learned adversaries
    FrozenLanderPool  frozen landers, for an adversary trained against several
                      past champions at once
A pool is described by a JSON manifest (written by the campaign controller):

    {"nominal_weight": 0.25, "stochastic_weight": 0.25, "learned_weight": 0.5,
     "stochastic_families": {"structured": 0.75, "combined": 0.25},
     "stochastic_rho": 0.985, "stochastic_sigma": 0.65,
     "checkpoints": [{"path": ".../adversary_0000000500170752.pt", "weight": 1.0}]}

Weights become numbers of lanes (weighted_lane_assignment), and every category
is present in every severity stratum, so a pool covers each opponent at every
severity range in every rollout.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from league.checkpoints import load_role_checkpoint
from league.disturbances import OrnsteinUhlenbeck, StructuredDisturbance
from league.layout import Layout, channel_groups
from league.policy import MinGRUPolicy, freeze, make_policy, mask_recurrent_state


def weighted_lane_assignment(weights: list[float], agents: int, seed: int, device: torch.device,
                             severity_strata: int = 1) -> torch.Tensor:
    """Category index of every lane.

    Each category gets at least one lane per severity stratum, the rest is split
    in proportion to the weights, then shuffled with `seed`.
    """
    assert weights and min(weights) > 0.0, weights
    assert agents >= len(weights) * severity_strata >= 1, "too few lanes for every opponent"
    if severity_strata > 1:
        # The simulator gives lane i the severity stratum i % strata.
        result = torch.empty(agents, dtype=torch.long)
        for stratum in range(severity_strata):
            lane_indexes = torch.arange(stratum, agents, severity_strata)
            result[lane_indexes] = weighted_lane_assignment(
                weights, len(lane_indexes), seed + 7919 * stratum, torch.device("cpu"))
        return result.to(device)

    total = sum(weights)
    remaining = agents - len(weights)
    quotas = [remaining * weight / total for weight in weights]
    extras = [int(math.floor(quota)) for quota in quotas]
    largest_remainders = sorted(range(len(weights)), key=lambda i: quotas[i] - extras[i],
                                reverse=True)
    for index in largest_remainders[:remaining - sum(extras)]:
        extras[index] += 1
    lanes = []
    for category, extra in enumerate(extras):
        lanes.extend([category] * (1 + extra))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    permutation = torch.randperm(agents, generator=generator)
    return torch.tensor(lanes, dtype=torch.long)[permutation].to(device)


def _checkpoint_specs(specs: list) -> list[dict[str, Any]]:
    """Normalize manifest entries to {'path', 'weight', ...} and drop zero weights."""
    normalized = []
    for spec in specs:
        if isinstance(spec, str):
            spec = {"path": spec, "weight": 1.0}
        assert "path" in spec, spec
        if float(spec.get("weight", 1.0)) > 0.0:
            normalized.append(spec)
    return normalized


def _manifest_path(manifest: Path, spec: dict[str, Any]) -> Path:
    raw = Path(str(spec["path"])).expanduser()
    return raw if raw.is_absolute() else (manifest.parent / raw).resolve()


class OpponentPool:
    """The opponents of a lander: nominal lanes, random disturbances and frozen adversaries."""

    def __init__(self, manifest_path: Path, config: dict[str, Any], layout: Layout, agents: int,
                 device: torch.device, seed: int):
        self.path = manifest_path.resolve()
        manifest = json.loads(self.path.read_text())
        self.device = device
        self.agents = agents
        self.layout = layout
        self.rho = float(manifest.get("stochastic_rho", 0.985))
        self.sigma = float(manifest.get("stochastic_sigma", 0.65))
        groups = channel_groups(layout.adversary_actions)
        self.groups = groups

        categories: list[dict[str, Any]] = []
        nominal_weight = float(manifest.get("nominal_weight", 0.0))
        if nominal_weight > 0.0:
            categories.append({"kind": "nominal", "label": "nominal", "weight": nominal_weight})

        family_config = manifest.get("stochastic_families", list(groups))
        if isinstance(family_config, list):
            family_weights = {str(name): 1.0 for name in family_config}
        else:
            family_weights = {str(name): float(value) for name, value in family_config.items()}
        assert set(family_weights) <= set(groups), family_weights
        stochastic_weight = float(manifest.get("stochastic_weight", 0.0))
        family_total = sum(weight for weight in family_weights.values() if weight > 0.0)
        assert family_total > 0.0 or stochastic_weight == 0.0, family_weights
        for family, family_weight in family_weights.items():
            if stochastic_weight > 0.0 and family_weight > 0.0:
                weight = stochastic_weight * family_weight / family_total
                categories.append({"kind": "stochastic", "family": family,
                                   "label": f"stochastic:{family}", "weight": weight})

        specs = _checkpoint_specs(manifest.get("checkpoints", []))
        default = 1.0 if manifest.get("checkpoints") else 0.0
        learned_weight = float(manifest.get("learned_weight", default))
        learned_total = sum(float(spec.get("weight", 1.0)) for spec in specs)
        assert learned_total > 0.0 or learned_weight == 0.0, "learned weight without checkpoints"

        adversary_cfg = config["adversary_policy"]
        self.policies: list[MinGRUPolicy] = []
        self.checkpoint_paths: list[Path] = []
        for spec in specs:
            checkpoint = _manifest_path(self.path, spec)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            spec_cfg = payload.get("policy_config", adversary_cfg)
            for k in ("observation_size", "action_size"):
                assert int(spec_cfg[k]) == int(adversary_cfg[k]), (checkpoint, k)
            policy = make_policy(spec_cfg, device)
            load_role_checkpoint(policy, checkpoint, "adversary", device)
            freeze(policy)
            weight = learned_weight * float(spec.get("weight", 1.0)) / learned_total
            categories.append({"kind": "learned", "policy_index": len(self.policies),
                               "label": str(spec.get("name", checkpoint.stem)),
                               "weight": weight})
            self.policies.append(policy)
            self.checkpoint_paths.append(checkpoint)

        self.categories = [category for category in categories if category["weight"] > 0.0]
        self.severity_strata = int(config["env"].get("adv_envelope_bins", 1))
        self.assignment = weighted_lane_assignment(
            [float(c["weight"]) for c in self.categories], agents, seed, device,
            self.severity_strata)
        self.states = [policy.initial_state(agents, device) for policy in self.policies]
        self.ou = OrnsteinUhlenbeck(agents, layout.adversary_actions, self.rho, self.sigma, device)
        self.structured = None
        if any(c.get("family") == "structured" for c in self.categories):
            env = config["env"]
            self.structured = StructuredDisturbance(
                agents, device, layout.adversary_actions, dt=float(env.get("dt", 0.1)),
                pos_scale=float(env.get("obs_pos_scale", 3000.0)))

    def act(self, observations: torch.Tensor, pending_done: torch.Tensor) -> torch.Tensor:
        """Disturbance commands of every lane for this step (zeros on nominal lanes)."""
        reset = pending_done.bool()
        if reset.any():
            self.ou.reset(reset)
        ou_state = self.ou.step()
        result = torch.zeros(self.agents, self.layout.adversary_actions, device=self.device)
        structured = None
        if self.structured is not None:
            structured = self.structured.act(observations, pending_done)
        with torch.inference_mode():
            for category_id, category in enumerate(self.categories):
                lanes = self.assignment == category_id
                if not lanes.any() or category["kind"] == "nominal":
                    continue
                if category["kind"] == "stochastic" and category["family"] == "structured":
                    result[lanes] = structured[lanes]
                    continue
                if category["kind"] == "stochastic":
                    indexes = self.groups[category["family"]]
                    rows = lanes.nonzero(as_tuple=True)[0][:, None]
                    columns = torch.tensor(indexes, device=self.device)[None, :]
                    result[rows, columns] = ou_state[lanes][:, indexes]
                    if category["family"] in ("thrust", "combined"):
                        result[lanes, 6] = result[lanes, 6].abs()  # a thrust loss is never negative
                    continue
                index = category["policy_index"]
                state = mask_recurrent_state(self.states[index], pending_done)
                action, _, _, next_state = self.policies[index].act(
                    observations[lanes], state[:, lanes], deterministic=True)
                state[:, lanes] = next_state
                self.states[index] = state
                result[lanes] = action
        return result

    def summary(self) -> dict[str, Any]:
        return {
            "manifest": str(self.path),
            "stochastic_rho": self.rho,
            "stochastic_sigma": self.sigma,
            "severity_strata": self.severity_strata,
            "cross_product_covered": True,
            "categories": [{"label": c["label"], "kind": c["kind"],
                            "lanes": int((self.assignment == i).sum())}
                           for i, c in enumerate(self.categories)],
        }


class FrozenLanderPool:
    """Frozen recurrent landers, for an adversary trained against several champions at once."""

    def __init__(self, manifest_path: Path, config: dict[str, Any], layout: Layout, agents: int,
                 device: torch.device, seed: int):
        self.path = manifest_path.resolve()
        self.deterministic = True  # set from --stochastic-frozen by train.main()
        self.layout = layout
        manifest = json.loads(self.path.read_text())
        specs = _checkpoint_specs(manifest["checkpoints"])
        assert specs, f"{self.path} has no lander"

        lander_cfg = config["lander_policy"]
        self.policies: list[MinGRUPolicy] = []
        self.checkpoint_paths: list[Path] = []
        self.labels: list[str] = []
        weights: list[float] = []
        for spec in specs:
            checkpoint = _manifest_path(self.path, spec)
            alignment = int(spec.get("alignment", lander_cfg.get("checkpoint_alignment", 8)))
            policy = MinGRUPolicy(
                int(lander_cfg["observation_size"]), int(lander_cfg["action_size"]),
                int(lander_cfg["hidden_size"]), int(lander_cfg["num_layers"]),
                native_alignment=alignment).to(device)
            load_role_checkpoint(policy, checkpoint, "lander", device)
            freeze(policy)
            self.policies.append(policy)
            self.checkpoint_paths.append(checkpoint)
            self.labels.append(str(spec.get("name", checkpoint.stem)))
            weights.append(float(spec.get("weight", 1.0)))

        strata = int(config["env"].get("adv_envelope_bins", 1))
        self.assignment = weighted_lane_assignment(weights, agents, seed, device, strata)
        self.indexes = [(self.assignment == index).nonzero(as_tuple=True)[0]
                        for index in range(len(self.policies))]
        self.device = device
        self.agents = agents
        self.states: list[torch.Tensor] = []
        self.reset_states()

    def reset_states(self) -> None:
        self.states = [policy.initial_state(len(indexes), self.device)
                       for policy, indexes in zip(self.policies, self.indexes)]

    def act(self, observations: torch.Tensor, pending_done: torch.Tensor):
        actions = torch.zeros(self.agents, self.layout.lander_actions, device=self.device)
        logprobs = torch.zeros(self.agents, device=self.device)
        values = torch.zeros(self.agents, device=self.device)
        with torch.inference_mode():
            for pool_index, (policy, indexes) in enumerate(zip(self.policies, self.indexes)):
                state = mask_recurrent_state(self.states[pool_index], pending_done[indexes])
                action, _, value, state = policy.act(
                    observations[indexes, :self.layout.lander_obs], state,
                    deterministic=self.deterministic)
                self.states[pool_index] = state
                actions[indexes] = action
                values[indexes] = value
        return actions, logprobs, values

    def summary(self) -> dict[str, Any]:
        rows = zip(self.labels, self.checkpoint_paths, self.indexes)
        return {"manifest": str(self.path),
                "checkpoints": [{"label": label, "path": str(path), "lanes": int(len(indexes))}
                                for label, path, indexes in rows]}
