"""Load and save policies.

Two file formats exist:
  - `<role>_<step>.pt`: written by this trainer. A torch dict with the weights,
    the Adam state, the policy config, the environment name and RNG states, so
    an interrupted job resumes exactly where it stopped.
  - `.bin`: the headerless float32 weights of PufferLib's native trainer (the
    nominal lander pi_0). Recognized by its size; see policy.MinGRUPolicy.
Every lander .pt also gets a `.native.bin` twin, readable by the native trainer.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from league.policy import MinGRUPolicy, assert_finite_tensors

ENVIRONMENT = "planetary_landing_6dof_adversarial"
# The checkpoints of the paper were saved while the environment carried its
# development name; they load unchanged.
EARLIER_NAMES = ("planetary_landing_6dof_adversarial_v31",)


def resolve_path(value: str | None) -> Path | None:
    """A checkpoint argument: a path, or None / 'random' for a freshly initialized policy."""
    if value in (None, "None", "none", "", "random"):
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    assert path.exists(), path
    return path


def load_role_checkpoint(policy: nn.Module, path: Path, role: str,
                         device: torch.device) -> dict[str, Any] | None:
    """Load weights for `role` ('lander' or 'adversary'); return the .pt payload, if any."""
    if role == "lander" and path.stat().st_size in policy.compatible_checkpoint_bytes():
        assert isinstance(policy, MinGRUPolicy)
        policy.load_flat_bin(str(path))
        print(f"Loaded native lander: {path}")
        return None

    payload = torch.load(path, map_location=device, weights_only=False)
    assert isinstance(payload, dict), path
    if "model" in payload:
        assert payload.get("environment") in (None, ENVIRONMENT, *EARLIER_NAMES), path
        assert payload.get("role") in (None, role), f"{path} is not a {role}"
        state_dict = payload["model"]
    else:
        state_dict, payload = payload, None
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    policy.load_state_dict(state_dict, strict=True)
    assert_finite_tensors(policy.parameters(), "loaded checkpoint")
    print(f"Loaded {role}: {path}")
    return payload


def save_checkpoint(run_dir: Path, role: str, policy: nn.Module,
                    optimizer: torch.optim.Optimizer, global_step: int, config: dict[str, Any],
                    partner_checkpoint: Path | None) -> Path:
    """Write `<role>_<step>.pt` atomically (and the .native.bin twin for a lander)."""
    assert_finite_tensors(policy.parameters(), "checkpoint save")
    for state in optimizer.state.values():
        assert_finite_tensors(state.values(), "checkpoint optimizer")
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{role}_{global_step:016d}"
    path = run_dir / f"{stem}.pt"
    payload = {
        "format_version": 1,
        "role": role,
        "global_step": global_step,
        "model": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "policy_config": config[f"{role}_policy"],
        "environment": str(config["env_name"]),
        "partner_checkpoint": None if partner_checkpoint is None else str(partner_checkpoint),
        "cudagraphs": -1,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "recurrent_reset_interval": config["lander_policy"].get("recurrent_reset_interval", 0),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    if role == "lander":
        assert isinstance(policy, MinGRUPolicy)
        native_path = run_dir / f"{stem}.native.bin"
        native_temporary = native_path.with_suffix(native_path.suffix + ".tmp")
        policy.save_flat_bin(str(native_temporary))
        os.replace(native_temporary, native_path)
    return path
