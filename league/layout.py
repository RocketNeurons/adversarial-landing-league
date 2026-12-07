"""Sizes of the vectors the simulator shares between the two players.

The adversarial build of the simulator exposes, for every environment, one
observation vector and one action vector that hold both players:

    observation  [ lander part (68) | adversary-only part (14) ]       82 floats
    action       [ lander commands (19) | disturbance commands (25) ]  44 floats

The lander sees only the first 68 observation values; the adversary sees all 82.
The trainer cuts the vectors with the sizes below, which come from the
[lander_policy] and [adversary_policy] sections of the experiment config.

Disturbance commands, in the order of the adversary's action vector:
    0-2   external force, pad frame       3-5   body torque
    6     main-engine thrust loss         7-8   misalignment, pitch and yaw
    9-24  one outage score per RCS thruster
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FORCE = (0, 1, 2)
TORQUE = (3, 4, 5)
THRUST = (6,)
MISALIGNMENT = (7, 8)
RCS_UNITS = 16


@dataclass(frozen=True)
class Layout:
    lander_obs: int
    lander_actions: int
    adversary_obs: int
    adversary_actions: int

    @property
    def total_actions(self) -> int:
        return self.lander_actions + self.adversary_actions

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Layout":
        layout = cls(
            int(config["lander_policy"]["observation_size"]),
            int(config["lander_policy"]["action_size"]),
            int(config["adversary_policy"]["observation_size"]),
            int(config["adversary_policy"]["action_size"]),
        )
        # The adversary sees the lander's observation plus 13 values about its
        # own channels (12 without RCS channels), plus the outcome slot when the
        # build exports it.
        outcome = int(config.get("adversarial", {}).get("outcome_observation", 0))
        privileged = 13 if layout.adversary_actions > 9 else 12
        assert layout.adversary_obs == layout.lander_obs + privileged + bool(outcome), layout
        return layout


def channel_groups(adversary_actions: int) -> dict[str, tuple[int, ...]]:
    """Disturbance channels that each random-disturbance family drives.

    'structured' and 'combined' drive every channel: the first with the
    structured laws of disturbances.StructuredDisturbance, the second with the
    Ornstein-Uhlenbeck process. The order of the keys matters: it is the default
    order of the pool categories, and so of the lane assignment.
    """
    groups = {
        "force": FORCE,
        "torque": TORQUE,
        "thrust": THRUST,
        "misalignment": MISALIGNMENT,
        "combined": tuple(range(adversary_actions)),
        "structured": tuple(range(adversary_actions)),
    }
    if adversary_actions > 9:
        groups["rcs"] = tuple(range(9, adversary_actions))
    return groups
