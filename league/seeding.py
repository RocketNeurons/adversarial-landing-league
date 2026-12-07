"""Seeds: one per job, used by the simulator's cohorts and by every torch/numpy generator."""
from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

SEEDING_VERSION = "6dof-cohort-v1"


def configure_cohort_seed(config: dict[str, Any], seed: int) -> None:
    """The simulator derives every lane's initial states from this seed (cohort).

    Evaluations use fixed cohorts: two development seeds for decisions and three
    held-out seeds for the reported results (paper Sec. III.F).
    """
    assert 0 <= seed <= 0xFFFFFFFF, "a cohort seed has 32 bits"
    config["env"]["cohort_seed"] = seed
    config["environment_seeding"] = {"version": SEEDING_VERSION, "seed": seed,
                                     "episode_pairing": False}


def set_global_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
