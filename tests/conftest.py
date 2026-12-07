"""Shared fixture: the adversarial experiment config, shrunk to a few environments on one thread."""
from pathlib import Path

import pytest
from pufferlib import _C

from league.config import load_config
from league.jobs import ENV_NAME

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def small_config():
    """Factory of fresh configs/env_adversarial.ini configs with `agents` environments.

    Tests that use it step the compiled simulator, so they skip unless PufferLib
    holds the float build of the adversarial environment (make build-cpu).
    """
    if getattr(_C, "env_name", None) != ENV_NAME or _C.precision_bytes != 4:
        pytest.skip(f"requires the float build of {ENV_NAME} (make build-cpu)")

    def make(agents=8):
        config = load_config(ROOT / "configs" / "env_adversarial.ini")
        config["vec"].update(total_agents=agents, num_threads=1, num_buffers=1)
        return config
    return make
