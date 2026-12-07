"""Cohort seeds: one seed fixes every lane's initial states, across threads and resets,
without breaking the severity strata."""
import numpy as np
import pytest
import torch
from pufferlib import _C

from league.layout import Layout
from league.runner import DualPolicyRunner, cpu_tensor
from league.seeding import configure_cohort_seed


def test_seed_config_is_explicit():
    config = {"env": {}}
    configure_cohort_seed(config, 0xFFFFFFFF)
    assert config["env"]["cohort_seed"] == 0xFFFFFFFF
    assert config["environment_seeding"]["seed"] == 0xFFFFFFFF
    for seed in (-1, 2**32):
        with pytest.raises(AssertionError):
            configure_cohort_seed(config, seed)


def test_stale_binary_fails_before_creating_a_seeded_runner(monkeypatch):
    monkeypatch.setattr(_C, "sixdof_cohort_seed_api", 0, raising=False)
    config = {"env": {}, "env_name": "planetary_landing_6dof_adversarial"}
    configure_cohort_seed(config, 354)
    with pytest.raises(AssertionError, match="not patched"):
        DualPolicyRunner(
            config, Layout(68, 19, 82, 25), lander=None, adversary=None, device=torch.device("cpu"),
            train_role="lander", deterministic_frozen=True, zero_adversary=True,
        )


def cohort(small_config, seed, *, threads=1, explicit=True):
    config = small_config(32)
    config["seed"] = seed
    if explicit:
        configure_cohort_seed(config, seed)
    config["vec"]["num_threads"] = threads
    config["env"].update(
        adv_envelope_min=0., adv_envelope_max=1., adv_envelope_bins=4,
        adv_nominal_probability=0., hard_spawn_replay_probability=0.,
    )
    vec = _C.create_vec(config, False)
    obs = cpu_tensor(vec.obs_ptr, (vec.total_agents, vec.obs_size))
    actions = torch.zeros(32, 44)
    try:
        vec.reset()
        initial = obs.clone().numpy()
        trajectory = []
        for _ in range(8):
            vec.cpu_step(actions.data_ptr())
            trajectory.append(obs.clone().numpy())
        vec.reset()
        second_reset = obs.clone().numpy()
        return initial, np.stack(trajectory), second_reset
    finally:
        vec.close()


@pytest.mark.parametrize("seed", [0, 354, 1362, 0xFFFFFFFF])
def test_cohort_reproduces_and_preserves_strata(small_config, seed):
    first = cohort(small_config, seed)
    repeat = cohort(small_config, seed, threads=2)
    for a, b in zip(first, repeat):
        np.testing.assert_array_equal(a, b)
    # Stable lane strata must survive RNG hashing and repeated resets (79 = severity slot).
    for obs in (first[0], first[2]):
        lo = np.arange(32) % 4 / 4
        assert np.all(obs[:, 79] >= lo)
        assert np.all(obs[:, 79] <= lo + .25)


def test_different_cohorts_change_physical_initial_conditions(small_config):
    samples = [cohort(small_config, seed)[0][:, :6] for seed in (354, 1362, 2388, 4140)]
    for i, a in enumerate(samples):
        for b in samples[i + 1:]:
            assert not np.array_equal(a, b)
            assert np.all(np.any(a != b, axis=1))


def test_top_level_seed_reaches_native_without_python_helper(small_config):
    for a, b in zip(cohort(small_config, 354), cohort(small_config, 354, explicit=False)):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(cohort(small_config, 354, explicit=False)[0],
                              cohort(small_config, 1362, explicit=False)[0])
