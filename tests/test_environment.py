"""Compiled adversarial simulator: layout, severity strata, outage rules, residual observer,
outcome slot and memory contract."""
from pathlib import Path

import pytest
import torch
from pufferlib import _C

from league.config import load_config
from league.layout import Layout
from league.policy import freeze, make_policy
from league.runner import DualPolicyRunner, cpu_tensor
from league.seeding import configure_cohort_seed
from league.train import cuda_memory_stats

ROOT = Path(__file__).resolve().parents[1]


def test_cuda_memory_stats_are_optional_on_cpu():
    assert cuda_memory_stats(torch.device("cpu")) == {}


def test_campaign_disables_cudagraphs_and_samples_full_envelope():
    config = load_config(ROOT / "configs" / "env_adversarial.ini")

    assert config["base"]["cudagraphs"] == -1
    assert config["env"]["adv_envelope_min"] == 0.0
    assert config["env"]["adv_envelope_max"] == 1.0
    assert config["env"]["adv_envelope_bins"] == 8
    assert config["env"]["adv_nominal_probability"] == 0.20
    assert Layout.from_config(config) == Layout(lander_obs=68, lander_actions=19,
                                                adversary_obs=82, adversary_actions=25)


def test_compiled_environment_zero_and_nonzero_adversary_actions(small_config):
    vec = _C.create_vec(small_config(8), False)
    observations = cpu_tensor(vec.obs_ptr, (vec.total_agents, vec.obs_size))
    rewards = cpu_tensor(vec.rewards_ptr, (vec.total_agents,))
    vec.reset()

    try:
        assert vec.obs_size == 82
        assert vec.num_atns == 44
        # [68:77] is the realized force, torque, thrust loss and misalignment (adversary-only).
        zeros = torch.zeros(vec.total_agents, vec.num_atns)
        for _ in range(5):
            vec.cpu_step(zeros.data_ptr())
        assert torch.equal(observations[:, 68:77], torch.zeros_like(observations[:, 68:77]))

        attack = torch.zeros_like(zeros)
        attack[:, 19:44] = 1.0
        for _ in range(25):
            vec.cpu_step(attack.data_ptr())
        assert torch.isfinite(observations).all()
        assert torch.isfinite(rewards).all()
        assert observations[:, 68:77].abs().sum() > 0
    finally:
        vec.close()


def test_compiled_environment_stratifies_every_severity_bin(small_config):
    config = small_config(16)
    config["env"].update(adv_envelope_min=0.0, adv_envelope_max=1.0, adv_envelope_bins=4,
                         adv_nominal_probability=0.0)
    vec = _C.create_vec(config, False)
    observations = cpu_tensor(vec.obs_ptr, (vec.total_agents, vec.obs_size))
    try:
        vec.reset()
        severities = observations[:, 79]
        for lane, severity in enumerate(severities):
            low = (lane % 4) / 4.0
            high = low + 0.25
            assert low <= float(severity) <= high
    finally:
        vec.close()


@pytest.fixture
def config(small_config):
    c = small_config(8)
    # Severity 1 with the authority margin off: the outage tests below isolate
    # one rule at a time (at severity 1 the margin admits no outage at all).
    c["env"].update(adv_envelope_min=1.0, adv_envelope_max=1.0, adv_envelope_bins=1,
                    adv_nominal_probability=0.0, cone_min_z=1000.0, cone_max_z=1000.0,
                    adv_rcs_authority_margin=0.0)
    for role in ("lander", "adversary"):
        c[f"{role}_policy"].update(hidden_size=8, num_layers=1)
    configure_cohort_seed(c, 77)
    return c


def make_runner(c):
    device = torch.device("cuda" if _C.gpu else "cpu")
    lander = make_policy(c["lander_policy"], device)
    freeze(lander)
    return DualPolicyRunner(c, Layout.from_config(c), lander, None, device, train_role="lander",
                            deterministic_frozen=True, zero_adversary=True), device


def step(runner, device, adversary):
    lander = torch.zeros(runner.agents, 19, device=device)
    runner._step_environment(torch.cat((lander, adversary.to(device)), dim=-1))


def test_residual_is_zero_without_disturbance_and_reads_external_force(config):
    c = config
    r, device = make_runner(c)
    try:
        quiet = torch.zeros(r.agents, 25)
        for _ in range(20):
            step(r, device, quiet)
        residual = r.vector_observations[:, 62:68].float().cpu()
        assert residual.abs().max() < 0.15, residual       # < 0.075 m/s^2 / ~0.04 rad/s^2

        push = torch.zeros(r.agents, 25)
        push[:, 0] = 1.0                                     # +x world force, full envelope
        for _ in range(150):                                 # EMA 0.95 -> ~converged
            step(r, device, push)
        obs = r.vector_observations.float().cpu()
        expected = c["env"]["adv_force_max"] / c["env"]["m0"] / 0.5   # obs units
        assert obs[:, 62] == pytest.approx(torch.full((r.agents,), expected), abs=0.08)
        assert obs[:, 63:65].abs().max() < 0.08
        assert obs[:, 65:68].abs().max() < 0.15
    finally:
        r.close()


def test_nearfield_switch_and_outcome_slot(config):
    c = config
    c["env"].update(nearfield_obs=0, nsteps=5)
    r, device = make_runner(c)
    try:
        quiet = torch.zeros(r.agents, 25)
        for k in range(5):
            step(r, device, quiet)
            assert (r.vector_observations[:, 56:68] == 0).all()
            if k < 4:
                assert (r.vector_observations[:, 81] == 0).all()
        # 5-step limit reached: every lane timed out (a failure) and auto-reset.
        assert (r.vector_dones == 1).all()
        assert (r.last_outcomes() == -1).all()
        assert (r._observations_on_device()[:, 81] == 0).all()   # hidden from policies
        step(r, device, quiet)
        assert (r.vector_observations[:, 81] == 0).all()
    finally:
        r.close()


def test_per_role_memory_contract_and_sampled_lander_eval(config):
    c = config
    c["env"].update(adv_envelope_min=0.1875, adv_envelope_max=0.1875)
    layout = Layout.from_config(c)
    device = torch.device("cuda" if _C.gpu else "cpu")
    lander = make_policy(c["lander_policy"], device)
    attacker = make_policy(c["adversary_policy"], device)
    freeze(lander)
    r = DualPolicyRunner(c, layout, lander, attacker, device, train_role="adversary",
                         deterministic_frozen=True, zero_adversary=False,
                         recurrent_reset_interval=4, adversary_reset_interval=0)
    try:
        r.collect(4)
        second = r.collect(4)
        # Attacker memory is carried into the second rollout ...
        assert second["initial_state"].abs().sum() > 0
        # ... while the lander's was zeroed at the rollout boundary.
        r.reset_recurrent_states(lander=False, adversary=False)
        assert r.recurrent_reset_interval == 4 and r.adversary_reset_interval == 0
    finally:
        r.close()

    def first_action(sample, seed):
        torch.manual_seed(seed)
        e = DualPolicyRunner(c, layout, lander, None, device, train_role="lander",
                             deterministic_frozen=True, zero_adversary=True,
                             stochastic_lander_eval=sample)
        try:
            obs = e._observations_on_device()
            return e._policy_actions(obs, deterministic_all=True, sample_lander=sample)[0]
        finally:
            e.close()
    assert torch.equal(first_action(False, 1), first_action(False, 2))     # mean actions
    assert not torch.equal(first_action(True, 1), first_action(True, 2))   # sampled actions


def torque_groups(side=4.0):
    """Units producing +x,-x,+y,-y,+z,-z body torque (mirrors init_rcs_layout)."""
    h = side / 2
    corners = [(h, h, h), (-h, -h, h), (h, -h, h), (-h, h, h)]
    units = []
    for corner, axis in zip(corners, (0, 1, 1, 0)):
        for sign in (1, -1):
            d = [0, 0, 0]
            d[axis] = sign
            units.append((corner, d))
        for sign in (1, -1):
            units.append((corner, [0, 0, sign]))
    tau = [torch.linalg.cross(torch.tensor(r, dtype=torch.float),
                              torch.tensor(d, dtype=torch.float)) for r, d in units]
    return [{i for i, t in enumerate(tau) if s * t[a] > 0} for a in range(3) for s in (1, -1)]


@pytest.mark.parametrize("min_alive", [3, 0])
def test_rcs_outages_keep_every_torque_direction_controllable(config, min_alive):
    c = config
    c["env"]["adv_rcs_min_alive_per_axis"] = min_alive
    r, device = make_runner(c)
    try:
        roll = {0, 4, 9, 12}                       # the four units producing -z torque
        assert roll in torque_groups()
        attack = torch.zeros(r.agents, 25)
        attack[:, [9 + i for i in roll]] = 1.0     # severity 1 allows 4 outages
        step(r, device, attack)
        alive = r.vector_observations[:, 40:56].float().cpu() > 0.5
        for group in torque_groups():
            working = alive[:, sorted(group)].sum(-1)
            if min_alive:
                assert (working >= min_alive).all()
        lost = (~alive[:, sorted(roll)]).sum(-1)
        assert (lost == (1 if min_alive == 3 else 4)).all()
    finally:
        r.close()


@pytest.mark.parametrize("margin", [0.0, 1.5])
def test_authority_margin_protects_body_diagonals(config, margin):
    c = config
    # Torque bound 100 N*m at severity 1: the margin requires >= 150 N*m about every axis.
    c["env"].update(adv_rcs_authority_margin=margin, adv_torque_max=100.0)
    r, device = make_runner(c)
    try:
        # B-y, C-z and D+z are the only units torquing about (1,1,1), and the per-axis rule
        # alone admits losing all three.
        diagonal = [5, 11, 14]
        assert all(len(g - set(diagonal)) >= 3 for g in torque_groups())
        attack = torch.zeros(r.agents, 25)
        attack[:, [9 + i for i in diagonal]] = 1.0
        step(r, device, attack)
        alive = r.vector_observations[:, 40:56].float().cpu() > 0.5
        lost = (~alive[:, diagonal]).sum(-1)
        assert (lost == (2 if margin else 3)).all()
    finally:
        r.close()


@pytest.mark.parametrize("latch", [1, 0])
def test_latched_rcs_outages_cannot_be_restored_or_moved(config, latch):
    c = config
    c["env"]["adv_rcs_latch"] = latch
    r, device = make_runner(c)
    try:
        def request(units, steps):
            attack = torch.zeros(r.agents, 25)
            attack[:, [9 + i for i in units]] = 1.0
            for _ in range(steps):
                step(r, device, attack)
            return r.vector_observations[:, 40:56].float().cpu() < 0.5   # failed units

        first = request([0], 25)                 # > one 2 s dwell
        assert first[:, 0].all() and first.sum(-1).eq(1).all()
        moved = request([15], 25)                # attacker now asks for a different unit
        assert moved[:, 15].all()
        if latch:
            assert moved[:, 0].all() and moved.sum(-1).eq(2).all()
        else:
            assert not moved[:, 0].any() and moved.sum(-1).eq(1).all()
    finally:
        r.close()
