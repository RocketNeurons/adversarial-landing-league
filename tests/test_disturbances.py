"""Random disturbance laws stay bounded and physical, and every opponent category reaches
every severity stratum."""
import torch

from league.disturbances import StructuredDisturbance
from league.opponents import weighted_lane_assignment


def structured(agents=64, seed=0, **kwargs):
    torch.manual_seed(seed)
    return StructuredDisturbance(agents, torch.device("cpu"), 25, **kwargs)


def high_altitude(agents):
    obs = torch.zeros(agents, 82)
    obs[:, 2] = 1000.0 / 3000.0
    return obs


def test_structured_outputs_are_bounded_commands():
    law = structured()
    done = torch.zeros(64)
    obs = high_altitude(64)
    for _ in range(600):
        out = law.act(obs, done)
        assert out.shape == (64, 25)
        assert out.abs().max() <= 1.0
        assert out[:, 0:3].norm(dim=-1).max() <= 1.0 + 1e-5
        assert out[:, 3:6].norm(dim=-1).max() <= 1.0 + 1e-5
        assert (out[:, 6] >= 0).all()          # thrust channel requests loss only
    assert out[:, 0:6].abs().sum() > 0         # not silently inactive


def test_structured_rcs_failures_persist_until_reset():
    law = structured(group_probability=1.0)
    done = torch.zeros(64)
    obs = high_altitude(64)
    previous = torch.zeros(64, 16)
    for _ in range(700):                          # 70 s > latest failure time (60 s)
        failed = law.act(obs, done)[:, 9:25]
        assert (failed >= previous).all()         # a failed unit never recovers
        previous = failed
    counts = (previous > 0.5).sum(-1)
    assert counts.min() >= 1 and counts.max() <= 4
    law.act(obs, torch.ones(64))                  # episode reset restores all units
    assert (law.act(obs, done)[:, 9:25] == 0).float().mean() > 0.9


def test_structured_late_onset_is_silent_above_onset_altitude():
    law = structured(group_probability=1.0, late_onset_probability=1.0)
    done = torch.zeros(64)
    for _ in range(100):
        out = law.act(high_altitude(64), done)   # 1000 m, onset altitudes are <= 300 m
        assert out[:, 0:6].abs().max() == 0


def test_weighted_lane_assignment_guarantees_every_opponent_category():
    assignment = weighted_lane_assignment(
        [0.20, 0.10, 0.10, 0.20, 0.40],
        agents=32,
        seed=41,
        device=torch.device("cpu"),
    )

    assert assignment.shape == (32,)
    assert torch.bincount(assignment, minlength=5).min() > 0
    assert torch.equal(
        assignment,
        weighted_lane_assignment(
            [0.20, 0.10, 0.10, 0.20, 0.40],
            agents=32,
            seed=41,
            device=torch.device("cpu"),
        ),
    )

    stratified = weighted_lane_assignment(
        [0.2, 0.3, 0.5],
        agents=48,
        seed=41,
        device=torch.device("cpu"),
        severity_strata=4,
    )
    for stratum in range(4):
        assert torch.bincount(stratified[stratum::4], minlength=3).min() > 0
