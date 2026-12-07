"""Lane-quota evaluation: every lane scores the same number of episodes, read from native
lane logs that reading does not clear."""
from types import SimpleNamespace

import pytest
import torch
from pufferlib import _C

from league.evaluation import evaluate_lane_quota
from league.seeding import configure_cohort_seed


class UnequalEpisodeRunner:
    agents = 2
    config = {"environment_seeding": {"version": "test"}}
    initial_observation_sha256 = "test"
    recurrent_reset_interval = 128

    def __init__(self):
        self.step = 0
        self.counts = [0, 0]
        self.vec = SimpleNamespace(log_lanes=self.logs)

    def logs(self, lanes):
        return [{"n": self.counts[lane], "success_rate": self.counts[lane] * lane,
                 "crash_rate": self.counts[lane] * (1-lane)} for lane in lanes]

    def evaluation_step(self):
        self.step += 1
        done = torch.tensor([1., float(self.step % 3 == 0)])
        self.counts = [self.counts[i] + int(done[i]) for i in range(2)]
        return torch.zeros(2), done


def test_quota_does_not_overweight_fast_failures():
    runner = UnequalEpisodeRunner()
    result = evaluate_lane_quota(runner, 4)
    assert result["episodes"] == 4
    assert result["env"]["success_rate"] == .5
    assert result["discarded_extra_episodes"] == 4
    assert [r["episodes"] for r in result["lane_metrics"]] == [2, 2]
    assert runner.counts == [6, 2]


def test_quota_rounds_up_and_rejects_stale_binary():
    result = evaluate_lane_quota(UnequalEpisodeRunner(), 3)
    assert result["episodes"] == 4
    runner = UnequalEpisodeRunner()
    runner.vec = object()
    with pytest.raises(AssertionError, match="not patched"):
        evaluate_lane_quota(runner, 4)


def test_native_lane_logs_are_nondestructive_and_match_aggregate(small_config):
    config = small_config(8)
    config["env"].update(nsteps=2, cone_min_z=500., cone_max_z=501.)
    configure_cohort_seed(config, 4242)
    vec = _C.create_vec(config, False)
    actions = torch.zeros(8, 44)
    try:
        vec.reset()
        for _ in range(4):
            vec.cpu_step(actions.data_ptr())
        raw = vec.log_lanes(list(range(8)))
        assert raw == vec.log_lanes(list(range(8)))
        assert all(row["n"] == 2 for row in raw)
        agg = dict(vec.log())
        assert agg["n"] == 16
        for key in ("success_rate", "crash_rate", "timeout_rate"):
            assert agg[key] == pytest.approx(sum(row[key] for row in raw) / 16)
        assert all(row["n"] == 0 for row in vec.log_lanes(list(range(8))))
    finally:
        vec.close()
