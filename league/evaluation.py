"""The lane-quota evaluation protocol.

Every environment ("lane") of the vector plays episodes back to back. A naive
evaluation that counts the first N episodes to finish favors short episodes,
such as early crashes. Here every lane must complete the same number of
episodes (the quota, ceil(episodes / lanes)); the C side freezes a lane's
counters when it reaches its quota, and extra episodes of fast lanes are
discarded. The initial states of each lane come from the cohort seed, so two
policies evaluated with the same seed face the same starts.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np

from league.runner import DualPolicyRunner


def evaluate_lane_quota(runner: DualPolicyRunner, episodes: int) -> dict[str, Any]:
    """Score the first `quota` complete episodes of every lane: totals and per-lane metrics."""
    assert episodes > 0
    assert hasattr(runner.vec, "log_lanes"), "PufferLib is not patched: run make setup"
    quota = math.ceil(episodes / runner.agents)
    counts = np.zeros(runner.agents, dtype=np.int64)
    snapshots = [None] * runner.agents
    total_completed = total_transitions = 0
    started = last_progress = time.time()
    while any(row is None for row in snapshots):
        reward, done = runner.evaluation_step()
        finished = done.detach().cpu().numpy().astype(np.int64)
        total_completed += int(finished.sum())
        total_transitions += reward.numel()
        eligible = counts < quota
        counts += finished * eligible
        ready = np.flatnonzero(eligible & (counts == quota)).tolist()
        if ready:
            for lane, record in zip(ready, runner.vec.log_lanes(ready)):
                assert int(record["n"]) == quota, (lane, record["n"], quota)
                snapshots[lane] = dict(record)
        now = time.time()
        if now - last_progress >= 30:
            print(json.dumps({
                "event": "evaluation_progress", "sampling": "lane-quota-v1",
                "scored_episodes": int(counts.sum()), "target_episodes": quota * runner.agents,
                "lanes_complete": sum(row is not None for row in snapshots), "lanes": runner.agents,
                "elapsed_seconds": now - started,
            }), flush=True)
            last_progress = now
    scored = quota * runner.agents
    logs = {key: sum(row[key] for row in snapshots) / scored
            for key in snapshots[0] if key != "n"}
    logs["n"] = scored
    lane_metrics = [{"lane": lane, "episodes": quota,
                     **{key: value / quota for key, value in record.items() if key != "n"}}
                    for lane, record in enumerate(snapshots)]
    return {
        "episodes": scored, "requested_episodes": episodes,
        "transitions": total_transitions, "env": logs,
        "elapsed_seconds": time.time() - started,
        "evaluation_sampling": "lane-quota-v1", "episodes_per_lane": quota,
        "discarded_extra_episodes": total_completed - scored,
        "lane_metrics": lane_metrics,
        "environment_seeding": runner.config.get("environment_seeding"),
        "initial_observation_sha256": runner.initial_observation_sha256,
        "cudagraphs": -1, "recurrent_reset_interval": runner.recurrent_reset_interval,
    }
