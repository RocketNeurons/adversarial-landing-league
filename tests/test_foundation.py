"""Foundation controller: parallel Protein sweep bookkeeping and resume, with a fake trainer
(no training), and the GPU each job gets."""
import argparse
import json
import math
import threading
import time
from pathlib import Path

from league.foundation import Foundation
from league.jobs import JobFailure

ROOT = Path(__file__).resolve().parents[1]


def make(tmp_path, trials=40, slots=3):
    cli = argparse.Namespace(config=ROOT / "configs" / "foundation.json", smoke=False,
                             device="cpu", name="unit", skip_build=True)
    f = Foundation(cli, root=tmp_path)
    # The stage's own `slots` (1 for the native lander) wins over the top-level one.
    f.s["lander"].update(trials=trials, slots=slots)
    return f


def fake_trials(f, fail_trial=None):
    space = f.s["lander"]["space"]
    calls, lock, active = [], threading.Lock(), [0]

    def run_trial(stage, ctx, key, params, seed):
        with lock:
            active[0] += 1
            calls.append((key, params))
            peak = active[0]
        time.sleep(0.01)
        with lock:
            active[0] -= 1
        if fail_trial is not None and key.endswith(f"{fail_trial:03d}"):
            raise JobFailure("injected")
        for section, values in space.items():
            for name, (_, lo, hi) in values.items():
                value = params[section][name]
                assert lo - 1e-9 <= value <= hi + 1e-9, (name, value)
        # Synthetic objective: best near lr = 2e-3, gamma = 0.995.
        lr, gamma = params["train"]["learning_rate"], params["train"]["gamma"]
        score = -abs(math.log(lr / 2e-3)) - 50 * abs(gamma - 0.995)
        return dict(score=score, checkpoint=f"{key}.pt", steps=1, parameters=params, peak=peak)
    f.run_trial = run_trial
    return calls


def test_parallel_protein_sweep_completes_and_resumes(tmp_path):
    f = make(tmp_path)
    calls = fake_trials(f, fail_trial=7)
    ctx = dict(role="lander", steps=1, severity_max=0.0, lander="random")
    completed = f.sweep("lander", ctx)
    trials = f.state["stages"]["lander"]["trials"]
    assert len(trials) == 40 and len(completed) == 39
    assert trials[7]["status"] == "failed"
    assert trials[0]["suggested"] == f.s["lander"]["center"]          # trial 0 = known center
    vectors = {json.dumps(t["suggested"], sort_keys=True) for t in trials}
    assert len(vectors) == 40                                           # no duplicate suggestions
    assert len(calls) == 40
    # Resume: nothing re-runs.
    g = make(tmp_path)
    again = fake_trials(g)
    assert len(g.sweep("lander", ctx)) == 39 and not again


def test_jobs_go_to_the_gpus_with_the_fewest(tmp_path, monkeypatch):
    monkeypatch.delenv("LEAGUE_GPUS", raising=False)
    assert make(tmp_path).take_gpu() is None
    monkeypatch.setenv("LEAGUE_GPUS", "0, 2,5")
    f = make(tmp_path)
    assert sorted(f.take_gpu() for _ in range(6)) == ["0", "0", "2", "2", "5", "5"]
    f.release_gpu("2")
    assert f.take_gpu() == "2"
