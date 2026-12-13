"""Sec. IV.D: the adversary with channel groups switched off, and when its RCS outages hit.

ABL lists adversary channel groups to switch off, joined by '+': force, torque, thrust and
misalign (commands set to 0) and rcs (outage scores set to -1, so no unit fails). 'none'
keeps the full adversary. PROBE_OUT (json) receives one record per finished episode: lane,
success, the units failed and the altitude at which each failed. Takes the usual
league.train arguments. Success: terminal raw reward > 5, as in probe_landing.py.
"""
import json
import os

import numpy as np

import league.runner as runner
import league.train as train

# Adversary action columns (after the 19 lander actions) and the value that disables them.
GROUPS = dict(force=(19, 22, 0.0), torque=(22, 25, 0.0), thrust=(25, 26, 0.0),
              misalign=(26, 28, 0.0), rcs=(28, 44, -1.0))
ZERO = [g for g in os.environ.get("ABL", "none").split("+") if g != "none"]
assert all(g in GROUPS for g in ZERO), ZERO
RCS = slice(40, 56)  # lander observation: 1 = unit working
REC, S = [], {}
original = runner.DualPolicyRunner._step_environment


def step(self, actions):
    if ZERO:
        actions = actions.clone()
        for g in ZERO:
            a, b, v = GROUPS[g]
            actions[:, a:b] = v
    o = self.vector_observations.float().cpu().numpy()
    if not S:
        n = o.shape[0]
        S.update(new=np.ones(n, bool), failed=np.zeros((n, 16), bool),
                 alt=np.full((n, 16), np.nan))
    new = S["new"]
    S["failed"][new] = False
    S["alt"][new] = np.nan
    new[:] = False
    down = (o[:, RCS] < 0.5) & ~S["failed"]
    S["alt"][down] = np.repeat(o[:, 2:3] * 3000.0, 16, axis=1)[down]
    S["failed"] |= down
    original(self, actions)
    done = self.vector_dones.float().cpu().numpy() > 0.5
    if done.any():
        r = self.vector_rewards.float().cpu().numpy()
        for i in np.nonzero(done)[0]:
            units = np.nonzero(S["failed"][i])[0].tolist()
            REC.append(dict(lane=int(i), ok=int(r[i] > 5.0), units=units,
                            alt=[float(S["alt"][i, u]) for u in units]))
        S["new"][done] = True


runner.DualPolicyRunner._step_environment = step
try:
    train.main()
finally:
    with open(os.environ["PROBE_OUT"], "w") as f:
        json.dump(REC, f)
    print("saved", os.environ["PROBE_OUT"], len(REC), "episodes")
