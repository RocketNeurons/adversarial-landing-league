"""Fig. 8: one landing record per finished episode (PROBE_OUT json).

Each record holds the spawn altitude, the outcome, the final x and y, the speed, vertical
speed, tilt and body rate at the first foot contact, the propellant used, the episode length
and the opponent-pool category. Outcome: terminal raw reward > 5 (the success bonus is about
23, failures give at most -13.8). Takes the usual league.train arguments.
"""
import json
import os

import torch

import league.runner as runner
import league.train as train

M0 = 10334.0  # initial mass (kg), observation 18 is mass / M0
REC, S = [], {}
original = runner.DualPolicyRunner._step_environment


def step(self, actions):
    # Observations back in physical units (docs/environment.md, section 10.1).
    o = self.vector_observations.float().cpu()
    n = o.shape[0]
    if not S:
        S.update(new=torch.ones(n, dtype=torch.bool), alt0=torch.zeros(n), m0=torch.zeros(n),
                 steps=torch.zeros(n, dtype=torch.long), touched=torch.zeros(n, dtype=torch.bool),
                 contact=torch.zeros(n, 4))
        pool = getattr(self, "opponent_pool", None)
        if pool is None:
            S["label"] = ["single"] * n
        else:
            S["label"] = [pool.categories[int(c)]["label"] for c in pool.assignment.cpu().tolist()]
    alt = o[:, 2] * 3000.0
    speed = torch.linalg.norm(o[:, 3:6], dim=-1) * 100.0
    vz = o[:, 5] * 100.0
    _, x, y, _ = o[:, 9:13].unbind(-1)
    tilt = torch.rad2deg(torch.acos((1 - 2 * (x * x + y * y)).clamp(-1, 1)))
    rate = torch.linalg.norm(o[:, 13:16], dim=-1) * 2.0
    foot = o[:, 56] * 50.0  # height of the lowest foot (m)
    new = S["new"]
    S["alt0"][new] = alt[new]
    S["m0"][new] = o[new, 18]
    S["steps"][new] = 0
    S["touched"][new] = False
    S["contact"][new] = float("nan")
    S["new"][new] = False
    first = (foot <= 0.15) & ~S["touched"]
    S["contact"][first] = torch.stack([speed, vz, tilt, rate], dim=-1)[first]
    S["touched"] |= first
    S["steps"] += 1
    original(self, actions)
    done = self.vector_dones.float().cpu() > 0.5
    if done.any():
        r = self.vector_rewards.float().cpu()
        for i in done.nonzero(as_tuple=True)[0].tolist():
            c = S["contact"][i].tolist()
            REC.append(dict(alt0=float(S["alt0"][i]), ok=int(r[i] > 5.0),
                            x=float(o[i, 0] * 3000.0), y=float(o[i, 1] * 3000.0),
                            v_contact=c[0], vz_contact=c[1], tilt_contact=c[2], rate_contact=c[3],
                            fuel=float((S["m0"][i] - o[i, 18]) * M0),
                            t=float(S["steps"][i]) * 0.1, opp=S["label"][i], lane=i))
        S["new"][done] = True


runner.DualPolicyRunner._step_environment = step
try:
    train.main()
finally:
    with open(os.environ["PROBE_OUT"], "w") as f:
        json.dump(REC, f)
    print("saved", os.environ["PROBE_OUT"], len(REC), "episodes")
