"""Convert one lane of a recorded run into the trace that hd_replay.c reads.

The run is an npz from tools/probes/probe_trace.py (obs and act per 0.1 s step, 82
observations). The trace holds 48 float32 values per step:

    python obs_to_trace.py RUN.npz LANE OUT.bin [--severity 0.5]  # LANE -1: a typical landing

--batch FILE also writes every lane of the run for the laboratory view (hd_replay --batch):
8 float32 values per step and lane, position, quaternion wxyz and state (1 flying, 2 landed,
3 failed), with the lanes that landed taken from --outcomes, the evaluation JSON of the run.

Trace fields: 0:3 position, 3:7 quaternion wxyz, 7:10 velocity, 10:13 body rate, 13 mass,
14 main thrust (N), 15:18 adversary force (world), 18:21 adversary torque (body), 21:23 main
and RCS health, 23 misalignment (deg), 24:26 gimbal, 26 step, 27 severity, 28:44 RCS thrusters
(1 firing, 0 idle, -1 switched off by an outage), 44:48 foot contacts. Observation scales as in docs/environment.md (section 10). Foot contacts
come from the body pose and the leg layout (feet at (+-4, +-4, -3.5) m).
"""
import argparse
import json

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("lane", type=int)
p.add_argument("out")
p.add_argument("--severity", type=float, default=0.0)
p.add_argument("--adv-max", type=float, default=2500.0,
               help="force and torque scale of the adversary channels")
p.add_argument("--batch", help="also write every lane here, for the laboratory view")
p.add_argument("--outcomes", help="evaluation JSON of the run, for the outcome of every lane")
p.add_argument("--high", action="store_true", help="LANE -1 picks a landing that starts high")
a = p.parse_args()

d = np.load(a.run)
OBS, ACT = d["obs"], d["act"]
LANDED = None
if a.outcomes:
    LANDED = {m["lane"]: m["success_rate"] > 0.5 for m in json.load(open(a.outcomes))["lane_metrics"]}
FEET = np.array([[sx * 4.0, sy * 4.0, -3.5] for sx in (-1, 1) for sy in (-1, 1)])


def rot(q):
    w, x, y, z = q.T
    rows = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    return np.stack([np.stack(row, -1) for row in rows], 1)


def lane_data(lane):
    o, act = OBS[:, lane].astype(float), ACT[:, lane].astype(float)
    ok = np.isfinite(o[:, 0])
    return o[ok], act[ok]


def summary(lane):
    o, _ = lane_data(lane)
    h = o[:, 56] * 50
    i = np.where(h <= 0.01)[0]
    if not len(i):
        return None
    i = i[0]
    q = o[:, 9:13] / np.linalg.norm(o[:, 9:13], axis=1, keepdims=True)
    R = rot(q)
    turn = np.degrees((R[i] @ (o[i, 13:16] * 2))[2])
    tilt = np.degrees(np.arccos(np.clip(R[i, 2, 2], -1, 1)))
    end = o[-1]
    final_xy = np.hypot(end[57] * 50, end[58] * 50)
    return dict(lane=lane, contact=i, steps=len(o), z0=o[0, 2] * 3000, turn=turn, tilt=tilt,
                final_xy=final_xy)


lane = a.lane
if lane < 0:
    # A typical landing: median turn rate at first contact, start at 300-700 m, on the pad.
    # Without one, any flight that reaches the ground, or the first flight.
    S = [s for s in map(summary, range(OBS.shape[1])) if s]
    lane = 0
    if S:
        med = np.median([abs(s["turn"]) for s in S])
        good = [s for s in S if 300 <= s["z0"] <= 700 and s["final_xy"] < 10]
        lane = min(good or S, key=lambda s: abs(abs(s["turn"]) - med))["lane"]
        landings = [s for s in S if (LANDED[s["lane"]] if LANDED else s["final_xy"] < 10)]
        if a.high and landings:   # the longest descent among the landings
            lane = max(landings, key=lambda s: s["z0"])["lane"]
        print(f"median |turn| at first contact {med:.0f} deg/s over {len(S)} landings")
s = summary(lane)
if s:
    print(f"lane {lane}: start {s['z0']:.0f} m, first contact at {s['contact'] * 0.1:.1f} s "
          f"turning {s['turn']:.0f} deg/s tilted {s['tilt']:.1f} deg, "
          f"ends at {(s['steps'] - 1) * 0.1:.1f} s, {s['final_xy']:.1f} m from the center")
else:
    print(f"lane {lane}: no first contact recorded")


def position(o):
    """Position (m). The near-field observation (/ 50 m) is finer near the pad."""
    r = o[:, 0:3] * 3000.0
    near = np.abs(o[:, 57:59]).max(1) < 0.999
    r[near, 0:2] = o[near, 57:59] * 50.0
    return r


if a.batch:
    B = np.zeros((OBS.shape[0], OBS.shape[1], 8), np.float32)
    for k in range(OBS.shape[1]):
        ok, _ = lane_data(k)
        m = len(ok)
        B[:m, k, 0:3] = position(ok)
        B[:m, k, 3:7] = ok[:, 9:13] / np.linalg.norm(ok[:, 9:13], axis=1, keepdims=True)
        B[:m, k, 7] = 1
        B[m:, k, :7] = B[m - 1, k, :7]
        B[m:, k, 7] = 2 if LANDED[k] else 3
    B.tofile(a.batch)
    print(f"wrote {a.batch}: {OBS.shape[1]} lanes, {sum(LANDED.values())} landed")

o, act = lane_data(lane)
n = len(o)
P = np.zeros((n, 48), np.float32)
r = position(o)
# The near-field velocity (/ 5 m/s) is finer near the ground.
v = o[:, 3:6] * 100.0
slow = np.abs(o[:, 59:62]).max(1) < 0.999
v[slow] = o[slow, 59:62] * 5.0
q = o[:, 9:13] / np.linalg.norm(o[:, 9:13], axis=1, keepdims=True)
P[:, 0:3], P[:, 3:7], P[:, 7:10], P[:, 10:13] = r, q, v, o[:, 13:16] * 2.0
P[:, 13] = o[:, 18] * 10334.0
# Main thrust (N): throttle x main-engine health x t_max (27 kN).
P[:, 14] = np.clip(o[:, 23], 0, 1) * np.clip(o[:, 19], 0, 1) * 27000.0
P[:, 15:18] = o[:, 68:71] * a.adv_max
P[:, 18:21] = o[:, 71:74] * a.adv_max
P[:, 21], P[:, 22] = o[:, 19], o[:, 20]
P[:, 23] = np.hypot(o[:, 75], o[:, 76]) * 5.0  # misalignment / adv_misalign_max_deg (5)
P[:, 24:26] = o[:, 16:18] * 6.0
P[:, 26] = np.arange(n)
P[:, 27] = a.severity
fire = (act[:, 1:17] > 0) & (o[:, 40:56] > 0.5)
P[1:, 28:44] = fire[:-1]  # pose k shows the RCS command applied in step k-1
P[:, 28:44][o[:, 40:56] < 0.5] = -1  # switched off by an outage
fz = r[:, 2:3] + np.einsum("tij,fj->tfi", rot(q), FEET)[:, :, 2]
P[:, 44:48] = fz <= 0.05
P.tofile(a.out)
print(f"wrote {a.out}: {n} steps")
