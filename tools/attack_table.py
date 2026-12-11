#!/usr/bin/env python3
"""Table 8 of the paper: how five disturbance sources attack.

    python tools/paper_data.py --only traces
    python tools/attack_table.py --traces runs/paper_data/traces --output table8.json

Reads the complete flight recordings that the first command writes. The table of the paper, from
its GPU recordings, is results/traces/attack_table.json. Loads are fractions of their bounds at
the severity of the flight, averaged over the time of each episode and then over the episodes.
The misalignment is that of the axis with more of it.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures" / "scripts"))
from lander3d import authority  # noqa: E402

# recording (tools/paper_data.py): (source, lander, severity)
SOURCES = {"PS_random0.25": ("structured random", "pi_S", 0.25),
           "PS_alpha0.25": ("alpha_0", "pi_S", 0.25),
           "L8_strong0.25": ("round 1, past champions", "pi_L^(8)", 0.25),
           "L8_fresh00.5": ("first audit, fresh 0", "pi_L^(8)", 0.5),
           "L8_fresh10.5": ("first audit, fresh 1", "pi_L^(8)", 0.5)}


def row(folder, name):
    source, lander, severity = SOURCES[name]
    obs = np.load(folder / f"{name}.npz")["obs"]  # step, lane, observation; NaN after the episode
    lanes = json.loads((folder / f"{name}.eval.json").read_text())["lane_metrics"]
    flying = np.isfinite(obs[..., 0])

    def mean(load):
        return round(float(np.nanmean(np.where(flying, load, np.nan), 0).mean()) / severity, 3)

    failed = obs[..., 40:56] < 0.5
    outages = failed.sum(-1)
    hit = outages.any(0)
    first, last = (0.1 * np.argmax(x, 0)[hit] for x in (outages > 0, outages == outages.max(0)))
    left = Counter(round(authority(np.flatnonzero(units))) for units in failed.any(0)[hit])
    lost = [e for e in lanes if not e["success_rate"]]
    median = lambda key: round(float(np.median([e[key] for e in lost])), 2)  # noqa: E731
    return dict(source=source, lander=lander, severity=severity, episodes=len(lanes),
                success=1 - len(lost) / len(lanes), episodes_with_outages=int(hit.sum()),
                first_outage_s=round(float(np.median(first)), 1),
                last_outage_s=round(float(np.median(last)), 1),
                authority_left_nm=left.most_common(1)[0][0],
                force=mean(np.linalg.norm(obs[..., 68:71], axis=-1)), force_up=mean(obs[..., 70]),
                torque=mean(np.linalg.norm(obs[..., 71:74], axis=-1)),
                misalignment=mean(np.abs(obs[..., 75:77]).max(-1)), thrust_loss=mean(obs[..., 74]),
                lost=dict(episodes=len(lost), contact_speed=median("first_contact_speed"),
                          contact_tilt=median("first_contact_tilt")) if lost else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traces", type=Path, default=Path("runs/paper_data/traces"))
    parser.add_argument("--output", type=Path, help="also write the rows as JSON")
    a = parser.parse_args()
    rows = [row(a.traces, name) for name in SOURCES]
    print(json.dumps(rows, indent=1))
    if a.output:
        a.output.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
