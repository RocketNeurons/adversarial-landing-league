#!/usr/bin/env python3
"""Fig. 10: does an adversary find more weaknesses if it trains longer?

Continues the two adversaries that hurt pi_L^(6) most at s_8 (r04-attacker-scratch-s1 and
r02-attacker-warm-s0) for 1e9 more steps against it, with the league's adversary settings,
and scores the start and every 2.5e8 steps on the severity grid (the two development
cohorts, 1024 episodes per level on 1024 lanes). Writes summary.json, the data of Fig. 10
(results/long_adversaries/summary.json), into --out. One GPU, about two hours.

    python tools/long_adversaries.py --out runs/long_adversaries

The paper's run is in records.tar.gz (records/long-adversaries/, with its original script).
This is the same experiment on this repository's controller: same seeds, settings and
starting checkpoints.
"""
import argparse
import concurrent.futures as futures
import json
from pathlib import Path

from league.foundation import Foundation
from league.jobs import ENV_NAME, REPO, atomic_json

CK = REPO / "checkpoints"
LANDER = CK / "pi_L_06.pt"
STARTS = {"scratch-s1": CK / "adversaries" / "r04-attacker-scratch-s1.pt",
          "warm-s0": CK / "adversaries" / "r02-attacker-warm-s0.pt"}
MILESTONES = [250_000_000, 500_000_000, 750_000_000, 1_000_000_000]
GRID = [round(0.5 * i / 8, 6) for i in range(9)]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "runs" / "long_adversaries")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    config = json.loads((REPO / "configs" / "foundation.json").read_text())
    config.update(threads_per_job=4, eval_agents=1024)
    (out / "foundation.json").write_text(json.dumps(config, indent=1) + "\n")
    f = Foundation(argparse.Namespace(config=str(out / "foundation.json"), smoke=False,
                                      device=args.device, name="long-adversaries"), root=out)
    stages = REPO / "results" / "foundation"
    adversary = json.loads((stages / "stage-adversary.json").read_text())["parameters"]
    lander = json.loads((stages / "stage-robust.json").read_text())["parameters"]

    def train(name):
        seed = f.s["training_seed"] + 900001 + 1009 * list(STARTS).index(name)
        return f.train(f"long-{name}", "adversary", MILESTONES[-1], adversary, seed,
                       lander=LANDER, adversary=STARTS[name], severity_max=0.5,
                       checkpoint_steps=MILESTONES[:-1])

    with futures.ThreadPoolExecutor(max_workers=2) as pool, f.guard():
        finals = dict(zip(STARTS, pool.map(train, STARTS)))
    if not all(finals.values()):
        raise SystemExit(f"training failed: {finals}")

    # Score the start and the first checkpoint at or after each milestone.
    picks = {}
    for name in STARTS:
        folder = out / "checkpoints" / ENV_NAME / f"long-{name}-a0"
        files = sorted(folder.glob("adversary_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
        picks[name] = {0: STARTS[name]}
        for m in MILESTONES:
            picks[name][m] = next(p for p in files if int(p.stem.split("_")[-1]) >= m)
    with futures.ThreadPoolExecutor(max_workers=4) as pool, f.guard():
        jobs = {}
        for name, steps in picks.items():
            for m, checkpoint in steps.items():
                jobs[name, m] = pool.submit(f.evaluate, LANDER, lander, grid=GRID,
                                            seeds=f.s["development_seeds"], episodes=1024,
                                            opponent=checkpoint)
        results = {}
        for (name, m), job in jobs.items():
            r = job.result()
            results.setdefault(name, {})[str(m)] = dict(
                checkpoint=str(picks[name][m]), success=r["success"], by_severity=r["by_severity"])

    starts = {k: str(v) for k, v in STARTS.items()}
    atomic_json(out / "summary.json", dict(lander=str(LANDER), starts=starts, results=results))
    for name, rows in results.items():
        for m, r in rows.items():
            print(f"{name} +{int(m) / 1e9:.2f}e9 steps: mean {r['success']:.4f}, "
                  f"s_8 {r['by_severity']['0.5']:.4f}")


if __name__ == "__main__":
    main()
