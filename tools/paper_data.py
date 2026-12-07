#!/usr/bin/env python3
"""Recompute the evaluation data behind the paper's figures from the released checkpoints.

Every job is one evaluation (league.train --eval-only) on the first held-out cohort
(seed 92011) with a probe from tools/probes that records per-episode or per-step data:
    landing                  probe_landing: per-episode records (Fig. 8), 1024 episodes
                             per condition
    landing_full_population  the same against all 85 adversaries (Fig. 8a)
    traces                   probe_trace: full state of every lane until its first episode
                             ends (Figs. 2, 3, 9)
    ablation                 probe_ablation: pi_S against alpha_0 with channel groups
                             switched off (Fig. 11)
Conditions: nominal, random<s> (structured random laws), alpha<s> (alpha_0), strong<s>
(the hardest adversary of pi_L^(8) in the round-8 audit), fresh0<s> and fresh1<s> (fresh
adversaries of the round-8 audit), gfresh0<s> (of the round-10 audit), pool<s> (the
round-8 test set of 67 adversaries) and full<s> (all 85). Existing outputs are skipped,
so a rerun resumes. All 98 jobs take about two hours on one GPU, 6 at a time.

    python tools/paper_data.py --out runs/paper_data [--jobs 6] [--only landing] [--dry]
"""
import argparse
import concurrent.futures as cf
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CK = REPO / "checkpoints"
PUFFERLIB = Path(os.environ.get("PUFFERLIB_DIR", REPO / ".deps" / "pufferlib")).resolve()
spec = importlib.util.spec_from_file_location("evaluate", REPO / "scripts" / "evaluate.py")
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)  # write_config: the campaign's evaluation config


def released(path):
    """Campaign checkpoint path -> released file in checkpoints/ (manifest.json there maps
    every released policy to its campaign path)."""
    job = Path(path).parent.name.rsplit("-a", 1)[0]
    if job.startswith("adversary-trial"):
        return CK / "alpha_0.pt"
    if job.startswith("final-attacker-fresh-"):
        tag = "r10" if "league-v34-steady-ext" in str(path) else "r08"
        return CK / "adversaries" / f"fresh-{tag}-{job.rsplit('-', 1)[1]}.pt"
    return CK / "adversaries" / f"{job}.pt"


def pool_file(out, name, paths):
    """Opponent pool of learned adversaries, in the given order (the order sets the lanes)."""
    paths = list(dict.fromkeys(paths))
    checkpoints = [dict(path=str(released(p)), weight=1.0, name=released(p).stem) for p in paths]
    pool = dict(nominal_weight=0.0, stochastic_weight=0.0, learned_weight=1.0,
                stochastic_rho=0.985, stochastic_sigma=0.65,
                stochastic_families={"structured": 1.0}, checkpoints=checkpoints)
    path = out / f"{name}.json"
    path.write_text(json.dumps(pool, indent=1))
    return path


def setup(out):
    r8 = json.loads((REPO / "results/league/final_round8.json").read_text())
    r10 = json.loads((REPO / "results/league/final_round10.json").read_text())
    random_pool = out / "pool_random.json"
    random_pool.write_text(json.dumps(dict(
        nominal_weight=0.0, stochastic_weight=1.0, learned_weight=0.0, stochastic_rho=0.985,
        stochastic_sigma=0.65, stochastic_families={"structured": 1.0}, checkpoints=[])))
    population = r10["archive"] + r8["fresh"] + r10["fresh"]
    opponents = {
        "random": ["--opponent-pool", str(random_pool)],
        "alpha": ["--adversary-checkpoint", str(CK / "alpha_0.pt")],
        "strong": ["--adversary-checkpoint", str(released(r8["opponents"][1]))],
        "fresh0": ["--adversary-checkpoint", str(released(r8["fresh"][0]))],
        "fresh1": ["--adversary-checkpoint", str(released(r8["fresh"][1]))],
        "gfresh0": ["--adversary-checkpoint", str(released(r10["fresh"][0]))],
        "pool": ["--opponent-pool",
                 str(pool_file(out, "pool_round8", r8["archive"] + r8["fresh"]))],
        "full": ["--opponent-pool", str(pool_file(out, "pool_all", population))],
    }
    config = out / "eval_92011.ini"
    evaluate.write_config(config, 92011)
    return opponents, config


def lander(tag):
    fixed = {"P0": CK / "pi_0.bin", "PS": CK / "pi_S.pt"}
    return fixed.get(tag) or CK / f"pi_L_{int(tag[1:]):02d}.pt"


def job(out, opponents, config, device, kind, tag, cond, lanes, episodes, abl=None):
    name = f"{tag}_{cond}" + (f"_abl-{abl}" if abl else "")
    folder = out / kind
    probe = {"traces": "probe_trace.py", "landing": "probe_landing.py",
             "landing_full_population": "probe_landing.py",
             "ablation": "probe_ablation.py"}[kind]
    if cond == "nominal":
        args = ["--zero-adversary", "--severity-min", "0", "--severity-max", "0"]
    else:
        prefix = next(p for p in sorted(opponents, key=len, reverse=True) if cond.startswith(p))
        s = cond[len(prefix):]
        args = opponents[prefix] + ["--severity-min", s, "--severity-max", s]
    command = [sys.executable, str(REPO / "tools/probes" / probe), "--config", str(config),
               "--train-role", "lander", "--eval-only", "--eval-sampling", "lane-quota",
               "--severity-bins", "1", "--device", device, "--stochastic-lander-eval",
               "--lander-checkpoint", str(lander(tag)), "--total-agents", str(lanes),
               "--eval-episodes", str(episodes), *args,
               "--eval-output", str(folder / f"{name}.eval.json")]
    suffix = ".npz" if kind == "traces" else ".probe.json"
    env = dict(os.environ, PYTHONPATH=f"{REPO}{os.pathsep}{PUFFERLIB}", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", PROBE_OUT=str(folder / f"{name}{suffix}"))
    if abl:
        env["ABL"] = abl
    return name, folder, suffix, command, env


def jobs(out, opponents, config, device):
    J = []
    add = lambda *a: J.append(job(out, opponents, config, device, *a))  # noqa: E731
    for c in ("strong0.5", "strong0.25", "fresh00.5", "fresh10.5"):
        add("traces", "L8", c, 256, 256)
    for c in ("strong0.5", "alpha0.25", "alpha0.5"):
        add("traces", "PS", c, 256, 256)
    for c in ("random0.125", "random0.25", "random0.5"):
        add("traces", "PS", c, 128, 128)
    add("traces", "L10", "fresh00.5", 256, 256)
    for s in ("0.1875", "0.25", "0.375", "0.5"):
        for abl in ("none", "force+thrust+misalign", "force+torque+thrust+misalign", "rcs"):
            add("ablation", "PS", f"alpha{s}", 128, 512, abl)
    for s in ("0.25", "0.375", "0.5"):
        add("ablation", "PS", f"random{s}", 128, 512, "none")
    conditions = ("nominal", "random0.25", "random0.5", "alpha0.25", "alpha0.5",
                  "pool0.25", "pool0.5")
    for tag in ("P0", "PS"):
        for c in conditions:
            add("landing", tag, c, 256 if c.startswith("pool") else 128, 1024)
    for k in range(1, 11):
        for c in ("nominal", "random0.5", "alpha0.5", "pool0.5"):
            add("landing", f"L{k}", c, 256 if c.startswith("pool") else 128, 1024)
    full = [("P0", "full0.25"), ("PS", "full0.25"), ("P0", "full0.5"), ("PS", "full0.5")]
    full += [(f"L{k}", "full0.5") for k in range(10, 0, -1)]
    for tag, c in full:
        add("landing_full_population", tag, c, 256, 1024)
    return J


def run(j):
    name, folder, suffix, command, env = j
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / f"{name}{suffix}").exists() and (folder / f"{name}.eval.json").exists():
        return name, "cached", 0.0
    started = time.time()
    with open(folder / f"{name}.log", "w") as log:
        log.write(json.dumps({"command": command, "ABL": env.get("ABL")}) + "\n")
        log.flush()
        code = subprocess.call(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    return name, f"exit {code}", time.time() - started


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=REPO / "runs" / "paper_data")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--only", choices=("traces", "ablation", "landing", "landing_full_population"))
    p.add_argument("--dry", action="store_true", help="list the jobs without running them")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    opponents, config = setup(a.out)
    J = [j for j in jobs(a.out, opponents, config, a.device)
         if a.only is None or j[1].name == a.only]
    print(len(J), "jobs", flush=True)
    if a.dry:
        for name, folder, _, command, env in J:
            print(folder.name, name, " ".join(command[2:]), env.get("ABL", ""))
        return
    with cf.ThreadPoolExecutor(a.jobs) as pool:
        for name, status, seconds in pool.map(run, J):
            print(time.strftime("%H:%M:%S"), name, status, f"{seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
