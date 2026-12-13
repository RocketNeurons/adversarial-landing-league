#!/usr/bin/env python3
"""Evaluate a lander against one condition, with the protocol of the paper.

    python scripts/evaluate.py --lander checkpoints/pi_L_10.pt \
        --opponent checkpoints/alpha_0.pt --severity 0.5
    python scripts/evaluate.py --lander checkpoints/pi_S.pt --opponent random --severity 0.25
    python scripts/evaluate.py --lander checkpoints/pi_0.bin --opponent none

--opponent is an adversary checkpoint, `random` (the structured random laws) or
`none` (no disturbance). --severity is a number in [0, 0.5]. The paper's levels
are s_j = j/16, so s_4 = 0.25 and s_8 = 0.5. Seeds 72011 and 73020 are the
development cohorts, 92011, 93020 and 94038 the held-out ones. The paper uses
128 lanes and 2048 episodes per point. Fewer episodes give a quicker, noisier number.

The job config is built exactly as the campaign builds it (league.foundation,
make_config): configs/env_adversarial.ini plus the environment settings frozen
with pi_S (results/foundation/stage-robust.json), which every lander shares.
Prints a short summary. --output keeps the full JSON (with per-lane metrics).
"""
import argparse
import configparser
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PUFFERLIB = Path(os.environ.get("PUFFERLIB_DIR", REPO / ".deps" / "pufferlib")).resolve()
FOUNDATION = json.loads((REPO / "configs" / "foundation.json").read_text())
STAGE_ROBUST = REPO / "results" / "foundation" / "stage-robust.json"
FROZEN_ENV = json.loads(STAGE_ROBUST.read_text())["parameters"]["env"]


def write_config(path: Path, seed: int) -> None:
    """The .ini that league.foundation.Foundation.make_config writes for an evaluation."""
    p = configparser.ConfigParser()
    p.read([PUFFERLIB / "config" / "default.ini", REPO / FOUNDATION["environment_config"]])
    p["base"]["checkpoint_dir"] = str(path.parent / "checkpoints")
    p["vec"].update(total_agents=str(FOUNDATION["total_agents"]),
                    num_threads=str(FOUNDATION["eval_threads"]), num_buffers="1")
    p["adversarial"].update(adversary_effort_coef="0.0",
                            adversary_delta_coef="0.021949404923723534")
    p["env"]["adv_envelope_bins"] = str(FOUNDATION["severity_strata"])
    p["env"]["adv_nominal_probability"] = "0.0"
    p["env"].update({k: repr(v) if isinstance(v, float) else str(v)
                     for k, v in FROZEN_ENV.items()})
    p["train"].update(seed=str(seed), horizon=str(FOUNDATION["horizon"]),
                      minibatch_size=str(FOUNDATION["minibatch_size"]))
    with path.open("w") as f:
        p.write(f)


def add_arguments(parser) -> None:
    """The arguments that say who flies against what."""
    parser.add_argument("--lander", required=True,
                        help="lander checkpoint (.pt, or the native pi_0.bin)")
    parser.add_argument("--opponent", default="none", help="adversary .pt, 'random' or 'none'")
    parser.add_argument("--severity", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=92011)
    parser.add_argument("--lanes", type=int, default=128,
                        help="parallel environments (the paper uses 128)")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))


def job(a, tmp: Path, episodes: int, output: Path):
    """Arguments of league.train for this evaluation and its environment variables."""
    config = tmp / "eval.ini"
    write_config(config, a.seed)
    arguments = ["--config", str(config),
                 "--train-role", "lander", "--lander-checkpoint", str(Path(a.lander).resolve()),
                 "--eval-only", "--eval-sampling", "lane-quota",
                 "--eval-episodes", str(episodes),
                 "--total-agents", str(min(a.lanes, episodes)),
                 "--num-threads", str(a.threads), "--severity-bins", "1",
                 "--severity-min", str(a.severity), "--severity-max", str(a.severity),
                 "--device", a.device, "--stochastic-lander-eval", "--eval-output", str(output)]
    if a.opponent == "none":
        arguments += ["--zero-adversary"]
    elif a.opponent == "random":
        pool = tmp / "random.json"
        pool.write_text(json.dumps({
            "nominal_weight": 0.0, "stochastic_weight": 1.0, "learned_weight": 0.0,
            "stochastic_rho": .985, "stochastic_sigma": .65,
            "stochastic_families": {"structured": 1.0}, "checkpoints": []}))
        arguments += ["--opponent-pool", str(pool)]
    else:
        arguments += ["--adversary-checkpoint", str(Path(a.opponent).resolve())]
    env = dict(os.environ, PYTHONPATH=f"{REPO}{os.pathsep}{PUFFERLIB}",
               OMP_NUM_THREADS=str(a.threads))
    return arguments, env


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser)
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--output", type=Path, help="write the full evaluation JSON here")
    a = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        output = (a.output or tmp / "eval.json").resolve()
        arguments, env = job(a, tmp, a.episodes, output)
        run = subprocess.run([sys.executable, "-m", "league.train", *arguments], cwd=REPO, env=env,
                             capture_output=True, text=True)
        if run.returncode:
            sys.exit(run.stdout[-3000:] + run.stderr[-3000:])
        result = json.loads(output.read_text())
    e = result["env"]
    success = e["success_rate"]
    # Mean miss distance of the successful landings. A failed episode counts as
    # pinpoint_fallback (200 m) in pinpoint_m.
    miss = None
    if success > 0:
        miss = (e["pinpoint_m"] - FOUNDATION["pinpoint_fallback"] * (1 - success)) / success
    print(json.dumps({
        "lander": a.lander, "opponent": a.opponent, "severity": a.severity, "seed": a.seed,
        "episodes": result["episodes"], "success_rate": success, "miss_m_successful": miss,
        "first_contact_speed_mps": e["first_contact_speed"],
        "propellant_kg": e["fuel_consumption"], "crash_rate": e["crash_rate"],
        "off_pad_rate": e["off_pad_rate"], "timeout_rate": e["timeout_rate"],
    }, indent=2))


if __name__ == "__main__":
    main()
