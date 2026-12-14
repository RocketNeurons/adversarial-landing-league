#!/usr/bin/env python3
"""Fly a landing policy against a disturbance source and write a video of one flight.

    python scripts/render_flight.py --lander checkpoints/pi_L_10.pt \\
        --opponent checkpoints/alpha_0.pt --severity 0.5 --output landing.mp4

--lander, --opponent, --severity and --seed are those of scripts/evaluate.py. --lanes flights
are flown at once and one of them is rendered: a typical landing, or the one given with
--flight. The video shows it in the laboratory, on a dark floor with the disturbances and the
state of the thrusters in the display. --moon shows it on the Moon. --showcase starts with every
flight in the cone they start in, closes in on one of them and ends on the Moon.

Needs ffmpeg and xvfb-run on the PATH. The first call builds the renderer (render/README.md has
its other options).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import evaluate

REPO = evaluate.REPO
RENDER = REPO / "render"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    evaluate.add_arguments(parser)
    parser.set_defaults(lanes=None)
    parser.add_argument("--output", type=Path, default=Path("landing.mp4"))
    parser.add_argument("--flight", type=int, default=-1,
                        help="which of the flights to render (0 to lanes - 1), a typical landing by default")
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    parser.add_argument("--fps", type=float, default=30, help="frames per second of the video")
    parser.add_argument("--speed", type=float, default=1, help="2 plays the flight twice as fast")
    parser.add_argument("--no-hud", action="store_true", help="hide the display")
    parser.add_argument("--moon", action="store_true", help="the Moon instead of the laboratory")
    parser.add_argument("--showcase", action="store_true",
                        help="every flight in the cone, then one from close, then the Moon")
    parser.add_argument("--moon-below", type=float, default=100, metavar="M",
                        help="altitude where --showcase changes to the Moon")
    a = parser.parse_args()
    if a.lanes is None:
        a.lanes = 256 if a.showcase else 64
    for program in ("ffmpeg", "xvfb-run"):
        if not shutil.which(program):
            sys.exit(f"{program} is not installed (sudo apt install ffmpeg xvfb)")
    replay = RENDER / "build" / "hd_replay"
    if not replay.exists():
        subprocess.run([RENDER / "build.sh"], check=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        arguments, env = evaluate.job(a, tmp, a.lanes, tmp / "eval.json")
        probe = REPO / "tools" / "probes" / "probe_trace.py"
        run = subprocess.run([sys.executable, probe, *arguments], cwd=REPO, capture_output=True,
                             text=True, env=dict(env, PROBE_OUT=str(tmp / "run.npz")))
        if run.returncode:
            sys.exit(run.stdout[-3000:] + run.stderr[-3000:])
        trace = [sys.executable, RENDER / "obs_to_trace.py", tmp / "run.npz", str(a.flight),
                 tmp / "trace.bin", "--severity", str(a.severity), "--outcomes", tmp / "eval.json"]
        if not a.moon:
            trace += ["--batch", tmp / "batch.bin"]
        if a.showcase:
            trace += ["--high"]   # a landing that starts high in the cone
        out = subprocess.run(trace, check=True, capture_output=True, text=True).stdout
        print(out, end="")
        flight = int(re.search(r"^lane (\d+):", out, re.M).group(1))
        metrics = json.loads((tmp / "eval.json").read_text())["lane_metrics"]
        landed = {m["lane"]: m["success_rate"] > 0.5 for m in metrics}[flight]
        seconds = (tmp / "trace.bin").stat().st_size / (48 * 4) * 0.1
        speed = 2 * a.speed if a.showcase else a.speed   # --showcase plays twice as fast
        width, height = a.size
        command = ["xvfb-run", "-a", "-s", f"-screen 0 {width}x{height}x24", replay,
                   tmp / "trace.bin", a.output.resolve(), str(speed), "0", "1e9",
                   "--size", str(width), str(height), "--fps", str(a.fps), "--autozoom",
                   "--pscale", "0.0112", "0.0096"]   # the bounds at s_8 as arrows of 14 m and 12 m
        if a.opponent == "none":
            command += ["--nominal"]
        if not a.moon:
            source = a.opponent if a.opponent in ("none", "random") else Path(a.opponent).stem
            command += ["--style", "lab", "--batch", tmp / "batch.bin", str(a.lanes), str(flight),
                        "--labels", Path(a.lander).stem, source,
                        "--outcome", "1" if landed else "-1", f"{seconds - 0.1:.1f}"]
        if a.showcase:
            # The first 28 % of the flight is seen from far, four times as fast, and the next 11 %
            # closes in. The last 30 m play as they happen.
            command += ["--overview", f"{0.28 * seconds:.1f}", str(4 * a.speed), f"{0.11 * seconds:.1f}",
                        "--moon-below", str(a.moon_below)]
        hud = dict(os.environ, PL_RENDER_HUD="0") if a.no_hud else None
        # The fonts are read from render/.
        run = subprocess.run(command, cwd=RENDER, env=hud, capture_output=True, text=True)
        if run.returncode or not a.output.exists():
            sys.exit(run.stdout[-3000:] + run.stderr[-3000:])
    print("wrote", a.output)


if __name__ == "__main__":
    main()
