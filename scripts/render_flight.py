#!/usr/bin/env python3
"""Fly a landing policy against a disturbance source and write a video of one flight.

    python scripts/render_flight.py --lander checkpoints/pi_L_10.pt \\
        --opponent checkpoints/alpha_0.pt --severity 0.5 --output landing.mp4

--lander, --opponent, --severity and --seed are those of scripts/evaluate.py. --lanes flights
are flown at once and one of them is rendered: a typical landing, or the one given with
--flight. Needs ffmpeg and xvfb-run on the PATH. The first call builds the renderer
(render/README.md has its other options).
"""
import argparse
import os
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
    parser.set_defaults(lanes=64)
    parser.add_argument("--output", type=Path, default=Path("landing.mp4"))
    parser.add_argument("--flight", type=int, default=-1,
                        help="which of the flights to render (0 to lanes - 1), a typical landing by default")
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    parser.add_argument("--fps", type=float, default=30, help="frames per second of the video")
    parser.add_argument("--speed", type=float, default=1, help="2 plays the flight twice as fast")
    parser.add_argument("--no-hud", action="store_true",
                        help="hide the heads-up display (it is laid out for 1280x720)")
    a = parser.parse_args()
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
        subprocess.run([sys.executable, RENDER / "obs_to_trace.py", tmp / "run.npz", str(a.flight),
                        tmp / "trace.bin", "--severity", str(a.severity)], check=True)
        width, height = a.size
        command = ["xvfb-run", "-a", "-s", f"-screen 0 {width}x{height}x24", replay,
                   tmp / "trace.bin", a.output.resolve(), str(a.speed), "0", "1e9",
                   "--size", str(width), str(height), "--fps", str(a.fps), "--autozoom",
                   "--pscale", "0.0112", "0.0096"]   # the bounds at s_8 as arrows of 14 m and 12 m
        if a.opponent == "none":
            command += ["--nominal"]
        hud = dict(os.environ, PL_RENDER_HUD="0") if a.no_hud else None
        # The fonts are read from render/.
        run = subprocess.run(command, cwd=RENDER, env=hud, capture_output=True, text=True)
        if run.returncode or not a.output.exists():
            sys.exit(run.stdout[-3000:] + run.stderr[-3000:])
    print("wrote", a.output)


if __name__ == "__main__":
    main()
