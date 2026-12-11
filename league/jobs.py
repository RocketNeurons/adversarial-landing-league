"""Shared helpers of the campaign controller: paths, files, statistics, the command-line wrapper.

A campaign (foundation or league) lives in one folder, campaigns/<name>/:
    state.json       what is done: every job, every stage or round, the current status
    events.jsonl     one line per event (job started/failed, trial done, promotion, ...)
    protocol.json    settings and source hashes; a relaunch with other code refuses to reuse jobs
    configs/         one generated .ini per training run or evaluation
    pools/           one opponent-pool manifest per training run (opponents.py)
    checkpoints/     <env_name>/<job>-a<attempt>/<role>_<step>.pt
    logs/            one log per job attempt; its first line is the exact command
    results/         evals/*.json (one per lander x opponent x seed x severity), stage-*.json,
                     r<round>-defender-<block>.json (promotion panels), trials/
    final.json       the final audit (league only)
Every job is cached: relaunching a campaign with the same name resumes it.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# The PufferLib checkout with the adversarial build (make setup / make build).
PUFFERLIB = Path(os.environ.get("PUFFERLIB_DIR", REPO / ".deps" / "pufferlib")).resolve()
# Campaign folders; set CAMPAIGNS_DIR to keep them on a data disk.
CAMPAIGNS = Path(os.environ.get("CAMPAIGNS_DIR", REPO / "campaigns")).resolve()
ENV_NAME = "planetary_landing_6dof_adversarial"


class JobFailure(RuntimeError):
    """A job failed after its retries, or produced an invalid result."""


class Interrupted(RuntimeError):
    """The controller is stopping (signal or failure elsewhere)."""


def repo_path(value) -> Path:
    """A path from a settings file: absolute, or relative to the repository root."""
    path = Path(os.path.expanduser(str(value)))
    return path if path.is_absolute() else REPO / path


def campaign_path(value) -> Path:
    """A campaign given by name (a folder under CAMPAIGNS) or by path."""
    path = Path(os.path.expanduser(str(value)))
    return path if path.is_absolute() or os.sep in str(value) else CAMPAIGNS / path


def atomic_json(path, data) -> None:
    """Write JSON so that a reader never sees a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(20):   # a Windows reader can briefly hold the file (WSL)
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.05)


def digest(path) -> str:
    """sha256 of a file. Checkpoints are identified by content, not by name."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def finite_tree(obj) -> bool:
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(finite_tree(v) for v in obj.values())
    if isinstance(obj, list):
        return all(finite_tree(v) for v in obj)
    return True


def wilson(successes, n):
    """95% Wilson score interval of a binomial proportion."""
    if n <= 0:
        return 0., 1.
    z = 1.959963984540054
    p = successes / n
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0., mid - half), min(1., mid + half)


def space_spec(space):
    """Compact search space {section: {key: [distribution, min, max]}} -> Protein's format."""
    return {section: {key: dict(distribution=d, min=float(lo), max=float(hi), scale="auto")
                      for key, (d, lo, hi) in params.items()}
            for section, params in space.items()}


def run_campaign(campaign_type, cli) -> None:
    """Lock the campaign folder, run the campaign, record how it ended."""
    root = CAMPAIGNS / cli.name
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)   # one controller per campaign
        campaign = campaign_type(cli)

        def interrupted(signum, frame):
            raise KeyboardInterrupt(f"Received signal {signum}")
        signal.signal(signal.SIGTERM, interrupted)
        if campaign.state.get("status") == "complete":
            print("Already complete")
            return
        try:
            campaign.run()
        except (KeyboardInterrupt, Interrupted):
            campaign.stop_all()
            campaign.save(status="interrupted")
            raise
        except Exception as exc:
            campaign.stop_all()
            campaign.save(status="needs_attention", error=f"{type(exc).__name__}: {exc}"[:4000])
            raise


def released_foundation() -> str:
    """Write the paper's frozen pi_0, pi_S and alpha_0 (results/foundation, with the policies
    of `make checkpoints`) as a campaign, and return its name."""
    name = "released-foundation"
    for path in (REPO / "results" / "foundation").glob("stage-*.json"):
        stage = json.loads(path.read_text())
        # Absolute, because an opponent pool resolves relative paths from its own folder.
        stage["checkpoint"] = str((REPO / stage["checkpoint"]).resolve())
        atomic_json(CAMPAIGNS / name / "results" / path.name, stage)
    return name


def run_variant(campaign_type, cli, foundation, league) -> None:
    """Run a campaign that starts from the released policies and changes the paper's settings.

    `foundation` and `league` hold the changes to configs/foundation.json and
    configs/league.json, with those of a smoke run under "smoke". The changed configs go into
    the campaign folder: the same command resumes the campaign, other settings are refused.
    """
    frozen = released_foundation()
    league = dict(league, foundation_campaign=frozen,
                  smoke=dict(league.get("smoke", {}), foundation_campaign=frozen))
    folder = CAMPAIGNS / cli.name / "settings"
    folder.mkdir(parents=True, exist_ok=True)
    for file, changes in (("foundation.json", foundation), ("league.json", league)):
        config = json.loads((REPO / "configs" / file).read_text())
        config.update(changes, smoke=dict(config["smoke"], **changes.get("smoke", {})))
        path, text = folder / file, json.dumps(config, indent=1) + "\n"
        if path.exists() and path.read_text() != text:
            raise SystemExit(f"{path} holds other settings. Use another campaign name.")
        path.write_text(text)
    run_campaign(campaign_type, argparse.Namespace(
        name=cli.name, config=folder / "league.json", foundation_config=folder / "foundation.json",
        device=cli.device, smoke=cli.smoke))
