"""One replicate of the league: rounds 1 to 10 and the final audit with a new training seed.

    LEAGUE_GPUS=0,1,2,3 python scripts/replicate.py --seed 1271828

The replicate starts from the paper's frozen pi_0, pi_S and alpha_0 (results/foundation, with
the policies of `make checkpoints`) and keeps every setting of configs/foundation.json and
configs/league.json but three: the training seed, from which every job of the league draws
its seed, the number of jobs run at once (`slots`), and the ten rounds of the league and its
extension in one campaign. Its two configs are written into the campaign folder, so a stopped
replicate resumes with the same command.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from league.jobs import CAMPAIGNS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True,
                        help="training seed (the paper's league used 271828)")
    parser.add_argument("--name", help="campaign name, league-seed<seed> by default")
    parser.add_argument("--slots", type=int, default=24, help="jobs run at once (the paper: 4)")
    parser.add_argument("--rounds", type=int, default=10)
    a = parser.parse_args()
    name = a.name or f"league-seed{a.seed}"

    # The league reads its frozen stages from the campaign "foundation". The released results
    # name their checkpoints relative to the repository, and opponent pools resolve a relative
    # path from their own folder, so the campaign's copies name them by absolute path.
    frozen = CAMPAIGNS / "foundation" / "results"
    frozen.mkdir(parents=True, exist_ok=True)
    for f in sorted((REPO / "results" / "foundation").glob("stage-*.json")):
        result = json.loads(f.read_text())
        result["checkpoint"] = str((REPO / result["checkpoint"]).resolve())
        (frozen / f.name).write_text(json.dumps(result, indent=1) + "\n")

    folder = CAMPAIGNS / name / "replicate"
    folder.mkdir(parents=True, exist_ok=True)
    foundation = json.loads((REPO / "configs" / "foundation.json").read_text())
    foundation.update(training_seed=a.seed, slots=a.slots)
    league = json.loads((REPO / "configs" / "league.json").read_text())
    league.update(rounds=a.rounds, revision=name)
    for file, config in (("foundation.json", foundation), ("league.json", league)):
        path, text = folder / file, json.dumps(config, indent=1) + "\n"
        if path.exists() and path.read_text() != text:
            raise SystemExit(f"{path} was written by another command. Use a new --name.")
        path.write_text(text)

    os.chdir(REPO)  # the frozen results name their checkpoints relative to the repository
    os.execv(sys.executable, [sys.executable, "-m", "league.league", "--name", name,
                              "--config", str(folder / "league.json"),
                              "--foundation-config", str(folder / "foundation.json")])


if __name__ == "__main__":
    main()
