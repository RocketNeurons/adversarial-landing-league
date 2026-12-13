#!/usr/bin/env python3
"""Summary of a league in campaigns/<name>, finished or still training.

    python scripts/league_summary.py my-league

One line per promotion decision: the success of the champion and then of the challenger
against the hardest adversary of the population, and the gain of the challenger over the whole
population, both averaged over the severity levels. Then the landing policy to evaluate and,
once the league has finished, its audit: alpha_0, the hardest adversaries of the population and
the fresh adversaries, named final-attacker-fresh-*.
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="campaign name, or the folder of a campaign")
    name = parser.parse_args().name
    folder = Path(name) if Path(name).is_dir() else REPO / "campaigns" / name
    state = json.loads((folder / "state.json").read_text())
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    print("round  challenger  hardest adversary  population mean")
    # A league that was stopped and resumed logs its earlier decisions again.
    decisions = {(e["round"], e["block"]): e for e in events if e["event"] == "promotion"}
    for e in decisions.values():
        print(f"{e['round'] + 1:5d}  {'promoted' if e['accepted'] else 'rejected':10s}  "
              f"{e['worst_before']:6.1%} -> {e['worst_after']:6.1%}  {e['mean_gain']:+15.1%}"
              f"  {', '.join(e['reasons'])}")
    print("status:", state["status"], "/", state["stage"])
    print("landing policy:", state.get("final_lander") or state.get("current_lander"))
    final = folder / "final.json"
    if final.exists():
        final = json.loads(final.read_text())
        strongest = str(final["severity_grid"][-1])
        print(f"audit of the landing policy: success over the levels, and at severity {strongest}")
        # The audit flies alpha_0, the hardest adversaries of the population and the fresh ones.
        scores = zip(final["opponents"], final["policies"]["league"]["attackers"].values())
        for adversary, score in scores:
            path = Path(adversary)
            name = path.parent.name if "campaigns" in path.parts else path.stem
            print(f"  {name:32s} {score['success']:6.1%}  {score['by_severity'][strongest]:6.1%}")


if __name__ == "__main__":
    main()
