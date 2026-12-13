"""The league again with another training seed (paper Sec. III.F): ten rounds and the audit.

    LEAGUE_GPUS=0,1,2,3 python scripts/repeat_league.py --seed 1271828

A repeat starts from the released pi_0, pi_S and alpha_0 and changes three settings of the
paper's league: the training seed, from which every job draws its own, the number of jobs run
at once, and the ten rounds, which the paper's league ran in two campaigns (--rounds runs
another number). The repeats of the paper used the seeds 1271828, 2271828, 3271828 and 4271828.
A stopped league resumes with the same command.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from league.jobs import run_variant  # noqa: E402
from league.league import League  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True,
                        help="training seed (the paper's league used 271828)")
    parser.add_argument("--name", help="campaign name, league-seed<seed> by default")
    parser.add_argument("--rounds", type=int, default=10, help="league rounds (the paper: 10)")
    parser.add_argument("--slots", type=int, default=24,
                        help="jobs run at once (the paper's league: 4)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="tiny budgets, never results")
    a = parser.parse_args()
    a.name = a.name or f"league-seed{a.seed}"
    run_variant(League, a, foundation=dict(training_seed=a.seed, slots=a.slots),
                league=dict(rounds=a.rounds, revision=a.name))


if __name__ == "__main__":
    main()
