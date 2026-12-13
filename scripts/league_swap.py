"""Do attacks carry over to the landers of other leagues? (paper Sec. IV.C)

    LEAGUE_GPUS=0,1,2,3 python scripts/league_swap.py

The five leagues start from pi_S and follow their own paths. From the second round on, every
adversary flies against the lander it attacked and against the landers that the other leagues
had in the same round, which trained for as many rounds and never met it. The adversaries
trained for 1e9 steps or more against a final lander fly against the final landers of the four
finished leagues. An adversary breaks a lander when it brings its success at s_8 below 50%.
A weakness that independent landers share shows as an adversary that also breaks the landers of
other leagues.

Needs the policies of `make checkpoints` and those of the repeated leagues (`make checkpoints-repeats`).
Scores are success at s_8 on the development cohorts, 1024 episodes each. Writes
campaigns/league-swap/carry_over.json, stored for the paper in results/leagues/carry_over.json.
A stopped run resumes with the same command.
"""
import argparse
import concurrent.futures as futures
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from league.jobs import atomic_json, run_variant  # noqa: E402
from league.league import League  # noqa: E402

CK = REPO / "checkpoints"
LEAGUES = {"271828": CK, **{str(s): CK / "repeats" / f"seed{s}"
                            for s in (1271828, 2271828, 3271828, 4271828)}}


def rounds(folder):
    """{round: (the lander it attacked, the adversaries it trained)} of one league."""
    out, lander = {}, CK / "pi_S.pt"
    for k in range(1, 11):
        adversaries = sorted((folder / "adversaries").glob(f"r{k - 1:02d}-attacker-*.pt"))
        if adversaries:
            out[k] = lander, adversaries
        promoted = folder / f"pi_L_{k:02d}.pt"
        lander = promoted if promoted.exists() else lander  # a rejected round keeps its champion
    return out


def plan():
    """[(round, league, adversary, {league: the lander it flies against})]"""
    leagues = {seed: rounds(folder) for seed, folder in LEAGUES.items()}
    flights = []
    for seed, league in leagues.items():
        for k, (_, adversaries) in league.items():
            landers = {s: other[k][0] for s, other in leagues.items() if k in other}
            flights += [(k, seed, a, landers) for a in adversaries if k > 1]
    finals = {seed: folder / "pi_L_10.pt" for seed, folder in LEAGUES.items()
              if (folder / "pi_L_10.pt").exists()}
    for seed in finals:
        if LEAGUES[seed] == CK:
            long = [*(CK / "adversaries").glob("fresh-r10-*.pt"),
                    *(CK / "longer_training" / "pi_L").glob("2B-*.pt")]
        else:
            long = (LEAGUES[seed] / "adversaries").glob("fresh-*.pt")
        flights += [("final", seed, a, finals) for a in sorted(long)]
    return flights


def carried_over(rows):
    """(adversaries that broke their own lander, their pairings with the landers of other
    leagues, pairings that broke that lander too)"""
    broke = [r for r in rows if r["success"][r["league"]] < 0.5]
    others = [s for r in broke for league, s in r["success"].items() if league != r["league"]]
    return len(broke), len(others), sum(s < 0.5 for s in others)


class Swap(League):
    def run(self):
        self.save(status="running", stage="swap")
        level, seeds = self.grid[-1], self.s["development_seeds"]
        episodes = self.L["confirmation_episodes"]

        def fly(lander, adversary):
            return self.evaluate(str(lander), self.P, grid=[level], seeds=seeds, episodes=episodes,
                                 opponent=str(adversary))["success"]

        flights = plan()[:4 if self.cli.smoke else None]
        with futures.ThreadPoolExecutor(max_workers=self.s["slots"]) as pool, self.guard():
            pending = [{s: pool.submit(fly, lander, a) for s, lander in landers.items()}
                       for _, _, a, landers in flights]
            rows = [dict(round=k, league=seed, adversary=a.stem,
                         success={s: f.result() for s, f in scores.items()})
                    for (k, seed, a, _), scores in zip(flights, pending)]
        atomic_json(self.root / "carry_over.json", dict(severity=level, seeds=seeds,
                                                        episodes=episodes, rows=rows))
        self.save(status="complete", stage="complete")
        for k in dict.fromkeys(r["round"] for r in rows):
            n, pairs, broken = carried_over([r for r in rows if r["round"] == k])
            print(f"round {k}: {n} adversaries broke their own lander, and {broken} of their "
                  f"{pairs} pairings with other leagues broke that lander too")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="league-swap", help="campaign name")
    parser.add_argument("--slots", type=int, default=28, help="evaluations run at once")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="a few short flights, never results")
    a = parser.parse_args()
    run_variant(Swap, a, foundation=dict(slots=a.slots, smoke=dict(slots=a.slots)), league={})


if __name__ == "__main__":
    main()
