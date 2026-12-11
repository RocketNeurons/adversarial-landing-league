"""Both sides of the league trained for longer (paper Sec. III.F, Fig. 11b and Table 7).

    LEAGUE_GPUS=0,1 python scripts/longer_training.py round
        One more round after the paper's league. Four adversaries train for 2e9 steps against
        pi_L, two from scratch and two warm-started from the adversary strongest against it,
        and join the population. pi_L then trains for 2.4e9 steps, as many as in the ten
        rounds together, with every adversary of the population active.
    LEAGUE_GPUS=0 python scripts/longer_training.py random
        The league without adversaries: from pi_S, its ten blocks of lander training with the
        same settings and seeds, and random disturbances in the adversaries' share.
    LEAGUE_GPUS=0,1 python scripts/longer_training.py attack --lander PT --name NAME \
            --budgets 5e8:4 1e9:4 2e9:2
        Fresh adversaries from scratch against one lander, `steps:count` per budget, then the
        lander on the held-out cohorts against all of them. They take the seeds of the audit
        in order. `steps:count:first` skips the first ones: 1e9:2:2 trains two more after the
        two of an audit, as in the last column of Table 7. For a lander of a repeated league
        give its training seed with --seed.

Results: campaigns/<name>/result.json. A stopped run resumes with the same command.
"""
import argparse
import concurrent.futures as futures
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from league.jobs import JobFailure, atomic_json, digest, run_variant  # noqa: E402
from league.league import League  # noqa: E402

CK = REPO / "checkpoints"
ATTACKERS = [dict(name="scratch", severity_fraction=1.0, seeds=2),
             dict(name="warm", severity_fraction=1.0, warm_start=True, seeds=2)]
ROUND = dict(attackers=ATTACKERS, attacker_steps=2_000_000_000, defender_steps=2_400_000_000,
             max_active_attackers=1000)


class LongerTraining(League):
    def run(self):
        spec = dict(self.L["longer"])
        kind = spec.pop("kind")
        self.save(status="running", stage=kind)
        atomic_json(self.root / "result.json", getattr(self, kind)(**spec))
        self.save(status="complete", stage="complete")

    def one_more_round(self, lander, population):
        """An eleventh round of the league, with the budgets of ROUND."""
        seed = self.s["training_seed"] + 7001 * 11
        episodes = self.L["ranking_episodes"]
        warm = self.strengths(lander, population)[0][1]
        new = self.train_attackers("r10", self.L["attackers"], lander, [lander], warm, seed)
        population = population + [c for c in new if c]
        before = self.panel(lander, population, episodes)
        ranked = sorted((before["attackers"][digest(a)]["success"], a) for a in population)
        active, weights = self.pfsp(ranked, 10)
        pool = self.pool("r10-defender-0", self.L["pool"]["nominal_weight"],
                         self.L["pool"]["stochastic_weight"], self.s["robust"]["training_families"],
                         learned=active, weights=weights)
        trained = self.train("r10-defender-0", "lander", self.L["defender_steps"], self.D,
                             seed + 5003, lander=lander, pool=pool, anchor=lander,
                             severity_max=self.S)
        if not trained:
            raise JobFailure("The lander failed to train")
        after = self.panel(trained, population, episodes)
        decision = self.promote(self.panel(self.R["checkpoint"], [], episodes), before, after)
        return dict(lander=trained, adversaries=new, active=active, weights=weights,
                    before=before, after=after, decision=decision)

    def random_only(self):
        """pi_S trained on as the league trains its landers, without adversaries."""
        lander, nominal = self.R["checkpoint"], self.L["pool"]["nominal_weight"]
        pool = self.pool("random", nominal, 1.0 - nominal, self.s["robust"]["training_families"])
        for r in range(self.L["rounds"]):
            seed = self.s["training_seed"] + 7001 * (r + 1) + 5003  # the league's lander seed
            lander = self.train(f"r{r:02d}-random", "lander", self.L["defender_steps"], self.D,
                                seed, lander=lander, pool=pool, anchor=lander, severity_max=self.S)
            if not lander:
                raise JobFailure(f"Block {r} failed to train")
        return dict(lander=lander)

    def attack(self, lander, budgets):
        """Fresh adversaries of several budgets against one lander, and its held-out scores."""
        base = self.s["training_seed"] + 999331  # the seeds of the audit

        def train(budget):
            steps, count, first = budget
            specs = [dict(name=f"fresh-{i}", severity_fraction=1.0,
                          steps=self.L["attacker_steps"] if self.cli.smoke else steps)
                     for i in range(first, first + count)]
            return self.train_attackers(f"{steps / 1e9:g}B", specs, lander, [lander], None,
                                        base + 101 * first)

        with futures.ThreadPoolExecutor(max_workers=len(budgets)) as pool, self.guard():
            adversaries = [c for group in pool.map(train, budgets) for c in group if c]
        panel = self.panel(lander, adversaries, self.L["final_episodes"], self.s["final_seeds"])
        scores = {}
        for a in adversaries:
            name, score = Path(a).parent.name.rsplit("-a", 1)[0], panel["attackers"][digest(a)]
            mean, s8 = score["success"], score["by_severity"][f"{self.grid[-1]:g}"]
            scores[name] = dict(mean=mean, s8=s8)
            print(f"{name}: success {mean:.1%} over the levels, {s8:.1%} at s_8")
        return dict(lander=lander, adversaries=adversaries, scores=scores, panel=panel)


def budget(text):
    """'1e9:2:2' -> [1000000000, 2, 2]: steps, adversaries, seeds skipped."""
    steps, count, first = (text.split(":") + ["0"])[:3]
    return [int(float(steps)), int(count), int(first)]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("round", "random", "attack"))
    parser.add_argument("--lander", type=Path, help="attack: the lander checkpoint")
    parser.add_argument("--budgets", type=budget, nargs="+", default=[budget("5e8:4")],
                        help="attack: steps:count[:first] of the adversaries")
    parser.add_argument("--seed", type=int, default=271828, help="training seed of the league")
    parser.add_argument("--name", help="campaign name (round: one-more-round, random: random-only)")
    parser.add_argument("--slots", type=int, default=8, help="jobs run at once")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="tiny budgets, never results")
    a = parser.parse_args()

    league = {}
    if a.kind == "round":
        population = [CK / "alpha_0.pt", *sorted((CK / "adversaries").glob("r*-attacker-*.pt"))]
        longer = dict(kind="one_more_round", lander=str(CK / "pi_L_10.pt"),
                      population=[str(p) for p in population[:6 if a.smoke else None]])
        league = dict(ROUND, smoke=dict(attackers=ATTACKERS, max_active_attackers=1000))
    elif a.kind == "random":
        longer, league = dict(kind="random_only"), dict(rounds=10)
    else:
        if not (a.lander and a.name):
            parser.error("attack needs --lander and --name")
        longer = dict(kind="attack", lander=str(a.lander.resolve()), budgets=a.budgets)
    a.name = a.name or longer["kind"].replace("_", "-")
    # A smoke run needs a lane for every adversary.
    run_variant(LongerTraining, a, league=dict(league, longer=longer),
                foundation=dict(training_seed=a.seed, slots=a.slots, job_timeout_hours=48,
                                smoke=dict(slots=a.slots, total_agents=64)))


if __name__ == "__main__":
    main()
