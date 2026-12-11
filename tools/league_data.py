#!/usr/bin/env python3
"""Assemble the data of the repeated leagues and of the longer training from the run records.

    python tools/league_data.py --records records --out runs/league_data

--records is the unpacked records.tar.gz of the release. Writes, as stored in results/:
    leagues/leagues.json           the paper's league and its four repeats: every adversary
                                   against the champion it attacked, success against the whole
                                   population at s_8, audit (Table 7, Figs. 8a and 11a)
    leagues/carry_over.json        adversaries against the landers of other leagues, as written
                                   by scripts/league_swap.py (Sec. IV.C)
    longer_training/summary.json   landers and adversaries trained for longer (Fig. 11b)
    league/fresh_adversaries.json  four fresh adversaries per audit (Table 7, last column)
Policies go by their file names in checkpoints/.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEEDS = (271828, 1271828, 2271828, 3271828, 4271828)
LEVELS = [f"{j / 16:g}" for j in range(9)]


def load(path):
    return json.loads(Path(path).read_text())


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def check(records, name):
    """{adversary job: its score against the lander it attacked} of one run of fresh adversaries."""
    run = load(records / name / "check.json")
    return dict(zip((n.removesuffix("-a0") for n in run["scores"]),
                    run["panel"]["attackers"].values()))


def one_more_round(records, lander):
    """The same for pi_L ("league") or the lander of the extra round ("special")."""
    run = load(records / "special-paper" / "special.json")
    return {Path(p).stem if "/adversaries/" in p else Path(p).parent.name.removesuffix("-a0"): score
            for p, score in zip(run["opponents"], run["panels"][lander]["attackers"].values())}


def population(folder, tag):
    """Success at s_8 over a population flight, every adversary weighted equally (Fig. 8a)."""
    episodes = load(folder / f"{tag}.probe.json")
    scored = load(folder / f"{tag}.eval.json")["episodes"]
    quota = round(scored / len({e["lane"] for e in episodes}))
    seen, landed = Counter(), defaultdict(list)
    for e in episodes:
        if seen[e["lane"]] < quota:
            seen[e["lane"]] += 1
            landed[e["opp"]].append(e["ok"])
    return mean(mean(v) for v in landed.values())


def league(records, seed):
    folder = records / f"league-seed{seed}"
    if seed == 271828:
        rounds = [r for r in load(RESULTS / "league" / "league_progress.json")["rounds"]
                  if r["blocks"]]
        panels = [r["blocks"][0]["before"]["attackers"] for r in rounds]
        final = load(RESULTS / "league" / "final_round10.json")
        later = one_more_round(records, "league")
        flights, suffix = RESULTS / "landing_full_population", "pool0.5"
    else:
        state = load(folder / "state.json")
        rounds = state["league"]["rounds"]
        names = {job["sha256"]: name for name, job in state["jobs"].items()}
        panels = [{names.get(k, "alpha_0"): v for k, v in load(p)["before"]["attackers"].items()}
                  for p in sorted((folder / "results").glob("r*-defender-0.json"))]
        final = load(folder / "final.json") if state["status"] == "complete" else None
        later = check(records, f"check-gridfinal-seed{seed}") if final else None
        flights, suffix = records / "population" / folder.name, "full0.5"
    out = dict(seed=seed, accepted=[r["accepted"] for r in rounds], rounds=[
        dict(round=k + 1, strategy=name.split("-")[2], name=name, s8=score["by_severity"]["0.5"])
        for k, panel in enumerate(panels) for name, score in panel.items()
        if name.startswith(f"r{k:02d}-")])
    if not final:  # the repeat that stopped in its seventh round
        return out
    champion = ["PS"]
    for k, accepted in enumerate(out["accepted"]):
        champion.append(f"L{k + 1}" if accepted else champion[-1])
    audit = final["policies"]["league"]
    scores = list(audit["attackers"].values())  # alpha_0, the six hardest, the two fresh
    fresh = scores[7:] + [v for k, v in later.items() if k.endswith(("fresh-2", "fresh-3"))
                          and not k.startswith("special")]
    assert len(scores) == 9 and len(fresh) == 4
    return dict(out, population_s8=[population(flights, f"{c}_{suffix}") for c in champion],
                final=dict(nominal=audit["nominal"]["success"],
                           miss_m=audit["nominal"]["success_xy_m"],
                           random=audit["stochastic"]["success"], alpha_0=scores[0]["success"],
                           hardest=min(s["success"] for s in scores[1:7]),
                           fresh=[s["success"] for s in fresh],
                           fresh_s8=[s["by_severity"]["0.5"] for s in fresh]))


def carry_over(records):
    run = load(records / "league-swap" / "swap.json")
    seed = {"paper": "271828", **{f"league-seed{s}": str(s) for s in SEEDS[1:]}}
    success = defaultdict(dict)
    for r in run["rows"]:
        adversary = r["round"], seed[r["league"]], r["adversary"]
        success[adversary][seed[r["lander_league"]]] = r["success"]
    flights = defaultdict(list)
    for r in load(records / "league-swap" / "final_landers.json"):
        fresh = "fresh-r10" if r["league"] == "paper" else "fresh"
        name = (r["name"].replace("final-attacker-fresh", fresh)
                .replace("b1000M-attacker-fresh", fresh).replace("r10-attacker-scratch-s", "2B-")
                .replace("r10-attacker-warm-s", "2B-warm-"))
        flights[seed[r["league"]], name, seed[r["target"]]].append(r["success"])
    for (own, name, other), by_seed in flights.items():
        success["final", own, name][other] = mean(by_seed)
    order = list(seed.values())
    rows = [dict(round=k, league=own, adversary=name, success={s: by[s] for s in order if s in by})
            for (k, own, name), by in success.items()]
    rows.sort(key=lambda r: (r["round"] == "final", order.index(r["league"]), r["round"],
                             r["adversary"].startswith("2B"), r["adversary"]))
    return dict(severity=run["level"], seeds=run["seeds"], episodes=run["episodes"], rows=rows)


def longer_training(records):
    """Every lander of Fig. 11b against the adversaries trained against it."""
    against = {
        "pi_L": {**check(records, "check-fresh500M-paper"), **one_more_round(records, "league")},
        "one_more_round_3.4B": check(records, "check-grid1B-paper"),
        "one_more_round_4.8B": {**check(records, "check-grid2.4B-paper"),
                                **one_more_round(records, "special")},
        "random_only": check(records, "check-random-paper")}
    jobs = {"check-attacker-fresh-": "0.5B-", "b500M-attacker-fresh-": "0.5B-",
            "b1000M-attacker-fresh-": "1B-", "b2000M-attacker-fresh-": "2B-"}
    extra = {"pi_L": {"fresh-r10-": "1B-", "final-attacker-fresh-": "1B-",
                      "r10-attacker-scratch-s": "2B-", "r10-attacker-warm-s": "2B-warm-"},
             "one_more_round_4.8B": {"special-attacker-fresh-": "1B-"}}
    rows = []
    for lander, scores in against.items():
        for name, score in scores.items():
            for prefix, short in {**jobs, **extra.get(lander, {})}.items():
                if name.startswith(prefix):
                    rows.append(dict(lander=lander, adversary=short + name.removeprefix(prefix),
                                     steps=float(short.split("B")[0]) * 1e9,
                                     mean=score["success"], by_severity=score["by_severity"]))
    rows.sort(key=lambda r: (list(against).index(r["lander"]), r["steps"], r["adversary"]))
    return dict(seeds=[92011, 93020, 94038], episodes=2048, rows=rows)


def fresh_adversaries(records):
    """pi_0, pi_S and pi_L against the four trained against pi_L, pi_L^(8) against its own."""
    round8, round10 = (load(RESULTS / "league" / f"final_round{r}.json")["policies"]
                       for r in (8, 10))

    def flown(lander, i):
        points = []
        for path in sorted((records / "table7-rows").glob(f"{lander}_fresh-{i}_*.json")):
            run, (severity, seed) = load(path), path.stem.split("_")[-2:]
            points.append(dict(seed=int(seed), severity=float(severity), episodes=run["episodes"],
                               success_rate=run["env"]["success_rate"]))
        return dict(points=points)

    later8, later10 = check(records, "check-gridround8-paper"), one_more_round(records, "league")
    audits = {"pi_0": (round10["baseline"], lambda i: flown("pi_0", i)),
              "pi_S": (round10["robust"], lambda i: flown("pi_S", i)),
              "pi_L_08": (round8["league"], lambda i: later8[f"b1000M-attacker-fresh-{i}"]),
              "pi_L_10": (round10["league"], lambda i: later10[f"final-attacker-fresh-{i}"])}
    rows = []
    for lander, (audit, later) in audits.items():
        for i, score in enumerate([*list(audit["attackers"].values())[-2:], later(2), later(3)]):
            points = [{k: p[k] for k in ("seed", "severity", "episodes", "success_rate")}
                      for p in score["points"]]
            points.sort(key=lambda p: (p["severity"], p["seed"]))
            assert len(points) == 27 and all(p["episodes"] == 2048 for p in points)
            by = {s: mean(p["success_rate"] for p in points if f"{p['severity']:g}" == s)
                  for s in LEVELS}
            rows.append(dict(lander=lander, mean=mean(by.values()), by_severity=by, points=points,
                             adversary=f"fresh-{'r08' if lander == 'pi_L_08' else 'r10'}-{i}"))
    return dict(seeds=[92011, 93020, 94038], episodes=2048, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--records", type=Path, default=Path("records"))
    parser.add_argument("--out", type=Path, default=Path("runs/league_data"))
    a = parser.parse_args()
    for name, data in (("leagues/leagues", dict(leagues=[league(a.records, s) for s in SEEDS])),
                       ("leagues/carry_over", carry_over(a.records)),
                       ("longer_training/summary", longer_training(a.records)),
                       ("league/fresh_adversaries", fresh_adversaries(a.records))):
        path = a.out / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=1) + "\n")
        print(path)


if __name__ == "__main__":
    main()
