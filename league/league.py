"""The asymmetric league (paper Sec. III.E, "League", and Sec. IV.C).

It starts from a finished foundation campaign (pi_0, pi_S, alpha_0). Each round:

  1. attack   eight new adversaries train against the frozen champion, two seeds for
              each of four strategies (configs/league.json, "attackers"): from
              scratch, warm-started from the strongest adversary in the population,
              restricted to the lower half of the severity range, and against all
              previously promoted landers at once. They join the population.
  2. rank     the champion is scored against every adversary of the population.
  3. defend   a challenger (a copy of the champion) is fine-tuned on 25% nominal
              episodes, 25% structured random disturbances and 50% adversaries
              drawn with prioritized fictitious self-play weights (pfsp below).
  4. gate     the challenger replaces the champion only if its worst-case and mean
              success over the whole population both improve by more than two
              binomial standard errors, and nominal success, random success,
              miss distance, touchdown speed and propellant stay within tolerances
              (promote below). Otherwise a second challenger trains with a new
              seed ("repair block"); if it also fails, the champion is kept.

The league stops at the round limit, after `stall_patience` rejected rounds, or when
its last `progress_window` rounds removed less than `min_failure_reduction` of the
population failure rate. The final audit then trains fresh adversaries against
the final lander, scores pi_0, pi_S and the final lander on held-out cohorts, and
records a lander x adversary cross-play matrix (final.json).

Replay: a league can re-decide the first rounds of an earlier league from that
league's stored panels (`replay_league`, `replay_rounds`), then continue with new
rounds. The 10-round paper league is the 8-round league plus two such rounds.

    python -m league.league --config configs/league.json --name league
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import copy
import csv
import json
import math
import shutil
from pathlib import Path

from league.foundation import STAGES, Foundation
from league.jobs import REPO, atomic_json, campaign_path, digest, run_campaign

LEAGUE_SOURCES = ["league/league.py"]


def failure(panel) -> float:
    """Population failure rate: 1 - mean success over the panel's adversaries."""
    attackers = list(panel["attackers"].values())
    return 1.0 - sum(a["success"] for a in attackers) / len(attackers)


def failure_ratio(before, after) -> float:
    old = failure(before)
    return failure(after) / old if old > 0 else 1.0


class League(Foundation):
    def __init__(self, cli):
        super().__init__(argparse.Namespace(config=cli.foundation_config, smoke=cli.smoke,
                                            device=cli.device, skip_build=True,
                                            name=cli.name))
        self.L = json.loads(Path(cli.config).read_text())
        if cli.smoke:
            self.L.update(self.L["smoke"])
        # The frozen foundation results are copied in once, so the league is self-contained.
        source = campaign_path(self.L["foundation_campaign"]) / "results"
        for stage in STAGES:
            target = self.root / "results" / f"stage-{stage}.json"
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(source / f"stage-{stage}.json", target)
        self.B, self.R, self.A = (self.frozen(s) for s in STAGES)  # pi_0, pi_S, alpha_0
        sources = [REPO / f for f in LEAGUE_SOURCES] + [Path(cli.config)]
        protocol = {"league": self.L, "smoke": cli.smoke,
                    "sources": {str(Path(p).resolve()): digest(p) for p in sources},
                    "frozen": {s: getattr(self, k)["sha256"] for s, k in zip(STAGES, "BRA")}}
        path = self.root / "league_protocol.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("League protocol changed. Use a new campaign name.")
        atomic_json(path, protocol)
        self.S = self.R["attack_severity_max"]  # the attack range, s_8 = 0.5 in the paper
        n = self.L["grid_points"]
        # The severity levels s_0 .. s_8.
        self.grid = [round(self.S * i / (n - 1), 6) for i in range(n)]
        self.P = self.R["parameters"]  # every league lander shares pi_S's env parameters
        # Defender fine-tuning overrides pi_S's optimizer settings with sweep 4's
        # (paper Table 6). Evaluation never reads the train section.
        self.D = copy.deepcopy(self.P)
        self.D["train"].update(self.L.get("defender_train", {}))

    # Evaluation
    def panel(self, lander, attackers, episodes, seeds=None, params=None):
        """Nominal, structured-random and per-adversary success of one lander, evaluated in
        parallel."""
        seeds = seeds or self.s["development_seeds"]
        params = params or self.P
        families = self.s["robust"]["evaluation_families"]
        jobs = {"nominal": dict(grid=[0.0]),
                "stochastic": dict(grid=self.grid, families=families)}
        jobs.update({digest(a): dict(grid=self.grid, opponent=a) for a in attackers})
        with futures.ThreadPoolExecutor(max_workers=self.s["slots"]) as pool, self.guard():
            pending = {k: pool.submit(self.evaluate, lander, params, seeds=seeds,
                                      episodes=episodes, **v)
                       for k, v in jobs.items()}
            out = {k: f.result() for k, f in pending.items()}
        return {"nominal": out.pop("nominal"), "stochastic": out.pop("stochastic"),
                "attackers": out}

    def strengths(self, lander, attackers):
        """[(success of `lander` against each adversary, adversary)], hardest first."""
        with futures.ThreadPoolExecutor(max_workers=self.s["slots"]) as pool, self.guard():
            pending = [(pool.submit(self.evaluate, lander, self.P, grid=self.grid,
                                    seeds=self.s["development_seeds"],
                                    episodes=self.L["ranking_episodes"], opponent=a), a)
                       for a in attackers]
            return sorted((f.result()["success"], a) for f, a in pending)

    def promote(self, reference, before, after):
        """The promotion gate: is `after` (challenger) better than `before` (champion)?"""
        g, reasons = self.L["gates"], []
        assert g["criterion"] == "worst_and_mean", g["criterion"]
        # 1. no regression without disturbances or under random disturbances
        for source, tol in (("nominal", g["nominal_success_tolerance"]),
                            ("stochastic", g["stochastic_success_tolerance"])):
            best = max(reference[source]["success"], before[source]["success"])
            if after[source]["success"] < best - tol:
                reasons.append(f"{source}_success_regression")
            old = {(p["seed"], p["severity"]): p["success_rate"]
                   for p in before[source]["points"]}
            if any(p["success_rate"] < old[(p["seed"], p["severity"])] - 2 * tol
                   for p in after[source]["points"]):
                reasons.append(f"{source}_point_regression")
        # 2. landing quality within tolerances of pi_S
        ref, new = reference["nominal"], after["nominal"]
        precision_limit = (ref["success_xy_m"] or 0.0) + g["precision_tolerance_m"]
        if (new["success_xy_m"] or math.inf) > precision_limit:
            reasons.append("nominal_precision_regression")
        if new["first_contact_speed"] > ref["first_contact_speed"] + g["touchdown_tolerance_mps"]:
            reasons.append("nominal_touchdown_regression")
        if new["fuel_kg"] > ref["fuel_kg"] * (1 + g["fuel_tolerance_fraction"]):
            reasons.append("nominal_fuel_regression")
        # 3. against the population: the worst case and the mean must both improve.
        #    Per-adversary regressions are recorded but do not block a promotion.
        tolerance = g["attacker_regression_tolerance"]
        gains, regressions = [], []
        for key, b in before["attackers"].items():
            a = after["attackers"][key]
            gains.append(a["success"] - b["success"])
            old = {(p["seed"], p["severity"]): p["success_rate"] for p in b["points"]}
            drops = [p for p in a["points"]
                     if p["success_rate"] < old[(p["seed"], p["severity"])] - 2 * tolerance]
            if a["success"] < b["success"] - tolerance or drops:
                points = [(p["seed"], p["severity"], old[(p["seed"], p["severity"])],
                           p["success_rate"]) for p in drops]
                regressions.append(dict(attacker=key, before=b["success"], after=a["success"],
                                        points=points))
        gain = sum(gains) / max(len(gains), 1)
        # Noise-aware margins: z binomial standard errors of the difference, never below
        # promotion_margin.
        z = g.get("noise_z", 0.0)

        def var(panel):
            n = sum(p["episodes"] for p in panel["points"])
            return max(panel["success"] * (1.0 - panel["success"]), 1.0 / n) / n
        se_mean = math.sqrt(sum(var(before["attackers"][k]) + var(after["attackers"][k])
                                for k in before["attackers"])) / max(len(gains), 1)
        mean_margin = max(g["promotion_margin"], z * se_mean)
        if gain < mean_margin:
            reasons.append("insufficient_archive_gain")
        worst_before = worst_after = worst_margin = None
        if gains:
            kb = min(before["attackers"], key=lambda k: before["attackers"][k]["success"])
            ka = min(after["attackers"], key=lambda k: after["attackers"][k]["success"])
            worst_before = before["attackers"][kb]["success"]
            worst_after = after["attackers"][ka]["success"]
            se_worst = math.sqrt(var(before["attackers"][kb]) + var(after["attackers"][ka]))
            worst_margin = max(g["promotion_margin"], z * se_worst)
            if worst_after < worst_before + worst_margin:
                reasons.append("insufficient_worst_case_gain")
        return dict(accepted=not reasons, reasons=reasons, mean_gain=gain,
                    criterion=g["criterion"], mean_margin=mean_margin, worst_margin=worst_margin,
                    worst_before=worst_before, worst_after=worst_after, regressions=regressions)

    def pfsp(self, ranked, r):
        """Prioritized fictitious self-play weights (paper Eq. 10). `ranked` is hardest first.

        At most `max_active_attackers` adversaries train the defender in a round: the
        hardest half, plus a slice of the rest that rotates every round, so beaten
        adversaries are rehearsed rather than forgotten.
        w_i = hard_fraction * (1 - p_i)^power / sum_j (1 - p_j)^power + (1 - hard_fraction) / N
        """
        spec, limit = self.L["pfsp"], self.L["max_active_attackers"]
        hard, rest = ranked[:limit // 2], ranked[limit // 2:]
        if len(ranked) > limit:
            offset = (r * (limit - limit // 2)) % len(rest)
            rest = rest[offset:] + rest[:offset]
        chosen = (hard + rest)[:limit]
        h = [(1.0 - s) ** spec["power"] for s, _ in chosen]
        total = sum(h) or 1.0
        hard = spec["hard_fraction"]
        weights = [hard * x / total + (1.0 - hard) / len(chosen) for x in h]
        return [a for _, a in chosen], weights

    # Training
    def attacker(self, key, spec, lander, history, warm, seed):
        """Train one new adversary with one of the four strategies in `spec`."""
        lander_pool = None
        if spec.get("vs_history") and len(history) > 1:
            lander_pool = self.root / "pools" / f"{key}-landers.json"
            atomic_json(lander_pool, {"checkpoints": [{"path": p, "weight": 1.0}
                                                      for p in history]})
        steps = spec.get("steps", self.L["attacker_steps"])
        return self.train(key, "adversary", steps, self.A["parameters"], seed, lander=lander,
                          adversary=warm if spec.get("warm_start") else None,
                          lander_pool=lander_pool,
                          severity_max=round(self.S * spec["severity_fraction"], 6))

    def train_attackers(self, prefix, specs, lander, history, warm, seed):
        """Train every adversary of a round. A spec with "seeds": n gives n of them (-s0, ...)."""
        runs = []
        for k, spec in enumerate(specs):
            for j in range(spec.get("seeds", 1)):
                suffix = f"-s{j}" if spec.get("seeds", 1) > 1 else ""
                runs.append((f"{prefix}-attacker-{spec['name']}{suffix}", spec,
                             seed + 101 * k + 1009 * j))
        with futures.ThreadPoolExecutor(max_workers=self.s["slots"]) as pool, self.guard():
            pending = [pool.submit(self.attacker, key, spec, lander, history, warm, s)
                       for key, spec, s in runs]
            return [f.result() for f in pending]

    # Rounds
    def replay(self, reference):
        """Re-decide the first `replay_rounds` rounds of `replay_league` with this gate, from
        its stored panels.

        Every replayed round must start from the champion this replay promoted before
        it, so its training and evaluations are exactly what this league would have run.
        Without `replay_rounds` the league starts fresh from pi_S and {alpha_0}.
        """
        if not self.L.get("replay_rounds"):
            return self.R["checkpoint"], [self.R["checkpoint"]], [self.A["checkpoint"]], []
        source = campaign_path(self.L["replay_league"]).resolve()
        prior = json.loads((source / "state.json").read_text())
        old_rounds = prior["league"]["rounds"][:self.L["replay_rounds"]]
        assert len(old_rounds) == self.L["replay_rounds"], f"{source} has too few rounds"
        current, history, archive, rounds = self.R["checkpoint"], [self.R["checkpoint"]], [], []
        for r, old in enumerate(old_rounds):
            assert old["round"] == r and old["start"] == current, f"round {r} of {source}"
            archive = list(old["archive"])
            result = dict(old, blocks=[], replayed_from=str(source),
                          source_accepted=old["accepted"])
            accepted, ratio = False, 1.0
            for block, stored_block in enumerate(old["blocks"]):
                if "checkpoint" not in stored_block:  # training failed in the source too
                    result["blocks"].append(stored_block)
                    continue
                key = f"r{r:02d}-defender-{block}"
                stored = json.loads((source / "results" / f"{key}.json").read_text())
                decision = self.promote(reference, stored["before"], stored["after"])
                result["blocks"].append(dict(checkpoint=stored_block["checkpoint"], **decision))
                if decision["accepted"]:
                    sha256 = prior["jobs"][key]["sha256"]
                    assert digest(stored_block["checkpoint"]) == sha256, stored_block
                    current = stored_block["checkpoint"]
                    history.append(current)
                    accepted, ratio = True, failure_ratio(stored["before"], stored["after"])
                    break
            # A replay that rejects a promotion of the source would need a repair block that
            # the source never trained.
            assert accepted or not old["accepted"] or len(old["blocks"]) >= self.L["repair_blocks"]
            result.update(final=current, accepted=accepted, failure_ratio=ratio)
            rounds.append(result)
            self.event("replayed_round", round=r, accepted=accepted,
                       source_accepted=old["accepted"], final=current, failure_ratio=ratio)
        return current, history, archive, rounds

    def stop_reason(self, rounds):
        """Why the league stops after `rounds` (None: continue)."""
        stall = 0
        for result in rounds:
            stall = 0 if result["accepted"] else stall + 1
        if stall >= self.L["stall_patience"]:
            return "consecutive_rejected_rounds"
        window = self.L["progress_window"]
        if len(rounds) >= window:
            remaining = math.prod(x["failure_ratio"] for x in rounds[-window:])
            if remaining > 1 - self.L["min_failure_reduction"]:
                return "insufficient_progress"
        return None

    def run(self):
        self.save(status="running", stage="league")
        league = self.state.setdefault("league", {"rounds": []})
        episodes = self.L["confirmation_episodes"]
        reference = self.panel(self.R["checkpoint"], [], episodes)  # pi_S, the quality reference
        current, history, archive, replayed = self.replay(reference)
        league["rounds"][:len(replayed)] = replayed
        league.update(current=current, history=history, archive=archive)
        self.save()
        r = len(replayed)
        while r < self.L["rounds"] and not (reason := self.stop_reason(league["rounds"][:r])):
            self.save(stage=f"round-{r}", current_lander=current)
            seed = self.s["training_seed"] + 7001 * (r + 1)
            # 1. attack: new adversaries against the champion, warm starts copy the strongest
            ranked = self.strengths(current, archive)
            warm = ranked[0][1]
            for checkpoint in self.train_attackers(f"r{r:02d}", self.L["attackers"], current,
                                                   history, warm, seed):
                if checkpoint and checkpoint not in archive:
                    archive.append(checkpoint)
            # 2. rank the whole population and pick the defender's opponents
            ranked = self.strengths(current, archive)
            active, weights = self.pfsp(ranked, r)
            round_result = dict(round=r, start=current, active=active, weights=weights,
                                archive=list(archive),
                                ranking=[dict(attacker=a, success=s) for s, a in ranked],
                                blocks=[])
            # 3-4. defend and gate, up to `repair_blocks` challengers
            accepted, ratio = False, 1.0
            before = self.panel(current, archive, episodes)  # fixed until a promotion
            for block in range(self.L["repair_blocks"]):
                key = f"r{r:02d}-defender-{block}"
                pool = self.pool(key, self.L["pool"]["nominal_weight"],
                                 self.L["pool"]["stochastic_weight"],
                                 self.s["robust"]["training_families"], learned=active,
                                 weights=weights)
                candidate = self.train(key, "lander", self.L["defender_steps"], self.D,
                                       seed + 5003 + block, lander=current, pool=pool,
                                       anchor=current, severity_max=self.S)
                if not candidate:
                    round_result["blocks"].append({"status": "training_failed"})
                    continue
                after = self.panel(candidate, archive, episodes)
                decision = self.promote(reference, before, after)
                round_result["blocks"].append(dict(checkpoint=candidate, **decision))
                atomic_json(self.root / "results" / f"{key}.json",
                            dict(before=before, after=after, decision=decision))
                self.event("promotion", round=r, block=block, **decision)
                if decision["accepted"]:
                    current = candidate
                    history.append(current)
                    accepted, ratio = True, failure_ratio(before, after)
                    break
            round_result.update(final=current, accepted=accepted, failure_ratio=ratio)
            league["rounds"][r:r + 1] = [round_result]
            league.update(current=current, history=history, archive=archive)
            self.save()
            r += 1
        if r < self.L["rounds"]:
            self.event("league_early_stop", reason=reason, rounds=r)
        self.audit(current, history, archive)

    # Final audit
    def audit(self, final, history, archive):
        """Fresh adversaries, held-out evaluation of pi_0, pi_S and the final lander,
        cross-play."""
        self.save(stage="fresh_challengers", final_lander=final)
        specs = [dict(name=f"fresh-{i}", severity_fraction=1.0,
                      steps=self.L["final_challenger_steps"])
                 for i in range(self.L["final_challengers"])]
        fresh = self.train_attackers("final", specs, final, [final], None,
                                     self.s["training_seed"] + 999331)
        fresh = [c for c in fresh if c]
        self.save(stage="final_audit", fresh_challengers=fresh)
        ranked = self.strengths(final, archive)[:self.L["audit_archive_attackers"]]
        hardest = [a for _, a in ranked]
        opponents = list(dict.fromkeys([self.A["checkpoint"]] + hardest + fresh))
        policies = {"baseline": (self.B["checkpoint"], self.B["parameters"]),
                    "robust": (self.R["checkpoint"], self.P), "league": (final, self.P)}
        result = dict(final_lander=final, history=history, archive=archive, fresh=fresh,
                      opponents=opponents, severity_grid=self.grid, policies={})
        for label, (policy, params) in policies.items():
            result["policies"][label] = self.panel(policy, opponents, self.L["final_episodes"],
                                                   seeds=self.s["final_seeds"], params=params)
        promoted = final != self.R["checkpoint"]
        result["outcome"] = "defender_promoted" if promoted else "no_promoted_defender"
        if self.L.get("crossplay"):
            self.save(stage="crossplay")
            # Reduced grid and one cohort: |landers| x |adversaries| grows quadratically.
            spec = self.L["crossplay"]
            grid = spec.get("severities", self.grid)
            seeds = self.s["development_seeds"][:spec.get("seeds", 1)]
            attackers = archive + fresh
            with futures.ThreadPoolExecutor(max_workers=self.s["slots"]) as pool, self.guard():
                pending = {(digest(d), digest(a)): pool.submit(
                               self.evaluate, d, self.P, grid=grid, seeds=seeds,
                               episodes=self.L["ranking_episodes"], opponent=a)
                           for d in history for a in attackers}
                crossplay = {}
                for (d, a), f in pending.items():
                    crossplay.setdefault(d, {})[a] = f.result()["by_severity"]
            result["crossplay"] = dict(defenders=[digest(d) for d in history], severities=grid,
                                       seeds=seeds, attackers=[digest(a) for a in attackers],
                                       success=crossplay)
        atomic_json(self.root / "final.json", result)
        rows = []
        for label, panel in result["policies"].items():
            sources = [("nominal", panel["nominal"]), ("stochastic", panel["stochastic"]),
                       *panel["attackers"].items()]
            for source, metric in sources:
                rows.extend(dict(policy=label, opponent=source, **dict(p))
                            for p in metric["points"])
        with (self.root / "final_metrics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        self.save(status="complete", stage="complete", outcome=result["outcome"])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="campaign folder under campaigns/")
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "league.json")
    parser.add_argument("--foundation-config", type=Path,
                        default=REPO / "configs" / "foundation.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny budgets to test the pipeline, never results")
    run_campaign(League, parser.parse_args())


if __name__ == "__main__":
    main()
