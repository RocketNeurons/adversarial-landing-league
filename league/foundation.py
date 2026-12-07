"""Warm-up stages, run before the league (paper Sec. III.E, "Warm-up").

    stage 1  lander     nominal lander pi_0, trained by PufferLib's native CUDA trainer
                        (nominal build) and swept with Protein over PPO and reward settings
    stage 2  robust     stochastic lander pi_S: pi_0 fine-tuned on 25% nominal and 75%
                        random disturbances (structured laws and Ornstein-Uhlenbeck)
    stage 3  adversary  first adversary alpha_0, trained against the frozen pi_S

Each stage runs its trials (a Protein sweep, or one fixed configuration), confirms
the best on more episodes, retrains the best configurations with new seeds and
freezes one winner in results/stage-<stage>.json before the next stage starts.
Up to `slots` training jobs run at once on one GPU, or spread over the GPUs listed in
LEAGUE_GPUS; every job is a subprocess of league.train (or of PufferLib's native
trainer for stage 1).

    python -m league.foundation --config configs/foundation.json --name foundation

Protein notes (pufferlib/sweep.py): every stage maximizes its score, and trials
report a constant cost because every trial has the same budget (Protein's cost
weighting would otherwise distort its suggestions). Trials still running are
represented by a "constant liar" placeholder observation (the median score).
"""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import configparser
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from league.jobs import (CAMPAIGNS, ENV_NAME, PUFFERLIB, REPO, Interrupted, JobFailure,
                         atomic_json, digest, finite_tree, repo_path, run_campaign, space_spec,
                         wilson)

STAGES = ("lander", "robust", "adversary")
# A campaign records the hash of every file that can change its results; relaunching
# it with different code is refused, so cached jobs are never silently reused.
SOURCE_FILES = [
    "league/train.py", "league/runner.py", "league/opponents.py", "league/disturbances.py",
    "league/ppo.py", "league/policy.py", "league/checkpoints.py", "league/evaluation.py",
    "league/config.py", "league/layout.py", "league/seeding.py", "league/jobs.py",
    "league/foundation.py",
    "ocean/planetary_landing_6dof/planetary_landing_6dof.h",
    "ocean/planetary_landing_6dof/binding.c",
    "ocean/planetary_landing_6dof_adversarial/binding.c",
    "ocean/planetary_landing_6dof_nominal/binding.c",
    "patches/pufferlib.patch",
]


class Foundation:
    def __init__(self, cli, root=None):
        self.cli = cli
        self.s = json.loads(Path(cli.config).read_text())
        if cli.smoke:
            for key, value in self.s["smoke"].items():
                if key in STAGES:
                    self.s[key].update(value)
                else:
                    self.s[key] = value
        self.root = Path(root).resolve() if root else (CAMPAIGNS / cli.name).resolve()
        if root is None and self.root.parent != CAMPAIGNS:
            raise ValueError("Name must be a single directory component")
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.stopping = threading.Event()
        self.processes = {}
        self.state_path = self.root / "state.json"
        self.state = (json.loads(self.state_path.read_text()) if self.state_path.exists() else
                      {"status": "created", "jobs": {}, "stages": {}, "active": {}})
        self.state["active"] = {}
        self.protocol = {"settings": self.s, "smoke": cli.smoke, "device": cli.device,
                         "source_hashes": {p: digest(REPO / p) for p in SOURCE_FILES + [
                             self.s["environment_config"], self.s["baseline_center_config"]]}}
        protocol_path = self.root / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != self.protocol:
            # Cached jobs must never be reused silently.
            raise ValueError("Protocol or source changed. Use a new campaign name.")
        atomic_json(protocol_path, self.protocol)
        self.protocol_digest = hashlib.sha256(
            json.dumps(self.protocol, sort_keys=True).encode()).hexdigest()
        self.env = os.environ.copy()
        self.env.update(PYTHONPATH=f"{REPO}{os.pathsep}{PUFFERLIB}", PYTHONUNBUFFERED="1",
                        OMP_NUM_THREADS="1")
        # LEAGUE_GPUS=0,1,2 spreads the jobs over these GPUs. Unset, every job sees the
        # shell's GPUs and runs on the first, as in the paper's campaigns.
        self.gpus = [g.strip() for g in os.environ.get("LEAGUE_GPUS", "").split(",") if g.strip()]
        self.gpu_jobs = dict.fromkeys(self.gpus, 0)
        self.gpu_choice = random.Random()  # placement only, never a result

    # State and subprocesses
    def save(self, **fields):
        with self.lock:
            self.state.update(fields, updated_at=time.time())
            atomic_json(self.state_path, self.state)

    def event(self, kind, **data):
        line = json.dumps(dict(time=time.time(), event=kind, **data), allow_nan=False)
        with self.lock:
            with (self.root / "events.jsonl").open("a") as f:
                f.write(line + "\n")
        print(line, flush=True)

    def execute(self, command, key, attempt, cwd=None, pythonpath=None):
        """Run one job as a subprocess with its own log; raise JobFailure on a non-zero exit."""
        if self.stopping.is_set():
            raise Interrupted("stopping")
        log = self.root / "logs" / f"{key}-attempt-{attempt}.log"
        log.parent.mkdir(exist_ok=True)
        self.event("job_started", job=key, attempt=attempt, log=str(log))
        started = time.time()
        gpu = self.take_gpu()
        try:
            with log.open("a") as f:
                f.write(json.dumps({"command": command}) + "\n")
                f.flush()
                env = dict(self.env, PYTHONPATH=str(pythonpath)) if pythonpath else self.env
                if gpu is not None:
                    env = dict(env, CUDA_VISIBLE_DEVICES=gpu)
                process = subprocess.Popen(command, cwd=cwd or REPO, env=env, stdout=f,
                                           stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            self.release_gpu(gpu)
            raise
        with self.lock:
            self.processes[key] = process
            self.state["active"][key] = dict(pid=process.pid, log=str(log), started=started)
            if gpu is not None:
                self.state["active"][key]["gpu"] = gpu
        self.save()
        try:
            while process.poll() is None:
                if self.stopping.is_set():
                    raise Interrupted("stopping")
                if time.time() - started > self.s["job_timeout_hours"] * 3600:
                    raise TimeoutError(f"Job exceeded configured timeout: {key}")
                time.sleep(2)
        except BaseException:
            self._kill(process)
            raise
        finally:
            self.release_gpu(gpu)
            with self.lock:
                self.processes.pop(key, None)
                self.state["active"].pop(key, None)
            self.save()
        if process.returncode:
            text = log.read_bytes()[-6000:].decode(errors="replace")[-3000:]
            raise JobFailure(f"Exit {process.returncode}: {text}")
        return time.time() - started

    def take_gpu(self):
        """A LEAGUE_GPUS entry among those running the fewest of this campaign's jobs, drawn at
        random so that campaigns started together do not pile onto the same GPU; None when
        LEAGUE_GPUS is unset."""
        if not self.gpus:
            return None
        with self.lock:
            fewest = min(self.gpu_jobs.values())
            gpu = self.gpu_choice.choice([g for g in self.gpus if self.gpu_jobs[g] == fewest])
            self.gpu_jobs[gpu] += 1
            return gpu

    def release_gpu(self, gpu):
        if gpu is not None:
            with self.lock:
                self.gpu_jobs[gpu] -= 1

    @staticmethod
    def _kill(process):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    @contextlib.contextmanager
    def guard(self):
        """Kill child processes before a thread pool waits for its workers."""
        try:
            yield
        except BaseException:
            self.stop_all()
            raise

    def stop_all(self):
        self.stopping.set()
        with self.lock:
            processes = list(self.processes.values())
        for process in processes:
            self._kill(process)

    # Job configs and pools
    def make_config(self, key, params, seed, threads=None):
        """Write the .ini of one training run or evaluation: the env config plus `params`.

        PPO settings come from the [train] section of the env config, not from the
        native trainer's recipe. Memory contracts (lander reset every 128 steps,
        adversary memory carried) also come from the env config.
        """
        p = configparser.ConfigParser()
        p.read([PUFFERLIB / "config" / "default.ini", repo_path(self.s["environment_config"])])
        p["base"]["checkpoint_dir"] = str(self.root / "checkpoints")
        p["vec"].update(total_agents=str(self.s["total_agents"]),
                        num_threads=str(threads or self.s["threads_per_job"]), num_buffers="1")
        if self.cli.smoke:  # tiny horizons: the lander's reset contract must equal the horizon
            p["lander_policy"]["recurrent_reset_interval"] = str(self.s["horizon"])
        # Adversary command penalties, frozen from sweep 3 (paper Table 5: c_Delta).
        p["adversarial"].update(adversary_effort_coef="0.0",
                                adversary_delta_coef="0.021949404923723534")
        p["env"]["adv_envelope_bins"] = str(self.s["severity_strata"])
        p["env"]["adv_nominal_probability"] = "0.0"
        for section, values in params.items():
            if section == "pool":
                continue
            p[section].update({k: repr(v) if isinstance(v, float) else str(v)
                               for k, v in values.items()})
        p["train"].update(seed=str(seed), horizon=str(self.s["horizon"]),
                          minibatch_size=str(self.s["minibatch_size"]))
        path = self.root / "configs" / f"{key}.ini"
        path.parent.mkdir(exist_ok=True)
        with path.open("w") as f:
            p.write(f)
        return path

    def pool(self, key, nominal, stochastic, families, learned=(), weights=None):
        """Opponent mixture manifest. The weight left after nominal and stochastic goes to
        `learned`."""
        path = self.root / "pools" / f"{key}.json"
        learned_weight = max(0.0, 1.0 - nominal - stochastic) if learned else 0.0
        atomic_json(path, {"nominal_weight": nominal, "stochastic_weight": stochastic,
                           "learned_weight": learned_weight, "stochastic_rho": .985,
                           "stochastic_sigma": .65, "stochastic_families": families,
                           "checkpoints": [{"path": str(p), "weight": float(w)} for p, w in
                                           zip(learned, weights or [1.0] * len(learned))]})
        return path

    # Training
    def train(self, key, role, steps, params, seed, *, lander="random", adversary=None,
              pool=None, anchor=None, severity_max=0.0, checkpoint_steps=None, lander_pool=None):
        """Train `role` for `steps`; cached by `key`, retried, resumed from its last checkpoint."""
        with self.lock:
            record = self.state["jobs"].setdefault(key, {"status": "pending", "attempts": []})
        if record["status"] == "complete":
            if (not Path(record["checkpoint"]).exists()
                    or digest(record["checkpoint"]) != record["sha256"]):
                raise ValueError(f"Completed checkpoint missing/corrupt: {key}")
            return record["checkpoint"]
        if record["status"] == "failed":
            return None
        for attempt in range(len(record["attempts"]), self.s["attempts_per_job"]):
            run = f"{key}-a{attempt}"
            config = self.make_config(run, params, seed + 7919 * attempt)
            directory = self.root / "checkpoints" / ENV_NAME / run
            # An adversary may face a population of frozen landers instead of one.
            partner = (["--lander-pool", str(lander_pool)] if lander_pool
                       else ["--lander-checkpoint", str(lander)])
            command = [sys.executable, "-m", "league.train", "--config", str(config),
                       "--train-role", role, *partner,
                       "--timesteps", str(steps), "--device", self.cli.device, "--run-name", run,
                       "--checkpoint-interval", str(self.s["checkpoint_interval"]),
                       "--log-interval", "1",
                       "--severity-min", "0", "--severity-max", str(severity_max)]
            if pool:
                command += ["--opponent-pool", str(pool)]
                if anchor:
                    command += ["--anchor-checkpoint", str(anchor)]
                command += ["--hard-spawn-replay-probability",
                            str(self.s["hard_spawn_replay_probability"]),
                            "--hard-spawn-replay-max-chain", "2"]
            elif adversary:
                command += ["--adversary-checkpoint", str(adversary)]
            elif role == "lander":
                command += ["--zero-adversary"]
            if role == "adversary":
                command += ["--stochastic-frozen"]   # the lander flies with sampled RCS valves
            if checkpoint_steps:
                command += ["--checkpoint-steps",
                            *map(str, sorted(set(checkpoint_steps + [steps])))]
            candidates = sorted(directory.glob(f"{role}_*.pt"))
            if candidates:
                command += ["--resume-checkpoint", str(candidates[-1])]
            try:
                elapsed = self.execute(command, key, attempt)
                candidates = sorted(directory.glob(f"{role}_*.pt"))
                if not candidates or int(candidates[-1].stem.split("_")[-1]) < steps:
                    raise JobFailure("Trainer exited without completing the requested steps")
                with self.lock:
                    record.update(status="complete", checkpoint=str(candidates[-1]),
                                  sha256=digest(candidates[-1]), parameters=params, seconds=elapsed,
                                  requested_steps=steps, directory=str(directory))
                    record["attempts"].append({"attempt": attempt, "status": "complete"})
                self.save()
                return record["checkpoint"]
            except (JobFailure, TimeoutError) as exc:
                with self.lock:
                    record["attempts"].append({"attempt": attempt, "status": "failed",
                                               "error": str(exc)[-3000:]})
                self.event("job_failed", job=key, attempt=attempt, error=str(exc)[-800:])
                self.save()
        with self.lock:
            record["status"] = "failed"
        self.save()
        return None

    # Evaluation
    def evaluate(self, lander, params, *, grid, seeds, episodes, opponent=None, families=None):
        """Lane-quota evaluation of one lander over severities x cohort seeds.

        Without `opponent` or `families` the lander flies without disturbances.
        `params` are the policy's env/train sections; the env values (e.g. the
        reference velocity field, which the lander observes) must match training.
        Results are cached under results/evals/, addressed by the content of
        everything that defines them.
        """
        env_params = {"env": dict(params.get("env", {}))}
        identity = dict(lander=digest(lander), opponent=digest(opponent) if opponent else None,
                        families=families, env=env_params, grid=list(grid), seeds=list(seeds),
                        episodes=episodes)
        token = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:18]
        points = []
        for seed in seeds:
            for severity in grid:
                key = f"eval-{token}-{seed}-{severity:g}"
                output = self.root / "results" / "evals" / f"{key}.json"
                if not output.exists():
                    output.parent.mkdir(parents=True, exist_ok=True)
                    config = self.make_config(key, env_params, seed, threads=self.s["eval_threads"])
                    command = [sys.executable, "-m", "league.train", "--config", str(config),
                               "--train-role", "lander", "--lander-checkpoint", str(lander),
                               "--eval-only", "--eval-sampling", "lane-quota",
                               "--eval-episodes", str(episodes),
                               "--total-agents", str(min(self.s["eval_agents"], episodes)),
                               "--severity-bins", "1", "--severity-min", str(severity),
                               "--severity-max", str(severity), "--device", self.cli.device,
                               "--eval-output", str(output), "--stochastic-lander-eval"]
                    if families:
                        pool = self.pool(f"eval-{token}", 0.0, 1.0, families)
                        command += ["--opponent-pool", str(pool)]
                    elif opponent:
                        command += ["--adversary-checkpoint", str(opponent)]
                    else:
                        command += ["--zero-adversary"]
                    for attempt in range(self.s["attempts_per_job"]):
                        try:
                            self.execute(command, key, attempt)
                            break
                        except (JobFailure, TimeoutError):
                            if attempt + 1 == self.s["attempts_per_job"]:
                                raise JobFailure(f"Evaluation exhausted retries: {key}")
                result = json.loads(output.read_text())
                if not finite_tree(result):
                    raise JobFailure(f"Non-finite evaluation: {output}")
                env = result["env"]
                success = env["success_rate"]
                fallback = float(self.s["pinpoint_fallback"])
                # Mean miss distance of successful landings, None when nothing landed.
                success_xy = None
                if success > 0:
                    success_xy = (env["pinpoint_m"] - fallback * (1 - success)) / success
                points.append(dict(seed=seed, severity=severity, episodes=result["episodes"],
                                   success_rate=success, landing_score=env["landing_score"],
                                   composite_m=env["composite_m"], fuel_kg=env["fuel_consumption"],
                                   success_xy_m=success_xy, crash_rate=env["crash_rate"],
                                   timeout_rate=env["timeout_rate"],
                                   first_contact_speed=env.get("first_contact_speed"),
                                   off_pad_rate=env.get("off_pad_rate")))
        episodes_total = sum(p["episodes"] for p in points)
        successes = sum(round(p["success_rate"] * p["episodes"]) for p in points)
        lcb, ucb = wilson(successes, episodes_total)
        good = [p for p in points if p["success_rate"] > 0]
        success_xy = None
        if good:
            success_xy = (sum(p["success_xy_m"] * p["success_rate"] for p in good)
                          / max(sum(p["success_rate"] for p in good), 1e-9))
        n = len(points)
        return dict(points=points, success=sum(p["success_rate"] for p in points) / n,
                    success_lcb=lcb, success_ucb=ucb,
                    worst=min(p["success_rate"] for p in points),
                    composite_m=sum(p["composite_m"] for p in points) / n,
                    landing_score=sum(p["landing_score"] for p in points) / n,
                    fuel_kg=sum(p["fuel_kg"] for p in points) / n,
                    success_xy_m=success_xy,
                    first_contact_speed=sum(p["first_contact_speed"] or 0.0 for p in points) / n,
                    by_severity={f"{s:g}": (sum(p["success_rate"] for p in points
                                                if p["severity"] == s)
                                            / sum(1 for p in points if p["severity"] == s))
                                 for s in grid})

    # Stages
    def stage_context(self, stage):
        cfg = self.s[stage]
        if stage == "lander":
            return dict(role="lander", steps=cfg["trial_steps"], severity_max=0.0, lander="random")
        lander_result = self.frozen("lander")
        if stage == "robust":
            return dict(role="lander", steps=cfg["trial_steps"], severity_max=cfg["severity_max"],
                        lander=lander_result["checkpoint"], base=lander_result)
        robust_result = self.frozen("robust")
        return dict(role="adversary", steps=cfg["trial_steps"],
                    severity_max=robust_result["attack_severity_max"],
                    lander=robust_result["checkpoint"], base=robust_result,
                    lander_base=lander_result)

    def frozen(self, stage):
        path = self.root / "results" / f"stage-{stage}.json"
        if not path.exists():
            raise JobFailure(f"Stage {stage} has no frozen result")
        result = json.loads(path.read_text())
        if digest(result["checkpoint"]) != result["sha256"]:
            raise JobFailure(f"Frozen {stage} checkpoint changed on disk")
        return result

    def import_stages(self):
        """Start from stages frozen elsewhere (the released pi_0), set in `imported_stages`.

        Each entry gives the frozen result JSON and the local checkpoint file; the
        checkpoint must have the sha256 the result records.
        """
        for stage, spec in self.s.get("imported_stages", {}).items():
            target = self.root / "results" / f"stage-{stage}.json"
            if target.exists():
                continue
            result = json.loads(repo_path(spec["result"]).read_text())
            checkpoint = repo_path(spec["checkpoint"])
            if digest(checkpoint) != result["sha256"]:
                raise ValueError(f"{checkpoint} is not the checkpoint frozen in {spec['result']}")
            result.update(checkpoint=str(checkpoint), imported_from=spec["result"])
            atomic_json(target, result)
            self.event("stage_imported", stage=stage, checkpoint=str(checkpoint))

    def stage_space(self, stage, ctx):
        cfg = self.s[stage]
        space = copy.deepcopy(cfg["space"])
        if stage == "adversary":
            # Lander rewards are clamped to [-1, 1] (native trainer contract), so the
            # failure bonus lives on that scale rather than the raw success bonus.
            bonus = ["uniform", 0.0, cfg["failure_bonus_max"]]
            space.setdefault("adversarial", {})["adversary_failure_bonus"] = bonus
        return space

    def trial_params(self, stage, ctx, suggested):
        """Suggested sweep values + frozen values from earlier stages."""
        params = copy.deepcopy(suggested)
        if stage == "robust":
            # Fine-tune from the frozen lander: keep its env settings unless this stage sweeps them.
            base = ctx["base"]["parameters"]
            params["env"] = {**base["env"], **params.get("env", {})}
            params["train"] = {**self.s["robust"]["fixed_train"], **params.get("train", {})}
        if stage == "adversary":
            # The adversary's reward is minus the lander's: use the frozen lander's env terms.
            params["env"] = dict(ctx["base"]["parameters"]["env"])
            params["train"] = {**self.s["adversary"]["fixed_train"], **params.get("train", {})}
        return params

    def center(self, stage, ctx):
        cfg = self.s[stage]
        center = copy.deepcopy(cfg["center"])
        if stage == "adversary":
            center.setdefault("adversarial", {})["adversary_failure_bonus"] = 0.0
        if stage == "robust":
            base = ctx["base"]["parameters"]["train"]
            center["train"] = {
                k: base[k] if k in base and k not in ("learning_rate", "ent_coef") else v
                for k, v in center["train"].items()}
        return center

    def native_trial(self, key, params, seed):
        """One run of PufferLib's native trainer on the nominal build (stage 1).

        Scored by the run's own native evaluation phase (landing_score), as
        PufferLib's sweep does; checkpoints are kept for confirmation.
        """
        n = self.s["native"]
        with self.lock:
            record = self.state["jobs"].setdefault(key, {"status": "pending", "attempts": []})
        if record["status"] == "complete":
            if digest(record["checkpoint"]) != record["sha256"]:
                raise ValueError(f"Completed checkpoint missing/corrupt: {key}")
            return record["result"]
        native_root = repo_path(n["root"])
        for attempt in range(len(record["attempts"]), self.s["attempts_per_job"]):
            run_dir = self.root / "native" / f"{key}-a{attempt}"
            run_seed = str(seed + 7919 * attempt)
            command = [sys.executable, "-m", "pufferlib.pufferl", "train", n["env_name"],
                       "--checkpoint-dir", str(run_dir / "checkpoints"),
                       "--log-dir", str(run_dir / "logs"),
                       # The native trainer seeds from the top-level --seed (train.seed is unused).
                       "--seed", run_seed, "--train.seed", run_seed,
                       "--train.total-timesteps", str(self.s["lander"]["trial_steps"]),
                       "--vec.num-threads", str(n["threads"])]
            for flag, value in n.get("overrides", {}).items():
                command += [flag, str(value)]
            for section, values in params.items():
                for name, value in values.items():
                    text = repr(value) if isinstance(value, float) else str(value)
                    command += [f"--{section}.{name.replace('_', '-')}", text]
            try:
                self.execute(command, key, attempt, cwd=native_root, pythonpath=native_root)
                logs = sorted((run_dir / "logs").glob("*/*.json"))
                bins = sorted((run_dir / "checkpoints").glob("*/*/*.bin"))
                if not logs or not bins:
                    raise JobFailure("Native run wrote no log/checkpoint (no finished episodes?)")
                metrics = json.loads(logs[-1].read_text())["metrics"]
                last = lambda k: float(metrics[k][-1])  # noqa: E731
                success = last("env/success_rate")
                fallback = float(self.s["pinpoint_fallback"])
                xy = None
                if success > 0:
                    xy = (last("env/pinpoint_m") - fallback * (1 - success)) / success
                nominal = dict(success=success, landing_score=last("env/landing_score"),
                               success_xy_m=xy, fuel_kg=last("env/fuel_consumption"),
                               composite_m=last("env/composite_m"), episodes=last("env/n"),
                               first_contact_speed=last("env/first_contact_speed"))
                if not finite_tree({k: v for k, v in nominal.items() if v is not None}):
                    raise JobFailure("Non-finite native metrics")
                result = dict(score=nominal["landing_score"], checkpoint=str(bins[-1]),
                              steps=int(bins[-1].stem), parameters=params, nominal=nominal,
                              seconds=last("uptime"))
                with self.lock:
                    record.update(status="complete", checkpoint=str(bins[-1]),
                                  sha256=digest(bins[-1]), result=result)
                    record["attempts"].append({"attempt": attempt, "status": "complete"})
                self.save()
                return result
            except (JobFailure, TimeoutError, KeyError, ValueError) as exc:
                with self.lock:
                    record["attempts"].append({"attempt": attempt, "status": "failed",
                                               "error": str(exc)[-3000:]})
                self.event("job_failed", job=key, attempt=attempt, error=str(exc)[-800:])
                self.save()
        with self.lock:
            record["status"] = "failed"
        self.save()
        raise JobFailure(f"Native training retries exhausted: {key}")

    def run_trial(self, stage, ctx, key, params, seed):
        """Train one configuration and score its milestone checkpoints."""
        if stage == "lander":
            return self.native_trial(key, params, seed)
        cfg = self.s[stage]
        pool = None
        checkpoint_steps = None
        if stage == "robust":
            nominal = float(params["pool"]["nominal_weight"])
            pool = self.pool(key, nominal, 1.0 - nominal, cfg["training_families"])
        if stage == "adversary":
            checkpoint_steps = [s for s in cfg["milestone_steps"] if s <= ctx["steps"]]
        checkpoint = self.train(key, ctx["role"], ctx["steps"], params, seed, lander=ctx["lander"],
                                pool=pool, anchor=ctx["lander"] if stage == "robust" else None,
                                severity_max=ctx["severity_max"], checkpoint_steps=checkpoint_steps)
        if not checkpoint:
            raise JobFailure("Training retries exhausted")
        saved = sorted(Path(checkpoint).parent.glob(f"{ctx['role']}_*.pt"),
                       key=lambda p: int(p.stem.split("_")[-1]))
        if stage == "adversary":
            milestones = []
            for target in cfg["milestone_steps"] + [ctx["steps"]]:
                match = next((p for p in saved if int(p.stem.split("_")[-1]) >= target), None)
                if match is None:
                    raise JobFailure(f"Missing checkpoint for {target}")
                if match not in milestones:
                    milestones.append(match)
        else:
            last = len(saved) - 1
            milestones = list(dict.fromkeys(saved[min(last, int(math.ceil(last * f)))]
                                            for f in cfg["milestone_fractions"]))
        scored = [dict(checkpoint=str(m), steps=int(m.stem.split("_")[-1]),
                       **self.score(stage, ctx, str(m), params, confirm=False)) for m in milestones]
        best = max(scored, key=lambda r: (r["score"], -r["steps"]))
        # Keep the milestones and the final checkpoint; drop intermediate saves.
        keep = {Path(r["checkpoint"]) for r in scored} | {Path(checkpoint)}
        for path in saved:
            if path not in keep:
                path.unlink(missing_ok=True)
        return dict(best, milestones=scored, parameters=params)

    def score(self, stage, ctx, checkpoint, params, confirm):
        """The number each stage maximizes (paper Sec. III.E, sweeps 1-3)."""
        cfg = self.s[stage]
        episodes = cfg["confirm_episodes"] if confirm else cfg["rank_episodes"]
        seeds = self.s["development_seeds"]
        if stage == "lander":
            # landing_score (paper Eq. 4): per episode
            # 1[success] (1 - 0.002 miss_m) - 0.00002 fuel_kg.
            metric = self.evaluate(checkpoint, params, grid=[0.0], seeds=seeds, episodes=episodes)
            return dict(score=metric["landing_score"], nominal=metric)
        if stage == "robust":
            nominal = self.evaluate(checkpoint, params, grid=[0.0], seeds=seeds, episodes=episodes)
            stochastic = self.evaluate(checkpoint, params, grid=cfg["grid"], seeds=seeds,
                                       episodes=episodes, families=cfg["evaluation_families"])
            base = ctx["base"]["confirmation"]
            floor = base["success"] - cfg["nominal_success_tolerance"]
            shortfall = max(0.0, floor - nominal["success"])
            # Robustness must not be bought with nominal precision or harder touchdowns.
            xy_limit = (base["success_xy_m"] or 0.0) + cfg["nominal_xy_tolerance_m"]
            xy = nominal["success_xy_m"] or self.s["pinpoint_fallback"]
            xy_excess = max(0.0, xy - xy_limit)
            td_limit = base["first_contact_speed"] + cfg["nominal_touchdown_tolerance"]
            td_excess = max(0.0, nominal["first_contact_speed"] - td_limit)
            score = (stochastic["success"] - cfg["nominal_shortfall_penalty"] * shortfall
                     - cfg["xy_excess_penalty_per_m"] * xy_excess
                     - cfg["touchdown_excess_penalty_per_mps"] * td_excess)
            return dict(score=score, nominal=nominal, stochastic=stochastic, nominal_floor=floor,
                        nominal_xy_limit=xy_limit, nominal_touchdown_limit=td_limit)
        points = cfg["grid_points"]
        grid = [round(ctx["severity_max"] * i / (points - 1), 6) for i in range(points)]
        attack = self.evaluate(ctx["lander"], ctx["base"]["parameters"], grid=grid, seeds=seeds,
                               episodes=episodes, opponent=checkpoint)
        return dict(score=1.0 - attack["success"], attack=attack, grid=grid)

    def protein(self, stage, space):
        from pufferlib.sweep import Protein
        spec = {"metric": "score", "goal": "maximize", "metric_distribution": "linear",
                "use_gpu": False, "prune_pareto": False, "downsample": 1,
                "early_stop_quantile": 0.0, "max_suggestion_cost": 1e12, **space_spec(space)}
        num = sum(len(v) for v in space.values())
        return Protein(spec, num_random_samples=max(10, 2 * num), gp_training_iter=50,
                       suggestions_per_pareto=256, use_gpu=False, prune_pareto=False)

    def sweep(self, stage, ctx):
        """Run (or resume) the trials of a stage, up to `slots` at a time."""
        import numpy as np
        import torch
        cfg = self.s[stage]
        seed = self.s["training_seed"] + 1000 * STAGES.index(stage)
        np.random.seed(seed)
        torch.manual_seed(seed)
        space = self.stage_space(stage, ctx)
        search = self.protein(stage, space)
        state = self.state["stages"].setdefault(stage, {"status": "sweep", "trials": []})
        trials = state["trials"]
        fill = {section: {} for section in space}

        def observe(record, liar=None):
            hypers = {s: {k: record["suggested"][s][k] for k in space[s]} for s in space}
            if liar is not None:
                search.observe(hypers, liar, 1.0)
            elif record["status"] == "complete":
                search.observe(hypers, record["score"], 1.0)
            else:
                vector = search.hyperparameters.from_dict(hypers)
                search.success_observations = [o for o in search.success_observations
                                               if np.linalg.norm(o["input"] - vector) > 1e-9]
                search.observe(hypers, 0.0, 1.0, is_failure=True)

        def liar():
            scores = [t["score"] for t in trials if t["status"] == "complete"]
            return float(np.median(scores)) if scores else None

        # Resume: replay observations and advance the Sobol warm-up so a restart
        # does not repeat earlier suggestions (trial 0 is the center, not Sobol).
        search.suggestion_idx = len(trials)
        if len(trials) > 1:
            search.sobol.fast_forward(min(len(trials) - 1, search.num_random_samples))
        for t in trials:
            if t["status"] in ("complete", "failed"):
                observe(t)
        running = {}
        slots = cfg.get("slots", self.s["slots"])
        with futures.ThreadPoolExecutor(max_workers=slots) as pool, self.guard():
            def submit(t):
                key = f"{stage}-trial-{t['trial']:03d}"
                params = self.trial_params(stage, ctx, t["suggested"])
                seed = self.s["training_seed"] + 7 * t["trial"] + 100003 * STAGES.index(stage)
                running[pool.submit(self.run_trial, stage, ctx, key, params, seed)] = t
                if liar() is not None and t["trial"] > 0:
                    observe(t, liar())
            for t in trials:
                if t["status"] not in ("complete", "failed"):
                    submit(t)
            while len(trials) < cfg["trials"] or running:
                while (len(running) < slots and len(trials) < cfg["trials"]
                       and not self.stopping.is_set()):
                    index = len(trials)
                    if index == 0:
                        # A fixed configuration (no sweep) replaces the sweep center when given.
                        suggested = (copy.deepcopy(cfg["fixed_parameters"])
                                     if cfg.get("fixed_parameters") else self.center(stage, ctx))
                    else:
                        try:
                            suggested = search.suggest(fill=copy.deepcopy(fill))[0]
                        except (ValueError, RuntimeError, ArithmeticError) as exc:
                            from pufferlib.sweep import Random
                            self.event("protein_fallback", stage=stage, trial=index,
                                       error=str(exc)[:300])
                            sampler = Random({"metric": "score", "goal": "maximize",
                                              **space_spec(space)})
                            suggested = sampler.suggest(fill=copy.deepcopy(fill))[0]
                    suggested = {s: {k: float(v) for k, v in kv.items()}
                                 for s, kv in suggested.items()}
                    t = dict(trial=index, suggested=suggested, status="running")
                    with self.lock:
                        trials.append(t)
                    self.save()
                    submit(t)
                if not running:
                    break
                done, _ = futures.wait(list(running), return_when=futures.FIRST_COMPLETED)
                for future in done:
                    t = running.pop(future)
                    try:
                        result = future.result()
                        detail = (self.root / "results" / "trials"
                                  / f"{stage}-trial-{t['trial']:03d}.json")
                        atomic_json(detail, result)
                        with self.lock:
                            t.update(status="complete", score=result["score"],
                                     checkpoint=result["checkpoint"], steps=result["steps"],
                                     parameters=result["parameters"],
                                     summary=self.summary(result), detail=str(detail))
                    except Interrupted:
                        raise
                    except (JobFailure, ValueError, KeyError) as exc:
                        with self.lock:
                            t.update(status="failed", error=str(exc)[-1500:])
                    observe(t)
                    self.save()
                    best = max((x["score"] for x in trials if x["status"] == "complete"),
                               default=None)
                    self.event("trial_done", stage=stage, trial=t["trial"], status=t["status"],
                               score=t.get("score"), best=best,
                               finished=sum(x["status"] in ("complete", "failed") for x in trials),
                               total=cfg["trials"])
                if self.stopping.is_set():
                    raise Interrupted("stopping")
        return [t for t in trials if t["status"] == "complete"]

    @staticmethod
    def summary(result):
        out = {}
        for name in ("nominal", "stochastic", "attack"):
            if name in result:
                m = result[name]
                out[name] = {k: m[k] for k in ("success", "success_lcb", "worst", "composite_m",
                                                "success_xy_m", "fuel_kg") if k in m}
        return out

    def finalize(self, stage, ctx, completed):
        """Confirm the top trials, re-train the best configurations with new seeds, freeze one
        winner."""
        cfg = self.s[stage]
        state = self.state["stages"][stage]
        state["status"] = "finalize"
        self.save()
        ranked = sorted(completed, key=lambda t: t["score"], reverse=True)[:cfg["confirm_top"]]
        if cfg.get("selected_trial") is not None:
            # A reviewed choice (e.g. a soft-touchdown configuration) replaces the
            # score ranking; it is still confirmed, re-seeded and gated below.
            ranked = [t for t in completed if t["trial"] == cfg["selected_trial"]]
            if not ranked:
                raise JobFailure(f"Selected trial {cfg['selected_trial']} is not a completed trial")
            state["selection"] = cfg.get("selection_reason", "selected_trial")
        with futures.ThreadPoolExecutor(max_workers=self.s["slots"]) as pool, self.guard():
            confirmations = list(pool.map(
                lambda t: dict(trial=t["trial"], checkpoint=t["checkpoint"],
                               parameters=t["parameters"],
                               **self.score(stage, ctx, t["checkpoint"], t["parameters"],
                                            confirm=True)),
                ranked))
        confirmations.sort(key=lambda c: c["score"], reverse=True)
        state["confirmations"] = confirmations
        self.save()

        top = confirmations[:cfg["reseed_top"]]
        jobs = [(c, r) for c in top for r in range(1, cfg["reseeds"] + 1)]
        extra = []
        if stage == "lander" and cfg.get("ablate_nearfield"):
            # The paper's observation ablation: the winner without the near-field inputs.
            ablated = copy.deepcopy(top[0]["parameters"])
            ablated["env"]["nearfield_obs"] = 0
            extra.append(("ablation-no-nearfield", ablated))

        def reseed(job):
            c, r = job
            key = f"{stage}-reseed-t{c['trial']:03d}-s{r}"
            result = self.run_trial(stage, ctx, key, c["parameters"],
                                    self.s["training_seed"] + 50021 * r + 13 * c["trial"])
            if digest(result["checkpoint"]) == digest(c["checkpoint"]):
                raise JobFailure(f"{key}: re-seeded run is bit-identical to the original")
            return dict(trial=c["trial"], reseed=r, checkpoint=result["checkpoint"],
                        **self.score(stage, ctx, result["checkpoint"], c["parameters"],
                                     confirm=True))

        def ablation(item):
            name, params = item
            result = self.run_trial(stage, ctx, f"{stage}-{name}", params,
                                    self.s["training_seed"] + 99991)
            return dict(name=name, checkpoint=result["checkpoint"],
                        **self.score(stage, ctx, result["checkpoint"], params, confirm=True))

        with futures.ThreadPoolExecutor(max_workers=self.s["slots"]) as pool, self.guard():
            reseed_futures = [pool.submit(reseed, j) for j in jobs]
            ablation_futures = [pool.submit(ablation, e) for e in extra]
            reseeds, failures = [], []
            for f in reseed_futures:
                try:
                    reseeds.append(f.result())
                except JobFailure as exc:
                    failures.append(str(exc)[-500:])
            ablations = [f.result() for f in ablation_futures]
        state.update(reseeds=reseeds, reseed_failures=failures, ablations=ablations)
        self.save()

        def eligible(run):
            if stage == "lander":
                return run["nominal"]["success_lcb"] >= cfg["success_lcb_floor"]
            if stage == "robust":
                return run["nominal"]["success"] >= run["nominal_floor"]
            return True

        groups = []
        for c in top:
            runs = [dict(c, reseed=0)] + [r for r in reseeds if r["trial"] == c["trial"]]
            mean = sum(r["score"] for r in runs) / len(runs)
            groups.append(dict(trial=c["trial"], parameters=c["parameters"], mean_score=mean,
                               runs=runs, eligible=[r for r in runs if eligible(r)]))
        groups.sort(key=lambda g: g["mean_score"], reverse=True)
        choice = next((g for g in groups if g["eligible"]), None)
        if choice is None:
            state["status"] = "needs_attention"
            self.save()
            raise JobFailure(f"Stage {stage}: no re-seeded top configuration passes its gate")
        winner = max(choice["eligible"], key=lambda r: r["score"])
        frozen = dict(stage=stage, trial=choice["trial"], reseed=winner["reseed"],
                      checkpoint=winner["checkpoint"], sha256=digest(winner["checkpoint"]),
                      parameters=choice["parameters"], mean_score_over_seeds=choice["mean_score"],
                      seed_scores=[r["score"] for r in choice["runs"]], confirmation=None)
        if stage == "lander":
            frozen["confirmation"] = winner["nominal"]
        elif stage == "robust":
            frozen["confirmation"] = winner["nominal"]
            frozen["stochastic"] = winner["stochastic"]
            frozen["attack_severity_max"] = self.attack_range(winner["stochastic"]["by_severity"])
        else:
            frozen["confirmation"] = winner["attack"]
            # Same lander, grid, seeds and episodes: structured random disturbances versus the
            # adversary.
            stochastic = self.evaluate(ctx["lander"], ctx["base"]["parameters"],
                                       grid=winner["grid"], seeds=self.s["development_seeds"],
                                       episodes=cfg["confirm_episodes"],
                                       families=self.s["robust"]["evaluation_families"])
            frozen["structured_stochastic_on_attack_grid"] = stochastic
            frozen["gap_vs_structured_stochastic"] = {
                s: stochastic["by_severity"][s] - v
                for s, v in winner["attack"]["by_severity"].items()}
            if cfg.get("defender_response"):
                frozen["defender_response"] = self.defender_response(ctx, winner,
                                                                     cfg["defender_response"])
        atomic_json(self.root / "results" / f"stage-{stage}.json", frozen)
        state["status"] = "frozen"
        self.save()
        self.event("stage_frozen", stage=stage, trial=frozen["trial"],
                   checkpoint=frozen["checkpoint"], mean_score=frozen["mean_score_over_seeds"])
        return frozen

    def attack_range(self, curve):
        """S = largest grid severity at which the stochastic lander keeps the success floor."""
        floor = self.s["robust"]["attack_range_success_floor"]
        ok = [float(s) for s, v in curve.items() if v >= floor]
        return max(ok) if ok else min(float(s) for s in curve if float(s) > 0)

    def revalidate_robust(self):
        """Re-score an imported stochastic lander under this campaign's environment rules.

        Imported results were measured under the source campaign's environment; the
        attack range S must come from the current one. The imported numbers are
        kept under `imported` and the same nominal-success gate applies.
        """
        frozen = self.frozen("robust")
        if frozen.get("revalidated_protocol") == self.protocol_digest:
            return frozen
        cfg, seeds = self.s["robust"], self.s["development_seeds"]
        nominal = self.evaluate(frozen["checkpoint"], frozen["parameters"], grid=[0.0],
                                seeds=seeds, episodes=cfg["confirm_episodes"])
        stochastic = self.evaluate(frozen["checkpoint"], frozen["parameters"], grid=cfg["grid"],
                                   seeds=seeds, episodes=cfg["confirm_episodes"],
                                   families=cfg["evaluation_families"])
        base = self.frozen("lander")["confirmation"]
        if nominal["success"] < base["success"] - cfg["nominal_success_tolerance"]:
            self.save(status="needs_attention")
            raise JobFailure("Imported robust lander fails the nominal gate after "
                             f"revalidation: {nominal['success']:.4f}")
        frozen.setdefault("imported", {k: frozen[k] for k in ("confirmation", "stochastic",
                                                               "attack_severity_max")})
        frozen.update(confirmation=nominal, stochastic=stochastic,
                      attack_severity_max=self.attack_range(stochastic["by_severity"]),
                      revalidated_protocol=self.protocol_digest)
        atomic_json(self.root / "results" / "stage-robust.json", frozen)
        self.event("robust_revalidated", success=stochastic["success"], nominal=nominal["success"],
                   attack_severity_max=frozen["attack_severity_max"])
        return frozen

    def defender_response(self, ctx, winner, spec):
        """Is the attack survivable? Fine-tune the stochastic lander against the frozen
        adversary (report only)."""
        params = copy.deepcopy(ctx["base"]["parameters"])
        # The fine-tuning optimizer: the learning rate of stage 2 wrecks converged landers.
        params["train"].update(spec.get("train", {}))
        key = "adversary-defender-response"
        pool = self.pool(key, spec["nominal_weight"], spec["stochastic_weight"],
                         self.s["robust"]["training_families"], learned=[winner["checkpoint"]])
        checkpoint = self.train(key, "lander", spec["steps"], params,
                                self.s["training_seed"] + 4243, lander=ctx["lander"], pool=pool,
                                anchor=ctx["lander"], severity_max=ctx["severity_max"])
        if not checkpoint:
            raise JobFailure("Defender-response training retries exhausted")
        seeds, episodes = self.s["development_seeds"], self.s["adversary"]["confirm_episodes"]
        attack = self.evaluate(checkpoint, params, grid=winner["grid"], seeds=seeds,
                               episodes=episodes, opponent=winner["checkpoint"])
        nominal = self.evaluate(checkpoint, params, grid=[0.0], seeds=seeds, episodes=episodes)
        stochastic = self.evaluate(checkpoint, params, grid=winner["grid"], seeds=seeds,
                                   episodes=episodes,
                                   families=self.s["robust"]["evaluation_families"])
        return dict(checkpoint=checkpoint, steps=spec["steps"],
                    attack_before=winner["attack"]["by_severity"], attack_after=attack,
                    nominal_after=nominal, stochastic_after=stochastic,
                    doable=attack["worst"] >= spec["success_floor"])

    # Main loop
    def preflight(self):
        """Build (unless --skip-build) and check that PufferLib holds the right environment."""
        if not self.cli.skip_build:
            backend = "--cpu" if self.cli.device == "cpu" else "--float"
            self.execute(["bash", "build.sh", ENV_NAME, backend], "build", 0, cwd=PUFFERLIB)
        cuda = "assert torch.cuda.is_available(), 'CUDA unavailable'; "
        self.execute([sys.executable, "-c",
                      "import torch; from pufferlib import _C; "
                      f"assert _C.env_name == '{ENV_NAME}', 'Wrong compiled environment'; "
                      "assert _C.precision_bytes == 4, 'Float32 build required'; "
                      + (cuda if self.cli.device == "cuda" else "")
                      + "print('preflight ok')"], "preflight", 0)

    def run(self):
        self.save(status="running", stage="preflight")
        self.preflight()
        self.import_stages()
        results = self.root / "results"
        if "lander" in self.s["run_stages"] and not (results / "stage-lander.json").exists():
            n = self.s["native"]
            native_root = repo_path(n["root"])
            self.execute([sys.executable, "-c",
                          "from pufferlib import _C; "
                          f"assert _C.env_name == '{n['env_name']}', 'wrong native build'; "
                          "print('native preflight ok')"], "native-preflight", 0,
                         cwd=native_root, pythonpath=native_root)
        for stage in STAGES:
            if stage not in self.s["run_stages"] or (results / f"stage-{stage}.json").exists():
                continue
            self.save(stage=stage)
            if stage == "adversary" and self.s["robust"].get("revalidate_imported"):
                self.revalidate_robust()
            ctx = self.stage_context(stage)
            completed = self.sweep(stage, ctx)
            if not completed:
                raise JobFailure(f"Stage {stage}: no completed trial")
            self.finalize(stage, ctx, completed)
        self.save(status="complete", stage="complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="campaign folder under campaigns/")
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "foundation.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny budgets to test the pipeline, never results")
    parser.add_argument("--skip-build", action="store_true",
                        help="use the existing PufferLib build")
    run_campaign(Foundation, parser.parse_args())


if __name__ == "__main__":
    main()
