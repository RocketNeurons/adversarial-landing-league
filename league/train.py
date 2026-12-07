"""Train or evaluate one role (lander or adversary) against frozen opponents.

One process = one job. The campaign controller (foundation.py, league.py)
launches this module as a subprocess for every training run and evaluation,
with a generated config file and a few command-line options. You can run it by
hand too, for example to evaluate a released lander against a released
adversary at severity s_4 = 0.25 on held-out cohort 92011:

    python -m league.train --config configs/eval.ini --train-role lander --eval-only \
        --lander-checkpoint checkpoints/pi_L.pt --adversary-checkpoint checkpoints/alpha_0.pt \
        --severity-bins 1 --severity-min 0.25 --severity-max 0.25 --seed 92011 \
        --eval-episodes 2048 --stochastic-lander-eval --eval-output out.json

Who plays against whom, for the role being trained or evaluated:
    lander     exactly one of --adversary-checkpoint (one frozen adversary),
               --opponent-pool (a mixture, see opponents.py) or --zero-adversary
    adversary  exactly one of --lander-checkpoint or --lander-pool
Training writes <checkpoint_dir>/<env_name>/<run-name>/<role>_<step>.pt and a
training.jsonl log with one line per PPO update.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from pufferlib import _C

from league.checkpoints import load_role_checkpoint, resolve_path, save_checkpoint
from league.config import load_config
from league.evaluation import evaluate_lane_quota
from league.layout import Layout
from league.opponents import FrozenLanderPool, OpponentPool
from league.policy import (MinGRUPolicy, activate, assert_finite_tensors,
                           deterministic_repeatability_check, freeze, make_policy)
from league.ppo import ppo_update
from league.runner import DualPolicyRunner
from league.seeding import configure_cohort_seed, set_global_determinism


def cuda_memory_stats(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {}
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    gib = float(1024**3)
    return {
        "allocated_gib": torch.cuda.memory_allocated(device) / gib,
        "reserved_gib": torch.cuda.memory_reserved(device) / gib,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / gib,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / gib,
        "free_gib": free_bytes / gib,
        "total_gib": total_bytes / gib,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True,
                   help="experiment .ini (env, policies, PPO settings)")
    p.add_argument("--train-role", choices=("lander", "adversary"),
                   help="default: [adversarial] train_role")
    p.add_argument("--seed", type=int, help="cohort and torch seed (default: [train] seed)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    opponents = p.add_argument_group("players")
    opponents.add_argument("--lander-checkpoint", help="lander .pt or native .bin, or 'random'")
    opponents.add_argument("--lander-pool", type=Path,
                           help="JSON pool of frozen landers (adversary training)")
    opponents.add_argument("--adversary-checkpoint", help="adversary .pt")
    opponents.add_argument("--opponent-pool", type=Path,
                           help="JSON mixture of nominal, random and learned opponents")
    opponents.add_argument("--zero-adversary", action="store_true", help="no disturbance at all")
    opponents.add_argument("--stochastic-frozen", action="store_true",
                           help="sample the frozen opponent instead of using its mean action")
    run = p.add_argument_group("training")
    run.add_argument("--timesteps", type=int,
                     help="total environment steps (default: [train] total_timesteps)")
    run.add_argument("--total-agents", type=int, help="number of parallel environments")
    run.add_argument("--num-threads", type=int, help="CPU threads stepping the simulator")
    run.add_argument("--severity-min", type=float)
    run.add_argument("--severity-max", type=float)
    run.add_argument("--severity-bins", type=int,
                     help="severity strata kept present in every rollout")
    run.add_argument("--hard-spawn-replay-probability", type=float,
                     help="probability of replaying the last failed start (defender training only)")
    run.add_argument("--hard-spawn-replay-max-chain", type=int)
    run.add_argument("--anchor-checkpoint", type=Path,
                     help="frozen lander whose nominal behavior the retention term preserves")
    run.add_argument("--resume-checkpoint", type=Path,
                     help="resume the active role and its optimizer")
    run.add_argument("--run-name")
    run.add_argument("--checkpoint-interval", type=int, default=10,
                     help="PPO updates between checkpoints")
    run.add_argument("--checkpoint-steps", type=int, nargs="*", default=[],
                     help="extra checkpoints at these step counts (rounded up to whole rollouts)")
    run.add_argument("--log-interval", type=int, default=1)
    evaluation = p.add_argument_group("evaluation")
    evaluation.add_argument("--eval-only", action="store_true")
    evaluation.add_argument("--eval-episodes", type=int, default=1000)
    evaluation.add_argument("--eval-sampling", choices=("lane-quota",), default="lane-quota",
                            help="the only protocol: an equal number of episodes per lane")
    evaluation.add_argument("--stochastic-lander-eval", action="store_true",
                            help="sample the lander's actions (how it flies), "
                                 "adversaries stay deterministic")
    evaluation.add_argument("--eval-output", type=Path, help="write the evaluation JSON here")
    return p


def apply_cli(config: dict, cli: argparse.Namespace) -> None:
    """Fold the command-line overrides into the config."""
    config["base"]["cudagraphs"] = -1
    config["cudagraphs"] = -1
    env = config["env"]
    if cli.total_agents is not None:
        config["vec"]["total_agents"] = cli.total_agents
    if cli.num_threads is not None:
        config["vec"]["num_threads"] = cli.num_threads
    config["vec"]["num_buffers"] = 1
    if cli.timesteps is not None:
        config["train"]["total_timesteps"] = cli.timesteps
    if cli.severity_min is not None:
        env["adv_envelope_min"] = cli.severity_min
    if cli.severity_max is not None:
        env["adv_envelope_max"] = cli.severity_max
    if cli.severity_bins is not None:
        env["adv_envelope_bins"] = cli.severity_bins
    if cli.hard_spawn_replay_probability is not None:
        env["hard_spawn_replay_probability"] = cli.hard_spawn_replay_probability
    if cli.hard_spawn_replay_max_chain is not None:
        env["hard_spawn_replay_max_chain"] = cli.hard_spawn_replay_max_chain
    if cli.opponent_pool is not None:
        # Nominal exposure comes from explicit pool lanes; a second random nominal
        # mechanism would break the opponent x severity coverage.
        env["adv_nominal_probability"] = 0.0
    assert 1 <= int(env.get("adv_envelope_bins", 1)) <= int(config["vec"]["total_agents"])
    assert 0.0 <= float(env["adv_envelope_min"]) <= float(env["adv_envelope_max"]) <= 1.0
    assert 0.0 <= float(env.get("hard_spawn_replay_probability", 0.0)) <= 1.0
    assert int(env.get("hard_spawn_replay_max_chain", 0)) >= 0
    assert 0.0 <= float(config["train"].get("min_entropy_ratio", 0.0)) <= 1.0
    assert int(config["train"]["minibatch_size"]) >= int(config["train"]["horizon"])


def main() -> None:
    cli = build_parser().parse_args()
    config = load_config(cli.config.resolve())
    layout = Layout.from_config(config)
    apply_cli(config, cli)
    env_name = str(config["env_name"])

    train_role = cli.train_role or str(config["adversarial"]["train_role"])
    assert train_role in ("lander", "adversary"), train_role
    seed = cli.seed if cli.seed is not None else int(config["train"]["seed"])
    config["seed"] = seed
    config["train"]["seed"] = seed
    configure_cohort_seed(config, seed)
    set_global_determinism(seed)

    compiled = getattr(_C, "env_name", None)
    assert compiled == env_name, f"PufferLib is built for {compiled}: run make build-cpu"
    assert _C.precision_bytes == 4, "the trainer needs the float build of PufferLib"
    device = cli.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    assert device.type == "cuda" or not _C.gpu, "the GPU build needs --device cuda"

    # Policies
    lander_cfg = config["lander_policy"]
    lander = MinGRUPolicy(int(lander_cfg["observation_size"]), int(lander_cfg["action_size"]),
                          int(lander_cfg["hidden_size"]), int(lander_cfg["num_layers"]),
                          native_alignment=int(lander_cfg.get("checkpoint_alignment", 8)))
    lander = lander.to(device)
    adversary_cfg = config["adversary_policy"]
    adversary = make_policy(adversary_cfg, device)

    checkpoint_root = Path(str(config["checkpoint_dir"]))
    lander_value = cli.lander_checkpoint
    if lander_value is None:
        lander_value = config["adversarial"]["lander_checkpoint"]
    adversary_value = cli.adversary_checkpoint
    if adversary_value is None:
        adversary_value = config["adversarial"]["adversary_checkpoint"]
    lander_path = resolve_path(lander_value)
    adversary_path = resolve_path(adversary_value)
    opponent_pool_path = None if cli.opponent_pool is None else cli.opponent_pool.resolve()
    lander_pool_path = None if cli.lander_pool is None else cli.lander_pool.resolve()
    if train_role == "lander":
        choices = (opponent_pool_path is not None, adversary_path is not None, cli.zero_adversary)
        assert sum(choices) == 1, "one of --opponent-pool, --adversary-checkpoint, --zero-adversary"
    else:
        assert not cli.zero_adversary and not opponent_pool_path, "the adversary is the one trained"
        assert (lander_path is None) != (lander_pool_path is None), \
            "one of --lander-checkpoint, --lander-pool"
    assert lander_path or lander_pool_path or lander_value == "random", "no lander checkpoint"
    if lander_path is not None:
        load_role_checkpoint(lander, lander_path, "lander", device)
    if adversary_path is not None and Path(adversary_path).suffix == ".pt":
        # A frozen or warm-started adversary keeps the architecture it was trained with.
        saved = torch.load(adversary_path, map_location="cpu", weights_only=False)
        saved_cfg = saved.get("policy_config") if isinstance(saved, dict) else None
        keys = [k for k in ("hidden_size", "num_layers", "architecture") if k in (saved_cfg or {})]
        if any(str(saved_cfg.get(k)) != str(adversary_cfg.get(k)) for k in keys):
            adversary_cfg = dict(adversary_cfg, **{k: saved_cfg[k] for k in keys})
            config["adversary_policy"] = adversary_cfg
            adversary = make_policy(adversary_cfg, device)
    if adversary_path is not None:
        load_role_checkpoint(adversary, adversary_path, "adversary", device)

    if train_role == "lander":
        activate(lander)
        freeze(adversary)
        active_policy, partner_path = lander, opponent_pool_path or adversary_path
    else:
        freeze(lander)
        activate(adversary)
        active_policy, partner_path = adversary, lander_pool_path or lander_path

    resume_payload, resume_global_step = None, 0
    if cli.resume_checkpoint is not None:
        assert not cli.eval_only, "--resume-checkpoint is for training"
        resume_payload = load_role_checkpoint(active_policy, cli.resume_checkpoint.resolve(),
                                              train_role, device)
        assert resume_payload and "optimizer" in resume_payload, "no optimizer state to resume"
        resume_global_step = int(resume_payload.get("global_step", 0))

    agents = int(config["vec"]["total_agents"])
    lander_pool = None
    if lander_pool_path is not None:
        lander_pool = FrozenLanderPool(lander_pool_path, config, layout, agents, device, seed)
    deterministic_frozen = not cli.stochastic_frozen
    recurrent_reset_interval = int(lander_cfg.get("recurrent_reset_interval", 0))
    probe = min(32, agents)
    if train_role != "lander":
        for policy in ([lander] if lander_pool is None else lander_pool.policies):
            deterministic_repeatability_check(policy, layout.lander_obs, probe, device)
    if train_role == "lander" and adversary_path is not None:
        deterministic_repeatability_check(adversary, layout.adversary_obs, probe, device)
    opponent_pool = None
    if opponent_pool_path is not None:
        opponent_pool = OpponentPool(opponent_pool_path, config, layout, agents, device, seed)
        for policy in opponent_pool.policies:
            deterministic_repeatability_check(policy, layout.adversary_obs, probe, device)

    adversary_interval = int(config["adversary_policy"].get("recurrent_reset_interval",
                                                            recurrent_reset_interval))
    runner = DualPolicyRunner(
        config, layout, lander, None if cli.zero_adversary else adversary, device, train_role,
        deterministic_frozen, cli.zero_adversary, opponent_pool, lander_pool,
        recurrent_reset_interval, adversary_reset_interval=adversary_interval,
        stochastic_lander_eval=cli.stochastic_lander_eval)
    if lander_pool is not None:
        lander_pool.deterministic = deterministic_frozen
    if cli.anchor_checkpoint is not None:
        assert train_role == "lander" and not cli.eval_only, "the anchor is for lander training"
        runner.anchor = make_policy(lander_cfg, device)
        load_role_checkpoint(runner.anchor, cli.anchor_checkpoint, "lander", device)
        freeze(runner.anchor)
        runner.anchor_state = runner.anchor.initial_state(runner.agents, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    env = config["env"]
    print(json.dumps({
        "env": env_name, "train_role": train_role, "device": str(device),
        "vector_gpu": bool(_C.gpu), "agents": runner.agents,
        "horizon": int(config["train"]["horizon"]), "gpu_memory": cuda_memory_stats(device),
        "lander_checkpoint": None if lander_path is None else str(lander_path),
        "adversary_checkpoint": None if adversary_path is None else str(adversary_path),
        "opponent_pool": None if opponent_pool is None else opponent_pool.summary(),
        "lander_pool": None if lander_pool is None else lander_pool.summary(),
        "resume_checkpoint": (None if cli.resume_checkpoint is None
                              else str(cli.resume_checkpoint)),
        "frozen_deterministic": deterministic_frozen,
        "recurrent_reset_interval": recurrent_reset_interval,
        "severity": [env["adv_envelope_min"], env["adv_envelope_max"]],
        "nominal_probability": env["adv_nominal_probability"],
        "severity_bins": env.get("adv_envelope_bins", 1),
        "hard_spawn_replay": {
            "probability": float(env.get("hard_spawn_replay_probability", 0.0)),
            "max_chain": int(env.get("hard_spawn_replay_max_chain", 0))},
        "cudagraphs": -1,
    }, indent=2))

    # Evaluation only
    if cli.eval_only:
        try:
            result = evaluate_lane_quota(runner, cli.eval_episodes)
            if cli.eval_output is not None:
                cli.eval_output.parent.mkdir(parents=True, exist_ok=True)
                temporary = cli.eval_output.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
                os.replace(temporary, cli.eval_output)
            print(json.dumps(result, indent=2))
        finally:
            runner.close()
        return

    # Training
    train = config["train"]
    optimizer = torch.optim.Adam(active_policy.parameters(), lr=float(train["learning_rate"]),
                                 betas=(float(train["beta1"]), float(train["beta2"])),
                                 eps=float(train["eps"]))
    if resume_payload is not None and resume_payload.get("role") == train_role:
        optimizer.load_state_dict(resume_payload["optimizer"])
        if "torch_rng_state" in resume_payload:
            torch.set_rng_state(resume_payload["torch_rng_state"].cpu())
        if device.type == "cuda" and resume_payload.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all([s.cpu() for s in resume_payload["cuda_rng_state"]])

    run_dir = checkpoint_root / env_name / (cli.run_name or time.strftime("%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    log_path = run_dir / "training.jsonl"
    total_timesteps = int(train["total_timesteps"])
    horizon = int(train["horizon"])
    runner.global_step = resume_global_step
    remaining = max(total_timesteps - resume_global_step, 0)
    total_updates = math.ceil(remaining / (runner.agents * horizon))
    initial_lr = float(train["learning_rate"])
    min_lr = initial_lr * float(train["min_lr_ratio"])
    initial_entropy_coef = float(train["ent_coef"])
    min_entropy_coef = initial_entropy_coef * float(train.get("min_entropy_ratio", 0.0))
    started = time.time()
    assert all(step > 0 for step in cli.checkpoint_steps), cli.checkpoint_steps

    def checkpoint() -> Path:
        return save_checkpoint(run_dir, train_role, active_policy, optimizer, runner.global_step,
                               config, partner_path)

    try:
        for update in range(1, total_updates + 1):
            # Cosine decay of the learning rate (and of the entropy coefficient if
            # anneal_entropy), with an optional linear warm-up: a fresh Adam moves
            # every weight by about lr in its first steps, which wrecks an already
            # converged policy when fine-tuning (sweep 4, paper Sec. III.E).
            progress = min(runner.global_step / max(total_timesteps, 1), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            learning_rate = initial_lr
            if bool(train["anneal_lr"]):
                learning_rate = min_lr + (initial_lr - min_lr) * cosine
            warmup = float(train.get("lr_warmup_fraction", 0.0))
            if warmup > 0.0:
                learning_rate *= min(1.0, progress / warmup)
            optimizer.param_groups[0]["lr"] = learning_rate
            if bool(train.get("anneal_entropy", 0)):
                span = initial_entropy_coef - min_entropy_coef
                train["ent_coef"] = min_entropy_coef + span * cosine

            previous_step = runner.global_step
            batch = runner.collect(horizon)
            assert_finite_tensors(batch.values(), "rollout")
            losses = ppo_update(active_policy, optimizer, batch, config)

            if update % cli.log_interval == 0 or update == 1:
                elapsed = time.time() - started
                record = {
                    "update": update, "global_step": runner.global_step,
                    "elapsed_seconds": elapsed,
                    "steps_per_second": ((runner.global_step - resume_global_step)
                                         / max(elapsed, 1e-6)),
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "entropy_coef": float(train["ent_coef"]),
                    "role_reward_mean": float(batch["rewards"].mean()),
                    "advantage_mean": float(batch["advantages"].mean()),
                    "loss": losses, "env": dict(runner.vec.log()),
                    "gpu_memory": cuda_memory_stats(device),
                }
                with log_path.open("a") as log_file:
                    log_file.write(json.dumps(record, default=float) + "\n")
                print(json.dumps(record, default=float))

            milestone = any(previous_step < step <= runner.global_step
                            for step in cli.checkpoint_steps)
            if update % cli.checkpoint_interval == 0 or update == total_updates or milestone:
                print(f"Saved {checkpoint()}")
    except KeyboardInterrupt:
        print(f"Interrupted; saved {checkpoint()}")
        raise
    finally:
        runner.close()


if __name__ == "__main__":
    main()
