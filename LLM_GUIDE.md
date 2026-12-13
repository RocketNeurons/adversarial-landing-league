# Guide for language-model assistants

This file is for an LLM that helps someone read, run or change this repository. It gives the facts
you need to act without exploring first. People should read [README.md](README.md) and
[docs/GUIDE.md](docs/GUIDE.md) instead.

## What the repository is

Code, policies and data of a paper on robust lunar landing. A lander policy (MinGRU, 3 x 128, PPO)
learns to land a 6-DOF vehicle while adversary policies command 25 disturbance channels: force (3),
torque (3), main-engine thrust loss (1), thrust misalignment (2) and one outage score per RCS
thruster (16). One severity s in [0, 1] scales every bound. The paper uses the levels s_j = j/16
for j = 0..8, so s_8 = 0.5.

The pipeline has two campaigns, and a third group of runs follows them.

- **Foundation**: pi_0 (nominal lander, imported from a PufferLib-native sweep), then pi_S (pi_0
  fine-tuned under random disturbances), then alpha_0 (the first adversary, trained against pi_S).
- **League**: ten rounds. Each trains 8 adversaries against the champion, then fine-tunes a
  challenger against the whole population with PFSP weights. A gate promotes the challenger. A
  final audit trains fresh adversaries and scores everything on held-out seeds.
- **After the league**: the league with four other training seeds (three finished and used by the
  paper, seed 3271828 stopped in its seventh round), one more round with long budgets, pi_S trained as long without
  adversaries, fresh adversaries of three budgets, and adversaries flown against the landers of
  other leagues. docs/GUIDE.md, section 6.4.

## Layout and data flow

```
ocean/planetary_landing_6dof/planetary_landing_6dof.h   the whole simulator (C): c_reset, c_step, c_render
ocean/planetary_landing_6dof/binding.c                  [env] config keys -> struct (my_init), logs (my_log)
ocean/planetary_landing_6dof_{adversarial,nominal}/     two builds of the same header (82 or 68 observations)
patches/pufferlib.patch                                 cohort seeds, per-lane logs, recurrent resets
league/train.py      one process = one job: train or evaluate one role against frozen opponents
league/runner.py     steps pufferlib._C with both policies, collects rollouts, resets lander memory
league/policy.py     MinGRUPolicy, native .bin weight layout, parallel scan
league/opponents.py  which opponent each lane meets (nominal / random laws / learned)
league/disturbances.py   random disturbance laws ("structured", "combined" = Ornstein-Uhlenbeck)
league/ppo.py        GAE and the clipped PPO update
league/evaluation.py lane-quota evaluation (every lane plays the same number of episodes)
league/jobs.py       campaign folder helpers, JobFailure, atomic writes
league/foundation.py Foundation: stages, sweeps, scoring, freezing, evaluate(), make_config()
league/league.py     League: rounds (attack, rank, defend, gate), stopping rules, audit, replay
scripts/evaluate.py  one evaluation with the paper's protocol (the quickest way in)
scripts/render_flight.py, league_summary.py
                     a video of one flight; promotions and audit of a league in campaigns/
scripts/repeat_league.py, longer_training.py, league_swap.py
                     the runs after the league: run_variant() in league/jobs.py changes settings of configs/
tools/paper_data.py  the 92 evaluation jobs behind the figures; tools/probes/ record per-episode data
tools/league_data.py the data of those runs in results/, from the unpacked run records
figures/scripts/     one script per figure, reading results/ only
```

The call chain of a job: `league.train.main()` -> `load_config` (config.py) -> `Layout`
(layout.py) -> policies (policy.py, checkpoints.py) -> `OpponentPool` (opponents.py) ->
`DualPolicyRunner` (runner.py) -> PPO (ppo.py) or `evaluate_lane_quota` (evaluation.py). The campaign
controllers write an .ini and an opponent-pool JSON per job and launch `python -m league.train` as
a subprocess.

## Facts that are easy to get wrong

- **Build before anything.** `pufferlib._C` holds one environment. `make build-cpu` compiles the
  adversarial one for CPU (tests, evaluation), `make build` for CUDA (training), and
  `make build-nominal` the nominal one in a second checkout (stage 1 only). Python finds PufferLib
  through `PYTHONPATH=$PWD:$PWD/.deps/pufferlib`, which the Makefile sets.
- **Observations.** Indices 0-67 are the lander's: position, velocity, reference velocity,
  quaternion, body rate, gimbal, mass, health, previous actions, actuator and measured
  accelerations, the 16 RCS health flags at 40-55, near field at 56-61, the disturbance observer
  at 62-67. Indices 68-80 are seen by the adversary only. Index 81 carries the outcome of the
  previous episode to the trainer, which zeroes it before any policy sees it. Full table:
  docs/environment.md, section 10.
- **Actions.** 19 lander actions (throttle, 16 valves, 2 gimbal rates), then 25 adversary actions
  in the same vector: force 19-21, torque 22-24, thrust loss 25, misalignment 26-27, RCS outage
  scores 28-43.
- **Memory contract.** The lander resets its recurrent state every 128 steps, in training and in
  evaluation. Adversaries keep theirs for the whole episode.
- **Seeds are cohorts.** A seed fixes the initial state of every lane. 72011 and 73020 are the
  development cohorts (used for decisions), 92011, 93020 and 94038 the held-out ones (used for
  reported numbers).
- **Lane quota.** An evaluation of N episodes on L lanes plays exactly ceil(N / L) episodes per
  lane and discards the extra episodes of fast lanes, so short (crashing) episodes are not
  over-counted.
- **Success.** Three feet down, slow, upright and settled within 15 m of the pad center. A first
  contact above the touchdown limits is a failure. In probe records, terminal raw reward > 5
  means success.
- **Names in code vs paper.** stage `lander` = pi_0, `robust` = pi_S, `adversary` = alpha_0;
  attacker = adversary; archive = adversary population; current = champion; defender = challenger;
  history = promoted landers. Adversary files `r00`..`r09` are rounds 1..10. In `longer_training/`
  the number before B is the training budget in 1e9 steps. Checkpoints written
  under the old environment name `planetary_landing_6dof_adversarial_v31` still load
  (`EARLIER_NAMES` in league/checkpoints.py).

## Files that are records: never edit them

- `configs/*.json` and `configs/*.ini`: the exact campaign settings of the paper. Change a copy
  under a new name.
- `results/`: the data of the paper. The figure scripts read it, nothing writes it.
- `checkpoints/` (downloaded, verified by `SHA256SUMS`) and the release archives.
- A campaign folder stores `protocol.json` with the sha256 of every source file. Relaunching a
  campaign after changing the code is refused ("Protocol or source changed"): use a new `--name`.

## Commands

```bash
make smoke              # setup + CPU build + tests (37 tests, under a minute after the build)
make checkpoints        # released policies into checkpoints/
make checkpoints-repeats   # also those of the repeated leagues into checkpoints/repeats/
make eval               # pi_L vs alpha_0 at s_8, 256 episodes: success 1.0, miss 3.8256 m
python scripts/evaluate.py --lander checkpoints/pi_S.pt --opponent random --severity 0.5 \
    --episodes 1024 --output out.json      # lane_metrics equal results/landing/PS_random0.5.eval.json
make figures            # every figure from results/ (matplotlib 3.8.4)
make foundation         # GPU: stages 2 and 3 (configs/foundation.json)
make league             # GPU: rounds 1-8 and the audit (configs/league.json)
make league-extension   # GPU: rounds 9-10, replaying 1-8 from the league's panels
make paper-data         # GPU: tools/paper_data.py, the data behind Figs. 2, 3, 7 and 9
LEAGUE_GPUS=0,1 python scripts/repeat_league.py --seed 1271828   # jobs spread over two GPUs
```

`python -m league.train --help` lists every option of a job. An evaluation job needs `--eval-only`,
a lander (`--lander-checkpoint` or `--lander-pool`), an opponent (`--adversary-checkpoint`,
`--opponent-pool` or `--zero-adversary`) and a severity range (`--severity-min`,
`--severity-max`, `--severity-bins`).

## Checking that a change keeps behavior

The simulator and the trainer are deterministic on the CPU for a fixed seed, thread count and
lane count. To show that a refactor changes nothing, run the same evaluation before and after and
compare the `lane_metrics` of the two JSON outputs. They must be equal, not just close. Then run
`make smoke`. For training code, run a two-update job (`--timesteps` of two rollouts,
`--checkpoint-interval 1`) on both versions and compare the saved weights and `training.jsonl`.

## Where to look for

| Question | Place |
|---|---|
| a physics rule, reward term, termination | the header; docs/environment.md has the same in words |
| why a number in the paper | results/ (docs/GUIDE.md, Sec. 7.9), then the run records in the release |
| how the gate decides | `League.promote()` and `gates` in configs/league.json |
| how opponents are mixed per lane | `OpponentPool` in league/opponents.py, pool JSONs written by `Foundation.pool()` |
| the adversary's reward | `DualPolicyRunner.collect()` in league/runner.py (`role_reward`) |
| what PufferLib was changed for | patches/pufferlib.patch, docs/GUIDE.md section 3.4 |
| an error message | docs/GUIDE.md section 9 |
