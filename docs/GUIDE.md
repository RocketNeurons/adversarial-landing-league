# The project, by hand

This guide is for someone who knows Python, PyTorch and deep reinforcement
learning, has written Gymnasium environments, and now has to work on this
project alone: read it, change it, run it, trust its numbers. It goes from the
big picture to the code, file by file, and ends with recipes for the changes
you are most likely to make.

Read sections 1 to 3 once. Use the rest as a reference.

1. [The project in one page](#1-the-project-in-one-page)
2. [Map of the repository](#2-map-of-the-repository)
3. [From Gymnasium to PufferLib](#3-from-gymnasium-to-pufferlib)
4. [The simulator](#4-the-simulator)
5. [One training job, end to end](#5-one-training-job-end-to-end)
6. [Campaigns: the foundation and the league](#6-campaigns-the-foundation-and-the-league)
7. [Recipes](#7-recipes)
8. [Running campaigns on a GPU](#8-running-campaigns-on-a-gpu)
9. [When something breaks](#9-when-something-breaks)
10. [Words used in the code](#10-words-used-in-the-code)

---

## 1. The project in one page

**The question.** The robustness of landing controllers trained with deep
reinforcement learning is improved by randomizing their training conditions,
and it is assessed by Monte Carlo testing. Can a learned adversary find
coordinated disturbances that random sampling misses, and can a lander be
trained to withstand them?

**The vehicle.** A 6-DOF model of the Apollo Lunar Module in a simulated testing
ground: a rigid 4 m cube of 10,334 kg, a throttleable main engine on a small
gimbal (its thrust always passes through the center of mass, so it cannot turn
the vehicle), sixteen on-off attitude thrusters (RCS) of 440 N, four
legs with spring-damper-friction contact. Episodes start anywhere in a cone
50 to 1000 m above the pad and end with a landing (three feet down, slow,
upright, within 15 m of the pad center), a crash or a timeout.

**The disturbances.** 25 commands per step: an external force (3), a body torque
(3), a main-engine thrust loss (1), a thrust misalignment (2), and one outage
score per thruster (16). The simulator turns them into physical effects through
filters and rate limits, and admits a thruster outage only if the remaining
thrusters keep enough torque in every direction. A single severity s in [0, 1]
scales every bound; the paper uses s in [0, 0.5] and levels s_j = j/16.

**The players.** Both are the same small recurrent network (MinGRU, 3 x 128):
- the **lander** sees 68 numbers (position, velocity, attitude, rates, actuator
  health, near-field and disturbance-observer features) and commands the main
  throttle, 16 thruster valves and 2 gimbal rates (19 actions);
- an **adversary** sees the same 68 numbers plus 13 about its own channels and
  the episode (the force, torque, thrust loss and misalignment it applies, the
  severity, the time, a thruster-outage clock) and commands the 25 disturbance
  channels. It wins when the lander fails. An 82nd number carries the outcome of
  the previous episode to the trainer, which zeroes it before the network sees it.

**The pipeline.** Everything runs as jobs launched by a campaign controller.

```
foundation (league/foundation.py)                 league (league/league.py), every round:
  stage 1  pi_0     nominal lander, native trainer      1 attack   8 new adversaries vs the champion
  stage 2  pi_S     pi_0 + random disturbances          2 rank     champion vs the whole population
  stage 3  alpha_0  first adversary vs pi_S             3 defend   a challenger trains vs the population
                                                        4 gate     promote only if clearly better
                                                      final audit: fresh adversaries, held-out cohorts, cross-play
```

**The result.** pi_S lands 99.99% of random-disturbance episodes but only 40%
against alpha_0. After ten league rounds, pi_L keeps 100% nominal success, lands
closer to the pad than pi_S and, averaged over the severity levels, lands at
least 91.9% of the episodes against each of the 85 adversaries of its league and
audits. Adversaries trained for longer than those of the league still find
weaknesses, and the worst of four brings it down to 82.2%. The league repeated
with other seeds gives the same course (Sec. 6.4).

**Where the numbers come from.** Evaluations use fixed seeds ("cohorts"): two
development cohorts for every decision during training, three held-out cohorts
for the reported numbers. Each evaluation runs 128 environments that each play
the same number of episodes (the lane quota, Sec. 5).

---

## 2. Map of the repository

```
ocean/
  planetary_landing_6dof/planetary_landing_6dof.h   THE SIMULATOR. All physics, rules, rewards, observations.
  planetary_landing_6dof/binding.c                  reads the [env] section of a config into the C struct; exports logs
  planetary_landing_6dof_adversarial/binding.c      build 1: lander + adversary (82 obs, 44 actions)
  planetary_landing_6dof_nominal/binding.c          build 2: lander only (68 obs, 19 actions), for the native trainer
patches/pufferlib.patch                             our changes to PufferLib 4.0 (Sec. 3.4)
league/                                             all the Python (Sec. 5 and 6)
  train.py         command line of one job: train or evaluate one role
  runner.py        steps the simulator with both policies, collects rollouts
  policy.py        the MinGRU network
  opponents.py     who the trained role plays against, lane by lane
  disturbances.py  the random disturbance laws
  ppo.py           GAE and the PPO update
  evaluation.py    the lane-quota evaluation
  checkpoints.py   load/save
  config.py, layout.py, seeding.py   small helpers
  jobs.py, foundation.py, league.py  the campaign controller
configs/
  env_adversarial.ini   simulator + network + PPO settings for every adversarial job
  env_nominal.ini       settings of the native trainer for pi_0
  foundation.json       the warm-up stages of the paper
  league.json           the 8-round league of the paper
  league_extension.json rounds 9 and 10 (replays rounds 1-8 from the league's stored panels)
scripts/
  setup_pufferlib.sh    fetch + patch + link (called by `make setup`)
  evaluate.py           evaluate one lander against one condition, paper protocol
  render_flight.py      the same flight as a video
  league_summary.py     promotions and audit of a league in campaigns/
  repeat_league.py      the league again with another training seed (GPU, Sec. 6.4)
  longer_training.py    one more round, training without adversaries, fresh adversaries (GPU, Sec. 6.4)
  league_swap.py        adversaries against the landers of other leagues (GPU, Sec. 6.4)
  download_checkpoints.sh   the released policies (`make checkpoints`)
  fetch_asset.sh        download one release file and check its sha256
tools/
  paper_data.py         recompute the evaluation data behind the figures (92 jobs, GPU)
  probes/               evaluation hooks that record per-episode records, full traces, channel ablations
  long_adversaries.py   Fig. 8b: two adversaries trained 1e9 more steps against pi_L^(6) (GPU)
  league_data.py        the data of the repeated leagues and the longer training, from the run records
figures/                the paper's figures (PDF, PNG) and the scripts that draw them from results/
render/                 the video renderer (raylib) and its trace tools
tests/                  unit tests and physics-rule tests (`make smoke`)
results/                the small files behind the figures and the tables of results:
  foundation/           frozen stage results (pi_0, pi_S, alpha_0)
  league/               audits after rounds 8 and 10, league progress, four fresh adversaries per audit
  leagues/              the five leagues, and their adversaries against the landers of the others
  longer_training/      landers and adversaries trained for longer
  landing/, landing_full_population/, traces/, ablation/, long_adversaries/   figure data
  transfer/             eight adversaries against nine landers at s_8 (Sec. IV.D)
  integration_step/     the landings again with a ten times finer integration step (Sec. III.G)
checkpoints/            released policies (not in git; `make checkpoints`, `make checkpoints-repeats`)
campaigns/              campaign folders (not in git); the paper's are in the release (records.tar.gz)
.deps/                  the PufferLib checkouts (not in git; `make setup`)
```

### Where to edit what

| I want to change | Edit | Then |
|---|---|---|
| vehicle constants (mass, thrust, Isp, inertia, legs) | `configs/env_adversarial.ini` [env] (values), `binding.c` (new keys) | rebuild; new campaign |
| equations of motion, integrator, contact | `planetary_landing_6dof.h`, see docs/environment.md "Dynamics" | rebuild; `make smoke` |
| what the lander observes | the observation writer in the header + sizes in both bindings + `[lander_policy] observation_size` | recipe 7.4 |
| the reward | the reward code in the header + its weights in `[env]` | recipe 7.3 |
| success / failure tests | the termination code in the header + `settle_*`, `touchdown_*` keys | rebuild |
| disturbance channels, filters, bounds | the disturbance section of the header + `adv_*` keys | recipe 7.5 |
| the thruster outage rule | the outage admission code in the header + `adv_rcs_*` keys | `pytest tests/test_environment.py` |
| random disturbance laws | `league/disturbances.py` | `pytest tests/test_disturbances.py` |
| network size or architecture | `[lander_policy]`, `[adversary_policy]` (sizes); `league/policy.py` (architecture) | recipe 7.6 |
| PPO settings | `[train]` in the env config (all jobs) or `fixed_parameters`/`defender_train` in the campaign JSON | new campaign |
| the adversary's reward | `league/runner.py` `collect()` (the `role_reward` lines) + `[adversarial]` | new campaign |
| who plays whom, mixtures | `league/opponents.py`, pool manifests written by `Foundation.pool()` | |
| league recipe (strategies, PFSP, gate, budgets) | `configs/league.json`; code in `league/league.py` | new campaign |
| a setting of the paper's league, starting from the released policies | a script like `scripts/repeat_league.py`: `run_variant()` takes the changes | |
| evaluation protocol | `league/evaluation.py`, `Foundation.evaluate()` | |

---

## 3. From Gymnasium to PufferLib

You know this Gymnasium pattern:

```python
class Lander(gym.Env):
    def reset(self, seed=None): ... return obs, info
    def step(self, action): ... return obs, reward, terminated, truncated, info
envs = gym.vector.SyncVectorEnv([make_env] * 8)
```

PufferLib does the same thing in C, for speed: one C struct holds one
environment, and a vector layer steps thousands of them in parallel threads.
This is what lets the nominal lander train at about 3.4 million steps per second
on one GPU.

### 3.1 The pieces of a C environment

In `ocean/planetary_landing_6dof/planetary_landing_6dof.h`:

| Gymnasium | C (this project) |
|---|---|
| the `Lander` object | `struct PlanetaryLanding6DOF` (aliased `Env` in binding.c): every state variable of one environment |
| `__init__(**kwargs)` | `my_init(Env*, Dict* kwargs)` in binding.c: copies each `[env]` key of the config into the struct |
| `reset()` | `c_reset(Env*)` |
| `step(action)` | `c_step(Env*)`: reads `env->actions`, writes `env->observations`, `env->rewards`, `env->terminals` |
| `info` dict | `struct Log`: counters summed over finished episodes, exported by `my_log()` |
| `render()` | `c_render(Env*)` (raylib) |

There are no return values: `c_step` writes into arrays that the vector layer
allocated once (`env->observations` points into one big shared array). An
environment that finishes an episode resets itself inside `c_step` and sets its
terminal flag, so the caller never calls reset during training.

### 3.2 The vector layer and the `_C` module

PufferLib's `src/vecenv.h` allocates `total_agents` structs, calls `my_init` on
each, and steps them with OpenMP threads. `build.sh` compiles our `binding.c`
(which includes the header and `vecenv.h`) together with PufferLib's sources
into one Python extension, `pufferlib/_C.cpython-312-x86_64-linux-gnu.so`.
From Python:

```python
from pufferlib import _C
vec = _C.create_vec(config, _C.gpu)   # config: the dict from league.config.load_config
vec.reset()
vec.obs_ptr, vec.rewards_ptr, vec.terminals_ptr   # raw addresses of the shared arrays
vec.cpu_step(actions.data_ptr())                  # one step of every environment
vec.log()             # aggregated Log of finished episodes (then cleared)
vec.log_lanes([3, 7]) # per-environment counters (our patch; used by the lane quota)
```

`league/runner.py` wraps the raw addresses as torch tensors without copying
(`cpu_tensor`), so observations appear in a tensor as soon as `cpu_step` returns.

### 3.3 Two builds from one header

`_C` holds exactly one environment, chosen at compile time. The header behaves
differently depending on macros that each build's `binding.c` defines before
including it:

| macro | adversarial build | nominal build | effect |
|---|---|---|---|
| `PL_ADVERSARIAL` | 1 | - | the 25 disturbance commands exist and the adversary's extra observations (indices 68 to 80) are written |
| `PL_OUTCOME_OBS` | 1 | - | the last observation slot carries the outcome of the episode that just ended |
| `PL_OBS_SIZE`, `PL_NUM_ATNS` | 82, 44 | 68, 19 | vector sizes |

PufferLib builds one environment at a time, so the project uses two checkouts:
`.deps/pufferlib` (adversarial build, prepared by `make setup`, used by
everything in `league/`) and `.deps/pufferlib-nominal` (nominal build, prepared
by `make build-nominal`, used only to train pi_0 with PufferLib's native CUDA
trainer). Build commands:

```bash
make build-cpu       # adversarial, CPU only: tests, evaluation, recording (seconds)
make build           # adversarial, CUDA + float precision: training on a GPU
make build-nominal   # nominal, CUDA bf16: stage 1 only
```

### 3.4 What `patches/pufferlib.patch` changes in PufferLib

We do not fork PufferLib; we pin a commit (`deps.lock`) and apply a small patch:

- `src/seed_config.h`, `src/bindings*.cu/cpp`: the `seed` of a config reaches the
  simulator as a *cohort seed*, so two jobs with the same seed see the same
  initial states in every lane (`_C.sixdof_cohort_seed_api`).
- `src/lane_log_bindings.h`, `src/vecenv.h`: `vec.log_lanes()`, per-lane episode
  counters that the lane-quota evaluation needs (`_C.lane_log_api`).
- `src/pufferlib.cu`, `pufferlib/pufferl.py`: the native trainer clears the
  recurrent memory of an environment that terminated and supports the 128-step
  memory reset in evaluation; it can start from a weight file.
- `src/kernels.cu`, `src/muon.cu`: aligned tensor offsets in the allocator (a bug fix).
- `pufferlib/sweep.py`, `config/default.ini`, `build.sh`: Protein sweep fixes,
  sweep defaults, NCCL/rpath detection, C++20.

### 3.5 C survival kit

- Everything about one environment is in the struct; `env->x` reads a field.
- `#ifdef PL_ADVERSARIAL ... #endif` code exists only in the adversarial build.
- After any change to a `.h` or `.c` file: `make build-cpu` (seconds), then
  `make smoke`. A compile error names the file and line.
- Printing: `printf("%f\n", env->vel[2]);` inside `c_step` prints for every
  environment, so guard it (`if (env == first_env)` or a step counter) and use few
  agents (`--total-agents 1`).
- Crashes (segmentation faults) almost always mean an index past the end of an
  array, most often after changing an observation size in one place but not in
  the others (recipe 7.4).

---

## 4. The simulator

The full specification (every observation index, action mapping, reward term,
rule and config key) is in [environment.md](environment.md). This section is
the tour.

**One step of `c_step`, in order:**
1. **Actions.** Read the 19 lander commands (throttle, 16 valves fire when their
   command is positive, 2 gimbal rates) and, in the adversarial build, the 25
   disturbance commands.
2. **Disturbances.** Turn the commands into physical effects, scaled by the
   episode's severity s: force and torque through first-order filters (time
   constant about 2 s), engine efficiency through a slower filter (about 5 s),
   misalignment through a rate limit (1 deg/s), thruster outages every 2 s,
   strongest score first, latched forever, and only if the outage rule admits them.
3. **Dynamics.** Fourth-order Runge-Kutta at 0.1 s: translation with gravity,
   main thrust, RCS, disturbance force and contact forces; rotation with RCS,
   disturbance and contact torques; mass flow from total thrust and Isp.
4. **Contact.** Spring-damper-friction forces at each foot; a body corner on the
   ground is a crash.
5. **Termination.** Success once three feet are down and speed, body rate and
   tilt stay under their limits for five steps within 15 m of the pad; failure if
   the first contact already exceeds those limits, on a crash, off the pad, or at
   the time limit.
6. **Reward.** Progress along a reference velocity field toward a gate above the
   pad and then down the vertical, minus propellant, control-change and
   steady-flight penalties; +1 or -1 at the end of the episode (after the
   trainer clips every reward to [-1, 1]).
7. **Observations.** Write the 68 lander values (and, in the adversarial build,
   the adversary's 13 values and the outcome slot) for the next step.

**The thruster outage rule** (paper Sec. II.C, "Fair thruster outages"). Attitude
depends on the RCS alone, so outages must never make the vehicle uncontrollable.
An outage set is admitted only if at least three thrusters remain per axis
direction and the worst-direction torque authority of the working thrusters,
computed exactly, stays at least 1.5 times the adversary's own torque bound.

---

## 5. One training job, end to end

Every training run and every evaluation is one process of `league/train.py`.
Follow one: the defender of round 3 of the league.

```
python -m league.train --config campaigns/league/configs/r03-defender-0-a0.ini \
  --train-role lander --lander-checkpoint <champion>.pt --opponent-pool campaigns/league/pools/r03-defender-0.json \
  --anchor-checkpoint <champion>.pt --timesteps 240000000 --severity-min 0 --severity-max 0.5 ...
```

1. **Config** (`config.py`). The `.ini` was written by the controller: the env
   config plus the parameters of this job. `load_config` turns it into a dict.
2. **Layout** (`layout.py`). Reads the vector sizes (68/19 lander, 82/25 adversary).
3. **Seeds** (`seeding.py`). The job's seed sets torch/numpy and the simulator's cohort.
4. **Policies** (`policy.py`, `checkpoints.py`). The lander (MinGRUPolicy) is
   loaded from the champion and set to training mode; the adversaries of the
   pool are loaded frozen.
5. **Opponents** (`opponents.py`). The pool manifest says: 25% nominal lanes,
   25% structured random lanes, 50% learned adversaries with PFSP weights. Every
   lane (environment) gets one category for the whole job, in every severity stratum.
6. **Runner** (`runner.py`). `_C.create_vec` builds 8192 environments.
   `collect(128)` plays one rollout: at each step the lander acts on its 68
   observations, the pool produces 25 disturbance commands per lane, the 44
   actions go to `vec.cpu_step` (or `gpu_step`), rewards and dones come back.
   The lander's memory is reset at the start of each rollout (every 128 steps).
7. **PPO** (`ppo.py`). GAE, then clipped PPO on whole 128-step sequences with
   early stopping on KL; the anchor (the champion) adds a retention KL term on
   nominal lanes so the challenger does not forget how to land undisturbed.
8. **Checkpoints.** Every 10 updates `lander_<step>.pt` (+ `.native.bin`) in
   `campaigns/league/checkpoints/planetary_landing_6dof_adversarial/r03-defender-0-a0/`,
   and one line per update in `training.jsonl`.

**Evaluation jobs** add `--eval-only --stochastic-lander-eval`: the same runner,
frozen policies, and `evaluation.py` instead of PPO.

**The lane quota.** Evaluating "the first 2048 episodes that finish" would favor
short episodes (early crashes). Instead every one of the 128 lanes plays exactly
`ceil(2048 / 128) = 16` episodes; the C side freezes a lane's counters at its
quota and the extra episodes of fast lanes are discarded. Same seed, same lanes,
same initial states: two landers evaluated with one seed meet the same starts.

**The memory contract.** The lander clears its memory every 128 steps, in
training and in flight alike (a lander that kept it fell from 99.8% to 18%).
Adversaries keep their memory to the end of the episode, so they can plan an
attack over the whole descent.

---

## 6. Campaigns: the foundation and the league

A campaign is a long-running controller that launches jobs, caches every result
and can be killed and relaunched at any time.

```bash
python -m league.foundation --config configs/foundation.json --name foundation
python -m league.league --config configs/league.json --name league
python -m league.league --config configs/league_extension.json --name league-extension
```

### 6.1 The campaign folder

`campaigns/<name>/` (see `league/jobs.py` docstring). The folders of the paper's campaigns, without their
checkpoints, are in `records.tar.gz` and `evaluations.tar.gz` of the release (Sec. 7.9).

| file | what to look at |
|---|---|
| `state.json` | `status` (running, complete, interrupted, needs_attention), `stage`, every job with its checkpoint and sha256, the league rounds |
| `events.jsonl` | the story: job_started, job_failed, trial_done, promotion (with the gate's reasons), stage_frozen |
| `logs/<job>-attempt-<n>.log` | first line = the exact command; then the job's output |
| `configs/`, `pools/` | the generated `.ini` and pool manifest of every job |
| `results/evals/eval-<token>-<seed>-<severity>.json` | one evaluation; the token hashes lander, opponent, env params, grid, seeds, episodes |
| `results/r<round>-defender-<block>.json` | the promotion panels: before, after, decision |
| `results/stage-*.json` | frozen foundation results |
| `final.json`, `final_metrics.csv` | the final audit |

**Caching.** A finished job is never rerun: `train()` checks `state.json`, and an
evaluation whose output file exists is read, not recomputed. Evaluations are
addressed by content (the token), so two campaigns can share an evaluation cache.

**Protocol lock.** `protocol.json` records the settings and the sha256 of every
source file. Relaunching a campaign after changing the code is refused; give the
changed code a new campaign name. This is what makes cached results trustworthy.

### 6.2 The foundation (`league/foundation.py`)

`Foundation.run()` goes through the stages listed in `run_stages`. For each:
`sweep()` runs the trials (Protein suggestions, or `fixed_parameters` for a
single fixed configuration), `run_trial()` trains and scores milestone
checkpoints with `score()`, and `finalize()` confirms the best trials on more
episodes, retrains them with new seeds and freezes one winner in
`results/stage-<stage>.json`. The paper imports stage 1 (pi_0) and runs stages 2
and 3 with fixed configurations (`configs/foundation.json`). Stage 3 also runs
a "defender response": it fine-tunes pi_S against alpha_0 to show the attack is
survivable.

### 6.3 The league (`league/league.py`)

`League.run()` loops over rounds; read it top to bottom, it is short:
`strengths()` ranks adversaries by the champion's success against them,
`train_attackers()` trains the round's eight adversaries (four strategies x two
seeds from `league.json` "attackers"), `pfsp()` picks at most 40 active
adversaries and their weights, `train()` fine-tunes the challenger, `panel()`
evaluates champion and challenger against the whole population, `promote()` is
the gate, `stop_reason()` the stopping rules, `audit()` the final audit.

**The gate in words.** The challenger is promoted when its mean success over the
population and its worst-case success both improve by more than two binomial
standard errors, and its nominal success, random success, miss distance,
touchdown speed and propellant stay within tolerances of pi_S. Every decision is
written to `events.jsonl` with its reasons.

### 6.4 After the league (`scripts/`)

Three scripts start from the released policies and answer what one league cannot.
They need `make checkpoints` and a GPU, and run as campaigns: the same cache, the
same resume, and their settings in `campaigns/<name>/settings/`.

```bash
python scripts/repeat_league.py --seed 1271828        # ten rounds and the audit with another training seed
python scripts/longer_training.py round               # an eleventh round with long budgets on both sides
python scripts/longer_training.py random              # pi_S trained as long as pi_L, without adversaries
python scripts/longer_training.py attack --lander checkpoints/pi_L_10.pt --name attack-pi_L \
    --budgets 5e8:4 1e9:2:2                           # fresh adversaries: steps, how many, seeds skipped
python scripts/league_swap.py                         # do attacks carry over? needs make checkpoints-repeats
```

`attack` uses the seeds of the audit in order, so `1e9:2:2` adds a third and a fourth fresh
adversary to the two of an audit, as in Table 8. For the final lander of a
repeated league, pass its training seed with `--seed`.

In Fig. 8c, the lander with 4.8 billion steps is the one `round` trains, and the lander with
3.4 billion is its checkpoint at step 1,006,632,960. The adversaries of 2e9 steps against pi_L are
the two that `round` trains from scratch.

| Run | Time on L40S GPUs |
|---|---|
| a repeated league | about 32 h, the four together on seven or eight GPUs |
| one more round | 11 h on two GPUs, 7.5 h of them for the lander |
| pi_S without adversaries | 2 h on one GPU |
| an adversary of 1e9 steps, of 2e9 steps | 0.5 to 1.1 h, 1.1 to 1.7 h |
| the adversaries against the landers of other leagues | 1.5 h, 28 evaluations at once |

---

## 7. Recipes

### 7.1 Build and test

```bash
make setup && make build-cpu && make smoke
```

### 7.2 Evaluate a released lander

```bash
python scripts/evaluate.py --lander checkpoints/pi_L_10.pt --opponent checkpoints/alpha_0.pt --severity 0.25 --episodes 256
python scripts/evaluate.py --lander checkpoints/pi_S.pt --opponent random --severity 0.5
python scripts/evaluate.py --lander checkpoints/pi_L_10.pt --opponent checkpoints/adversaries/fresh-r10-0.pt --severity 0.5
```

### 7.3 Change the reward

1. Find the reward code in the header (docs/environment.md, "Reward") and its
   weights in `configs/env_adversarial.ini` (`reward_*`).
2. A new weight needs a struct field, a line in `my_init` (binding.c) and a key
   in the config. Missing keys fail at `dict_get`: every key the binding reads must
   be in the config.
3. `make build-cpu && make smoke`, then a short training run on a GPU (recipe 7.8).
   Campaigns with the old reward are not comparable: use a new campaign name.

### 7.4 Add an observation

The lander's observation size appears in several places that must agree:
1. the observation writer in the header (write the new value at the end of the
   lander part, before the adversary-only values);
2. `PL_LANDER_OBS_SIZE` and `PL_OBS_SIZE` in **both** bindings
   (`ocean/planetary_landing_6dof_{adversarial,nominal}/binding.c`; in the
   nominal one `PL_OBS_SIZE` follows `PL_LANDER_OBS_SIZE`);
3. `[lander_policy] observation_size` and `[adversary_policy] observation_size`
   in `configs/env_adversarial.ini` (and `env_nominal.ini` for the native trainer);
4. `Layout.from_config` checks that the adversary sees the lander's values plus
   its own; old checkpoints no longer load (their encoder has the old input size).

### 7.5 Add or change a disturbance channel

A channel is a command (adversary action), a physical effect (header), a bound
scaled by severity (`adv_*` key), and usually an observation for the adversary.
Change the action count in both the adversarial binding and `[adversary_policy]
action_size`, update `league/layout.py` (channel indices) and
`league/disturbances.py` (what the random laws do on it).

### 7.6 Change the network

Sizes: `hidden_size` and `num_layers` in `[lander_policy]`/`[adversary_policy]`
(and `[policy]` in `env_nominal.ini`, which the native trainer of stage 1 reads).
pi_0 comes from PufferLib's native trainer, whose network is this MinGRU; a
lander with another architecture must also be trained another way in stage 1
(for example with `league.train --zero-adversary`). A different architecture:
write a class with the same methods as `MinGRUPolicy` (`initial_state`, `act`,
`evaluate_sequence`, `forward_sequence`) and select it in `make_policy`.

### 7.7 Record a flight and render a video

```bash
python scripts/render_flight.py --lander checkpoints/pi_L_10.pt --opponent checkpoints/alpha_0.pt \
    --severity 0.5 --output landing.mp4
```

The video shows the flight in the laboratory view. `--moon` shows it on the Moon, and
`--showcase` makes the video at the top of the README. The script runs the three steps of
`render/README.md`: record the flights with `tools/probes/probe_trace.py`, turn one into a
trace with `render/obs_to_trace.py`, and render it with `render/build/hd_replay`. Do them by
hand for a chosen camera or a 4K video.

### 7.8 Try a new idea, end to end

Say you change the reward. The loop that tells you whether it helped:

1. Edit, `make build-cpu && make smoke` on any machine (seconds).
2. On a GPU machine, `make build`, then one training job by hand with a small budget. Reuse a
   defender's job config and opponent pool from a league campaign: the config holds the league's PPO
   settings and the frozen reward values, the pool the same mix of opponents
   (`campaigns/league/configs/r03-defender-0-a0.ini`, `campaigns/league/pools/r03-defender-0.json`):
   ```bash
   python -m league.train --config <job.ini> --train-role lander \
       --lander-checkpoint checkpoints/pi_S.pt --anchor-checkpoint checkpoints/pi_S.pt \
       --opponent-pool <pool.json> --timesteps 50000000 --severity-min 0 --severity-max 0.5 \
       --hard-spawn-replay-probability 0.25 --hard-spawn-replay-max-chain 2 --run-name my-idea --device cuda
   ```
   Every PPO update writes one line to `training.jsonl` (losses, success rate, steps per second), next to
   the checkpoints in `<checkpoint_dir>/planetary_landing_6dof_adversarial/my-idea/`.
3. Evaluate the result and the baseline on the same development cohort, which gives both the same starts:
   ```bash
   for l in checkpoints/pi_S.pt <run_dir>/lander_<step>.pt; do
     python scripts/evaluate.py --lander $l --opponent checkpoints/alpha_0.pt --severity 0.25 --seed 72011
   done
   ```
4. Only when a change is clearly better, run it as a campaign (a new `--name`, so the protocol lock keeps old
   and new results apart), and report held-out cohorts (92011, 93020, 94038) only at the end.

### 7.9 Reproduce the paper

```bash
make eval        # one evaluation with the paper's protocol: pi_L against alpha_0 at s_8
make figures     # every figure from results/ (figures/README.md)
make paper-data  # the 92 evaluations behind the figures, from the released policies (GPU, 2 h)
```

The tables and figures of the paper are drawn from `results/`:

| Paper | Data in `results/` | Recomputed by |
|---|---|---|
| Secs. IV.A and IV.B (pi_0, pi_S, alpha_0) | `foundation/stage-*.json` | `make foundation` |
| Table 8, Figs. 5 and 6 | `league/final_round8.json`, `final_round10.json`, `league_progress.json` | `make league`, `make league-extension` |
| Table 8, fresh adversaries. Fig. 8c | `league/fresh_adversaries.json`, `longer_training/summary.json` | `scripts/longer_training.py` |
| Table 8, repeated leagues. Fig. 7a, band. Fig. 8a | `leagues/leagues.json` | `scripts/repeat_league.py` |
| Sec. IV.C, attacks that carry over to other leagues | `leagues/carry_over.json` | `scripts/league_swap.py` |
| Fig. 7 | `landing/`, `landing_full_population/` | `make paper-data` |
| Figs. 2, 3 and 9 | `traces/` | `make paper-data` |
| Fig. 8b | `long_adversaries/summary.json` | `tools/long_adversaries.py` |
| Sec. IV.D, reduced attacks and other policies | `ablation/`, `transfer/summary.json` | `make paper-data`, `scripts/evaluate.py` |
| Sec. III.G, finer integration step | `integration_step/summary.json` | `patches/integration_substeps.patch`, `scripts/evaluate.py` |

`foundation/`, `league/` and `long_adversaries/` are outputs of the campaigns. They hold the same
values as the run records of the release, with the paths of the run machine shortened to the names
of the released policies. `leagues/`, `longer_training/` and `league/fresh_adversaries.json` gather
the repeated leagues and the longer training from the same records with `tools/league_data.py`.
The stored traces keep only the observation columns that the figures read.

The campaign targets retrain everything: `make foundation` (3.4 hours on one NVIDIA L40S),
`make league` (49 hours) and `make league-extension` (19 hours), and the scripts of Sec. 6.4. The
foundation imports pi_0 from the sweep that produced it, and `configs/foundation.json` says how to
rerun that sweep as well.

The paper counts over the four leagues that ran their ten rounds: its own and the repeats with
seeds 1271828, 2271828 and 4271828. A fourth repeat (3271828) stopped in its seventh round. Its
policies and records are in the release and in `results/leagues/`, and the paper does not use it.

The finer integration step of Sec. III.G is not part of the simulator. Apply
`patches/integration_substeps.patch` to a copy of the repository, build it, and run
`PL_SUBSTEPS=10 python scripts/evaluate.py ...`: every control step of 0.1 s is then integrated in
ten Runge-Kutta steps with the commands held.

**Release v1.1.**

| File | Size | Content |
|---|---|---|
| `checkpoints.tar.gz` | 264 MB | 144 policies: pi_0, pi_S, alpha_0, the ten league policies, the 80 league adversaries, 8 fresh adversaries, the 8 adversaries of Fig. 8b, and the 35 policies and adversaries trained for longer (Fig. 8c). `manifest.json` maps each to its campaign path |
| `checkpoints-repeats.tar.gz` | 629 MB | the 342 policies of the repeated leagues |
| `records.tar.gz` | 103 MB | what the campaigns wrote while training these policies: states, events, configs, opponent pools, promotion panels, audits, training logs |
| `evaluations.tar.gz` | 508 MB | every evaluation of the paper's league (JSON with per-lane metrics) |
| `pufferlib-d21a161a.tar.gz` | 112 MB | PufferLib at the pinned commit with raylib 5.5, used by `make setup` when GitHub is unreachable |
| `landing_piL_vs_fresh_adversary_s8_{1080p,2160p}.mp4`, `trace_piL_vs_fresh_adversary_s8.bin` | 19 MB, 278 MB, 136 kB | the flight of the animation above and its trace |

Adversary files are named after the round that trained them, from `r00` (round 1) to `r09` (round
10). `fresh-r08-*` and `fresh-r10-*` attack pi_L^(8) and pi_L with the budget of an audit.
`longer_training/` has a folder for each lander of Fig. 8c, with the other adversaries trained
against it, named after their billions of steps. `repeats/seed<seed>/` holds the promoted policies
of a repeated league, so a rejected round leaves a gap, and its adversaries. The scripts check the
sha256 of every file they download against `deps.lock`. Release v1.0 has the paper's league only.

---

## 8. Running campaigns on a GPU

The paper's league ran on one NVIDIA L40S. A league round takes five to
six hours: two for the eight adversaries (four at a time), under half an hour
for the defender, the rest for evaluations.

With several GPUs, `LEAGUE_GPUS=0,1,2` gives every job to one of those that run
the fewest, and `slots` in the foundation config (`--slots` in the scripts of
Sec. 6.4) says how many jobs run at once. Jobs on the same GPU slow each other
down: with four leagues on seven or eight GPUs, the defender took up to 1.8 hours.

1. `make setup && make build` and, for stage 1, `make build-nominal`.
2. Start each campaign in a terminal multiplexer (tmux, screen) and relaunch the
   same command if it dies: a relaunch resumes from `state.json`.
3. Watch `events.jsonl` (`tail -f`) and `state.json` (`status`, `stage`).
4. `needs_attention` means the controller stopped on an error it will not retry:
   read `error` in `state.json` and the last log in `logs/`.

---

## 9. When something breaks

| Message | Cause | Fix |
|---|---|---|
| `cannot import name '_C' from 'pufferlib'` | `_C` not built, or built for another Python (its file name says which, e.g. `cpython-312`) | activate the Python you built with, or `make build-cpu` with the current one |
| `PufferLib is built for X` | `_C` holds another environment | `make build-cpu` (or `make build`) |
| `the trainer needs the float build of PufferLib` | built without `--float` | `make build` (it passes `--float`) |
| `PufferLib is not patched` | PufferLib without our patch | `make clean setup build-cpu` |
| `AssertionError` in `runner.py` on `vec.obs_size` | config sizes and binding sizes disagree | recipe 7.4 |
| `Protocol or source changed` | code changed under an existing campaign | new `--name` |
| `AssertionError` in `checkpoints.py` naming a path | a checkpoint of another environment | check the path |
| `non-finite tensor in ...` | NaN in training | the job restarts from its last checkpoint; if it repeats, lower the learning rate |
| `KeyError` in `dict_get` / segfault at start | a key the binding reads is missing from `[env]` | add the key to the config |
| `make setup` stalls or fails while fetching PufferLib, or the build fails while downloading raylib | GitHub unreachable | `make clean && PUFFERLIB_SOURCE=release make setup` (the copy in the release, with raylib) |
| `** On entry to DLASCL parameter number 4 had an illegal value`, after the tests or in a sweep log | harmless: every sweep trial reports the same cost on purpose, PufferLib's cost fit (numpy `polyfit`) fails on it and falls back to an average | nothing |

---

## 10. Words used in the code

The code is older than the paper's vocabulary; this table translates.

| paper | code |
|---|---|
| nominal lander pi_0 | stage `lander`, `self.B` ("baseline") |
| stochastic lander pi_S | stage `robust`, `self.R`, `self.P` (its parameters) |
| first adversary alpha_0 | stage `adversary`, `self.A` |
| adversary | attacker, `role="adversary"` |
| adversary population | `archive` |
| champion | `current` |
| challenger, defend step | `defender`, `r<round>-defender-<block>` |
| promoted landers | `history` |
| severity level s_j | grid point, `self.grid`; `adv_envelope_*` in the simulator |
| attack range s_8 = 0.5 | `self.S`, `attack_severity_max` |
| structured random disturbances | stochastic family `structured` |
| Ornstein-Uhlenbeck disturbances | stochastic family `combined` |
| fresh adversaries (audit) | `final-attacker-fresh-<i>` |
| promotion gate | `promote()`, `gates` in league.json |
| lane | one environment of the vector; `total_agents` lanes |
| cohort | the set of initial states given by one seed |

### Where the old scripts went

The run records of the paper's league (`records.tar.gz` of the release) come from the PufferLib fork in which
it ran, and their logs name the fork's scripts. This repository holds the same code, restructured:

| fork (tag `league-v34-steady`) | here |
|---|---|
| `scripts/train_6dof_adversarial.py` | `league/train.py` and the modules it imports |
| `scripts/bin_to_pt_inference.py` (`NativeCompatPolicy`) | `league/policy.py` (`MinGRUPolicy`) |
| `scripts/cohort_seeding.py` | `league/seeding.py` |
| `scripts/run_6dof_clean_league.py` (helpers) | `league/jobs.py` |
| `scripts/run_6dof_foundation.py` | `league/foundation.py` |
| `scripts/run_6dof_v31_league.py` + `run_6dof_v33_league.py` | `league/league.py` |
| the probes `diag34p/` and `run_paper_v34.py` | `tools/probes/`, `tools/paper_data.py` |
| `t2_long_adversary.py` (in `records/long-adversaries/`) | `tools/long_adversaries.py` |
| `config/planetary_landing_6dof_adversarial_v34.ini`, `..._v31.ini` | `configs/env_adversarial.ini`, `configs/env_nominal.ini` |
| `config/6dof_v34_foundation.json`, `6dof_v34_league.json`, `6dof_v34_league_ext.json` | `configs/foundation.json`, `league.json`, `league_extension.json` |
| environments `planetary_landing_6dof_adversarial_v31`, `planetary_landing_6dof_v31` | `planetary_landing_6dof_adversarial`, `planetary_landing_6dof_nominal` |
| the figure scripts (`scripts/fig*_v7.py`) and their data (`data/`) | `figures/scripts/`, `results/` |

The restructuring was checked bit for bit: the same evaluations give identical results, per lane, before and
after; the test suite of the fork passes on the new code.

The repeated leagues and the longer training ran from this repository. Their scripts were then rewritten on top
of `run_variant()`. Short runs of the old and the new ones give the same weights, bit for bit. The records keep
the scripts as they ran:

| in the records | here |
|---|---|
| `replicate.py`, which wrote `league-seed*/replicate/` | `scripts/repeat_league.py` |
| `special_round.py` (in `special-paper/`) | `scripts/longer_training.py round` |
| `fresh_check.py` (in `check-*/`) | `scripts/longer_training.py attack`, `random` |
| `league_swap.py` (in `league-swap/`) | `scripts/league_swap.py` |

