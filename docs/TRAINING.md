# Training your own league

The README has the two commands that train a league and the one that summarizes it. This page
explains what happens in between and what you can change. [GUIDE.md](GUIDE.md) goes further, down
to the code.

1. [What a league does](#1-what-a-league-does)
2. [Running it](#2-running-it)
3. [What a league writes](#3-what-a-league-writes)
4. [Reading the summary](#4-reading-the-summary)
5. [Changing the league](#5-changing-the-league)
6. [Changing the vehicle, the reward or the disturbances](#6-changing-the-vehicle-the-reward-or-the-disturbances)
7. [The warm-up and its sweeps](#7-the-warm-up-and-its-sweeps)
8. [Auditing a landing policy](#8-auditing-a-landing-policy)

## 1. What a league does

A league starts from three released policies, so you do not have to train them: the nominal policy
pi_0 (trained without disturbances), the stochastic policy pi_S (pi_0 trained on under random
disturbances) and the first adversary alpha_0 (trained against pi_S). pi_S is the first champion
and alpha_0 the first member of the population. Every round has three steps, and the league ends
with an audit:

- **attack**: new adversaries train against the champion, the best landing policy so far. The
  paper trains eight per round, two seeds for each of four strategies:
  - `scratch`: from scratch,
  - `warm`: warm-started from the strongest adversary of the population,
  - `midrange`: from scratch, restricted to the lower half of the severity range,
  - `history`: from scratch, against the earlier champions as well.
- **defend**: a challenger, a copy of the champion, trains against the whole population of
  adversaries, mixed with nominal and randomly disturbed episodes.
- **gate**: the challenger becomes the champion only if it is clearly better against the
  population and keeps the landing quality of pi_S. If it fails, a second challenger trains with
  another seed.
- **audit**: fresh adversaries that the league never saw train against the final champion.

## 2. Running it

```bash
make build                        # the simulator for CUDA
python scripts/repeat_league.py --seed 7 --name my-league --rounds 3 --slots 4
```

- On one NVIDIA L40S a round takes five to six hours: two for the eight adversaries, four at a
  time, under half an hour for the challenger, and the rest for evaluations. The ten rounds of the
  paper with their audit take about three days.
- `--slots` is the number of jobs run at once. `LEAGUE_GPUS=0,1,2,3` in front of the command gives
  every job to one of those GPUs.
- Start it in a terminal multiplexer (tmux, screen). A stopped league resumes with the same
  command, and a finished job is never run again.
- `--smoke --device cpu --slots 2` runs two rounds with tiny budgets in five minutes on a laptop.
  It checks that everything runs. Its numbers mean nothing.
- A campaign refuses to continue with other settings or other code, which is what keeps its cached
  results trustworthy. After a change, use a new `--name`.

## 3. What a league writes

Everything goes into `campaigns/<name>/`:

| File | What it holds |
|---|---|
| `state.json` | the status of the campaign and every job with its checkpoint |
| `events.jsonl` | every job started or failed, and every promotion decision with its reasons |
| `logs/<job>-attempt-<n>.log` | the exact command of a job in its first line, then its output |
| `checkpoints/` | every policy, with a `training.jsonl` that has one line per PPO update |
| `results/r<round>-defender-<n>.json` | champion and challenger against the whole population, before and after the defense |
| `final.json`, `final_metrics.csv` | the audit |
| `settings/` | the settings the campaign runs with |

Jobs are named after their round, counted from zero: `r00-attacker-scratch-s0` is the first
from-scratch adversary of round 1 and `r00-defender-0` the first challenger of that round. A status
of `needs_attention` in `state.json` means the league stopped on an error it will not retry: read
`error` there and the last log in `logs/`.

## 4. Reading the summary

```bash
python scripts/league_summary.py my-league
```

It prints one line per promotion decision, also while the league trains:

```
round  challenger  hardest adversary  population mean
    6  promoted     97.3% ->  97.9%            +0.0%
    7  rejected     97.9% ->  95.4%            +0.1%  insufficient_worst_case_gain
    7  rejected     97.9% ->  97.0%            +0.0%  insufficient_worst_case_gain
    8  promoted     84.1% ->  98.0%            +0.3%
```

- **hardest adversary**: the success of the champion against the adversary of the population that
  hurts it most, and then that of the challenger against the one that hurts it most, averaged over
  the severity levels. A low first number means the round's adversaries found something.
- **population mean**: the gain of the challenger over the champion, averaged over the population.
- **the reasons of a rejection**: `insufficient_worst_case_gain` and `insufficient_archive_gain`
  mean the challenger is not clearly better against the hardest adversary or against the population.
  `nominal_...` and `stochastic_...` mean it lost success, accuracy, touchdown speed or propellant
  without adversaries. In round 7 above the adversaries found nothing new, so there was nothing to
  gain and the champion stayed.

Then it prints the landing policy to evaluate and, once the league has finished, its audit: success
over the levels and at the strongest one against alpha_0, the hardest adversaries of the population
and the fresh adversaries (`final-attacker-fresh-*`).

## 5. Changing the league

The league reads [configs/league.json](../configs/league.json).

| To change | Edit |
|---|---|
| number of rounds | `--rounds` on the command line |
| adversaries per round and their strategies | `attackers`: one entry per strategy, with its `seeds` (adversaries of that strategy per round), `severity_fraction`, `warm_start` and `vs_history` |
| training budgets | `attacker_steps`, `defender_steps` and, for the fresh adversaries of the audit, `final_challenger_steps` |
| fresh adversaries of the audit | `final_challengers` |
| mix of nominal, random and adversary episodes of the challenger | `pool`, `pfsp` and `max_active_attackers` |
| promotion gate | `gates`, and `repair_blocks` for the number of challengers a round may train |
| stopping rules | `stall_patience`, `progress_window` and `min_failure_reduction` |
| PPO settings of the challenger | `defender_train` |
| number of severity levels | `grid_points` |

To try an idea before paying for a league, train one job by hand with a small budget and compare it
with the baseline on a development cohort: recipe 7.8 of [GUIDE.md](GUIDE.md).

## 6. Changing the vehicle, the reward or the disturbances

The simulator reads [configs/env_adversarial.ini](../configs/env_adversarial.ini) and
`configs/env_nominal.ini`.

| To change | Edit |
|---|---|
| the vehicle | mass, thrust, specific impulse, thrusters, gimbal, legs and contact in the `[env]` section of both files |
| disturbance bounds | `adv_force_max`, `adv_torque_max`, `adv_thrust_loss_max`, `adv_misalign_max_deg`, the outage keys `adv_rcs_*` and the filters `adv_*_smooth` |
| severity range | `severity_max` of the `robust` stage in `configs/foundation.json` (0.5 is s_8) |
| random disturbance laws | [league/disturbances.py](../league/disturbances.py) |
| the reward | `reward_*` and `vref_*` in both files, and recipe 7.3 of [GUIDE.md](GUIDE.md) |
| observations, disturbance channels, network | recipes 7.4 to 7.6 of [GUIDE.md](GUIDE.md) |

The released pi_S and alpha_0 belong to the released simulator. After such a change, train the
warm-up again and run the league on it.

## 7. The warm-up and its sweeps

```bash
make foundation     # pi_S and alpha_0 from pi_0, 3.4 hours on one L40S (campaigns/foundation)
make league         # eight rounds and the audit on that warm-up, about two days (campaigns/league)
```

[configs/foundation.json](../configs/foundation.json) has one block per stage: `lander` (pi_0),
`robust` (pi_S) and `adversary` (alpha_0).

- **Sweeps.** A stage trains `trials` configurations for `trial_steps` each and keeps the best. The
  first is the one in `fixed_parameters`, which holds the settings the paper found, and the others
  are proposed by PufferLib's Protein within the ranges of `space`. The released file has one trial
  per stage, so it trains the paper's settings without a sweep. Raise `trials` to sweep again.
- **pi_0.** `run_stages` lists the stages to run and `imported_stages` those taken from a file. The
  released file imports pi_0 with its reward weights (`results/foundation/stage-lander.json`), which
  take precedence over the `.ini`. A new vehicle or a new reward needs a new pi_0: add `"lander"`
  to `run_stages`, remove `imported_stages` and run `make build-nominal` first.

For other campaign names, call the controllers directly and point `foundation_campaign` in
`configs/league.json` to your warm-up:

```bash
export PYTHONPATH=$PWD:$PWD/.deps/pufferlib
python -m league.foundation --config configs/foundation.json --name my-foundation
python -m league.league --config configs/league.json --name my-league-2
```

Both take `--smoke --device cpu` for a run with tiny budgets (the smoke league expects a warm-up
named `smoke-foundation`).

## 8. Auditing a landing policy

The population only shows the weaknesses that its own adversaries found, and the audit of a league
trains two fresh adversaries. To look harder, train more of them from scratch against the frozen
policy, with the budget of a league adversary and with more:

```bash
python scripts/longer_training.py attack --name my-audit --seed 7 \
    --lander <landing policy> --budgets 5e8:2 1e9:2 2e9:2
```

Each budget is `steps:count`. The command prints the success of the policy against every new
adversary, over the levels and at s_8, on the held-out cohorts, and writes
`campaigns/my-audit/result.json`. The paper says that an adversary breaks a policy when it brings
its success at s_8 below 50%. In the paper no fresh adversary with the league budget broke the final
policy, some with two and four times that budget did, and one more round with more training on both
sides covered what they found.
