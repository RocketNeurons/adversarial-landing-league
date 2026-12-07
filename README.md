# Adversarial landing league

Code, trained policies and data of the paper *Robustifying Neural Policies for Propulsive Planetary
Landing through Population-Based Adversarial Reinforcement Learning*, by M. Leiva-Vélez,
A. Scorsoglio, N. Gaston Rozado, H. Urrutxua, V. Rodríguez-Fernández and R. Furfaro (in preparation).

A six-degree-of-freedom lunar lander learns to land with deep reinforcement learning while a
growing population of learned adversaries learns to make it fail, within a physically bounded
envelope of external loads, engine faults and thruster outages.

<p align="center"><img src="docs/media/landing.gif" width="100%" alt="The league lander landing while an adversary pushes it and switches off thrusters"></p>
<p align="center"><sub>The last seconds of a flight: the final league lander against the strongest
fresh adversary at the highest severity. Cyan arrow: the force the adversary applies. Lavender arrow
and arc: its torque. The whole flight from 870 m in 4K:
<a href="https://github.com/RocketNeurons/adversarial-landing-league/releases/download/v1.0/landing_piL_vs_fresh_adversary_s8_2160p.mp4">video</a> (278 MB).</sub></p>

## Results

Held-out evaluation of the paper (Table 7): success averaged over the severity levels s_0 to s_8,
three held-out cohorts, 2048 episodes per level. Miss: mean distance from the pad center of the
nominal landings.

| Lander | Nominal | Miss, m | Random | alpha_0 | Hardest of population | Fresh adversaries |
|---|---|---|---|---|---|---|
| pi_0, nominal | 99.8% | 1.33 | 35.0% | 11.4% | 11.1% | 11.6% |
| pi_S, stochastic | 100% | 2.23 | 99.99% | 39.7% | 70.9% | 97.4% |
| pi_L^(8), league after round 8 | 100% | 1.58 | 99.9% | 99.98% | 95.9% | 91.7% |
| pi_L, league, final | 100% | 1.50 | 99.9% | 99.97% | 91.9% | 99.8% |

pi_S, trained under random disturbances, lands 99.99% of the random episodes but 39.7% of those in
which a learned adversary with the same physical budget chooses the disturbances. After ten league
rounds the lander keeps its nominal precision and lands at least 91.9% of the episodes against every
adversary tested. The numbers are in [results/league/](results/league/) (`final_round8.json`,
`final_round10.json`).

## Check the results on a laptop

Linux, Python 3.12, a C compiler. No GPU needed.

```bash
pip install -r requirements.txt   # PyTorch 2.10 or 2.11
make smoke                        # PufferLib at the pinned commit + our patch, CPU build, 34 tests
make checkpoints                  # the 105 released policies (192 MB), checked against SHA256SUMS
```

The Protein sweep test prints a few `DLASCL ... illegal value` lines from LAPACK after the test
summary. They are expected and do not fail the test.

**One evaluation with the protocol of the paper** (10 s): the final lander against alpha_0 at the
highest severity, 256 episodes.

```bash
make eval
```
```
  "success_rate": 1.0,
  "miss_m_successful": 3.8255822751671076,
  "propellant_kg": 454.43989181518555,
```

**A stored result of the paper, recomputed bit for bit** (2 min). This is pi_S under random
disturbances at s_8, 1024 episodes of the first held-out cohort. The run behind Fig. 8 recorded
it in [results/landing/PS_random0.5.eval.json](results/landing/PS_random0.5.eval.json), with 1022
landings. Every one of the 128 lanes gives the same metrics again, to the last bit.

```bash
python scripts/evaluate.py --lander checkpoints/pi_S.pt --opponent random --severity 0.5 \
    --episodes 1024 --output out.json
python -c "import json; f = lambda p: json.load(open(p))['lane_metrics']; \
print(f('out.json') == f('results/landing/PS_random0.5.eval.json'))"     # True
```

**Every figure of the paper, redrawn from [results/](results/)** (45 s):

```bash
make figures     # figures/*.pdf; figures/README.md maps each figure to its script and data
```

## Where the numbers come from

The tables and figures of the paper are drawn from [results/](results/).

- `results/foundation/`, `results/league/` and `results/long_adversaries/` are outputs of the
  campaigns. They hold the same values as the run records of the release (`records.tar.gz`); only
  the paths of the run machine were shortened to the names of the released policies.
- `results/landing/`, `results/landing_full_population/`, `results/traces/` and
  `results/ablation/` are the evaluations behind the figures, which `make paper-data` recomputes
  from the released policies with [tools/paper_data.py](tools/paper_data.py).

| Paper | Data | Recomputed by |
|---|---|---|
| Secs. IV.A and IV.B (pi_0, pi_S, alpha_0) | `results/foundation/stage-*.json` | `make foundation` |
| Table 7, Fig. 6 | `results/league/final_round8.json`, `final_round10.json`, `final_metrics_*.csv` | `make league`, `make league-extension` |
| Fig. 7 | `results/league/league_progress.json` (the rounds and promotion panels of the league) | `make league`, `make league-extension` |
| Fig. 8 | `results/landing/`, `results/landing_full_population/` | `make paper-data` |
| Figs. 2, 3, 9 | `results/traces/` | `make paper-data` |
| Fig. 10 | `results/long_adversaries/summary.json` | `python tools/long_adversaries.py` |
| Fig. 11 | `results/ablation/` | `make paper-data` |

`make paper-data` evaluates the released policies again (98 evaluation jobs, about two hours on one
GPU). The campaign targets retrain everything. On one NVIDIA L40S the foundation took 3.4 hours,
the league 49 hours and its extension 19 hours, from the event times in the records. The
foundation imports pi_0 from the sweep that produced it, and
[configs/foundation.json](configs/foundation.json) says how to rerun that sweep as well. Every
campaign caches its jobs and resumes where it stopped.

## How it works

```
ocean/planetary_landing_6dof/   the simulator in C: rigid-body dynamics, contact, actuators, disturbances
        |  compiled into PufferLib's extension module (pufferlib._C)
league/train.py                 one job: PPO for one role (lander or adversary) against frozen opponents
        |  launched as subprocesses by
league/foundation.py            warm-up: nominal lander pi_0, stochastic lander pi_S, first adversary alpha_0
league/league.py                league rounds: attack, rank, defend, promotion gate, final audit
        |  results and checkpoints in campaigns/<name>/
tools/, figures/                the evaluation data behind the figures, and the figures
```

[docs/GUIDE.md](docs/GUIDE.md) walks through every piece, from how a C environment plugs into
PufferLib to how a league round decides a promotion. [docs/environment.md](docs/environment.md)
specifies the simulator: every observation, action, rule and reward term.
[LLM_GUIDE.md](LLM_GUIDE.md) is a compact map of the repository for language-model assistants.

| Path | Content |
|---|---|
| `ocean/` | the simulator (one C header), its PufferLib binding and the two builds (lander + adversary, lander only) |
| `patches/pufferlib.patch` | changes to PufferLib 4.0: seeded cohorts, per-lane logs, recurrent resets |
| `league/` | trainer, opponents, evaluation protocol and campaign controllers |
| `configs/` | simulator settings and the campaign settings of the paper |
| `scripts/` | setup, release downloads, single evaluations |
| `tools/` | the evaluation jobs behind the figures, their probes, the long-adversary experiment |
| `figures/` | the figures of the paper and the scripts that draw them |
| `results/` | the data behind every number of the paper |
| `render/` | the video renderer (raylib) |
| `tests/` | unit and physics-rule tests |
| `docs/` | the guide and the simulator specification |

## Release v1.0

| File | Size | Content |
|---|---|---|
| `checkpoints.tar.gz` | 192 MB | the 105 policies: pi_0, pi_S, alpha_0, the ten league landers pi_L^(1) to pi_L^(10), the 80 league adversaries, the 4 fresh adversaries of the audits, the 8 adversaries of Fig. 10; `manifest.json` maps each to its campaign path |
| `records.tar.gz` | 24 MB | what the campaign controllers wrote: states, events, configs, opponent pools, promotion panels, audits, training logs |
| `evaluations.tar.gz` | 508 MB | every evaluation of the campaigns (JSON with per-lane metrics) |
| `pufferlib-d21a161a.tar.gz` | 112 MB | PufferLib at the pinned commit with raylib 5.5, used by `make setup` when GitHub is unreachable |
| `landing_piL_vs_fresh_adversary_s8_{1080p,2160p}.mp4`, `trace_piL_vs_fresh_adversary_s8.bin` | 19 MB, 278 MB, 136 kB | the flight of the animation above and its trace |

Adversary files are named after the round that trained them, from `r00` (round 1) to `r09`
(round 10). `make checkpoints` and `make setup` check the sha256 of the files they download against
[deps.lock](deps.lock).

## Citation

```bibtex
@unpublished{leivavelez2026population,
  title  = {Robustifying Neural Policies for Propulsive Planetary Landing through
            Population-Based Adversarial Reinforcement Learning},
  author = {Leiva-V{\'e}lez, Miguel and Scorsoglio, Andrea and Gaston Rozado, Nicolas and
            Urrutxua, Hodei and Rodr{\'i}guez-Fern{\'a}ndez, V{\'i}ctor and Furfaro, Roberto},
  note   = {In preparation},
  year   = {2026}
}
```

Built on [PufferLib](https://github.com/PufferAI/PufferLib) 4.0 by Joseph Suarez.

## License

MIT ([LICENSE](LICENSE)). `patches/pufferlib.patch` modifies PufferLib (MIT License, Copyright (c)
2022 PufferAI). The HUD fonts in `render/resources/shared/` (Roboto, JetBrains Mono) are under the
SIL Open Font License 1.1, with their license files next to them.
