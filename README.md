# Robustify your neural landing policy

This repository is the code of the paper *Robustifying Neural Policies for Propulsive Planetary
Landing through Population-Based Adversarial Reinforcement Learning*, by M. Leiva-Vélez,
A. Scorsoglio, N. Gaston Rozado, H. Urrutxua, V. Rodríguez-Fernández and R. Furfaro.

A neural policy lands a six-degree-of-freedom lunar lander. A growing population of learned
adversaries pushes the vehicle, degrades its engine and switches off its thrusters, within physical
bounds, to make it fail, and the policy trains against all of them, round after round. In the
paper, a policy trained under random disturbances lands 99.99% of the randomly disturbed episodes
but 39.7% of those in which a learned adversary chooses the disturbances within the same bounds.
After ten rounds of this league, the policy lands at least 91.9% of the episodes against each of
the 85 adversaries trained against it.

<p align="center"><img src="docs/media/showcase.webp" width="100%" alt="256 landings in parallel in the laboratory view, then one of them from close while an adversary pushes it and switches off thrusters, then its last 100 m on the Moon"></p>
<p align="center"><sub>256 landings of the final league policy against the strongest adversary of
the first audit at the highest severity, in the cone they start in. Then one of them from close.
Violet arrow: the force the adversary applies. Pale arrow and arc: its torque. Red: the thrusters
it has switched off. The last 100 m are the same flight on the Moon.
<code>scripts/render_flight.py --showcase</code> makes this video. A whole flight on the Moon in 4K:
<a href="https://github.com/RocketNeurons/adversarial-landing-league/releases/download/v1.1/landing_piL_vs_fresh_adversary_s8_2160p.mp4">video</a> (278 MB).</sub></p>

## Run it yourself

1. [System requirements](#1-system-requirements)
2. [Install](#2-install)
3. [Fly a landing policy against a disturbance function](#3-fly-a-landing-policy-against-a-disturbance-function)
4. [Reproduce the paper](#4-reproduce-the-paper)
5. [Train your own league](#5-train-your-own-league)
6. [Evaluate your own league](#6-evaluate-your-own-league)

### 1. System requirements

| To | You need |
|---|---|
| fly and render the released policies, redraw the figures, try a league in miniature | Linux on x86-64 (WSL 2 works), any CPU, 8 GB of disk |
| train a league | also an NVIDIA GPU with the CUDA 12 toolkit (`nvcc`). The paper used one L40S |

System packages, on Ubuntu:

```bash
sudo apt install git make curl clang g++ python3-dev ffmpeg xvfb libgl1-mesa-dev libx11-dev
```

`ffmpeg`, `xvfb` and the two libraries are only for the videos.

### 2. Install

With [uv](https://docs.astral.sh/uv/), which downloads Python 3.12 if the system has another:

```bash
git clone https://github.com/RocketNeurons/adversarial-landing-league.git
cd adversarial-landing-league
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
make smoke          # fetches PufferLib, builds the simulator for the CPU, runs 37 tests
make checkpoints    # the 144 policies of the paper (264 MB)
```

Without uv, `python3.12 -m venv .venv` and `pip install -r requirements.txt` do the same. Activate
the environment in every new terminal. The lines `DLASCL ... illegal value` that `make smoke`
prints after the test summary are harmless.

### 3. Fly a landing policy against a disturbance function

```bash
# numbers: 256 landings in 128 parallel environments, in seconds on a CPU
python scripts/evaluate.py --lander checkpoints/pi_L_10.pt --opponent checkpoints/alpha_0.pt \
    --severity 0.5 --episodes 256 --lanes 128
# a video of one of those flights
python scripts/render_flight.py --lander checkpoints/pi_L_10.pt --opponent checkpoints/alpha_0.pt \
    --severity 0.5 --output landing.mp4 --size 1280 720 --fps 30
```

**Landing policies** (`--lander`)

| File in `checkpoints/` | Landing policy |
|---|---|
| `pi_0.bin` | nominal: trained without disturbances |
| `pi_S.pt` | stochastic: the nominal policy trained on under random disturbances |
| `pi_L_01.pt` to `pi_L_10.pt` | league: the champion after each round. `pi_L_10.pt` is the final policy of the paper |
| `repeats/seed<seed>/pi_L_<round>.pt` | the champions of the repeated leagues (`make checkpoints-repeats`, 629 MB) |

**Disturbance functions** (`--opponent`)

| Value | Disturbance |
|---|---|
| `none` | no disturbance |
| `random` | random laws: every episode draws its loads, engine faults and thruster outages |
| `checkpoints/alpha_0.pt` | the first adversary, trained against the stochastic policy |
| `checkpoints/adversaries/r<00-09>-attacker-<strategy>-s<0-1>.pt` | the 80 adversaries of the league. `r00` is round 1. Strategies: `scratch`, `warm`, `midrange`, `history` |
| `checkpoints/adversaries/fresh-r08-<0-3>.pt`, `fresh-r10-<0-3>.pt` | fresh adversaries that attacked the league policy after rounds 8 and 10, with twice the training of a league adversary |

**Options**

| Option | Meaning |
|---|---|
| `--severity` | how much of the disturbance bounds the source may use, from 0 to 0.5. The paper's levels are s_j = j/16, so 0.25 is s_4 and 0.5 is s_8, the strongest |
| `--lanes` | number of parallel environments |
| `--episodes` | number of landings (`evaluate.py`). The paper uses 2048 per point |
| `--seed` | the set of initial states: 72011 and 73020 for development, 92011, 93020 and 94038 held out |
| `--output` | the video file, or for `evaluate.py` a JSON with the metrics of every environment |
| `--size W H`, `--fps`, `--speed` | frame size, frames per second and playback speed of the video |
| `--flight N`, `--no-hud` | which of the flights to render (a typical landing by default), and a video without the display |
| `--moon` | the flight on the Moon. Without it the video shows the laboratory: a dark floor with the pad, and a display with the landing policy in blue, the adversary in violet and what has failed in red, as in the figures of the paper |
| `--showcase` | the video at the top: every flight in the cone they start in, then one from close, then its last 100 m on the Moon (`--moon-below M` changes the altitude) |

`pi_S.pt` against `alpha_0.pt` at severity 0.5 shows what an adversary does to a policy that
random testing calls safe. [render/README.md](render/README.md) has the other options of the
renderer.

### 4. Reproduce the paper

```bash
make eval        # 10 s: the final league policy against alpha_0 at s_8, 256 episodes
make figures     # 1 min: every figure of the paper from results/
make paper-data  # 2 h on one GPU: the 92 evaluations behind the figures, from the released policies
```

Held-out evaluation (Table 8 of the paper): success averaged over the severity levels s_0 to s_8.
The fresh adversaries are the worst of four, trained with twice the budget of a league adversary.

| Landing policy | Nominal | Miss, m | Random | alpha_0 | Hardest of population | Fresh adversaries |
|---|---|---|---|---|---|---|
| pi_0, nominal | 99.8% | 1.33 | 35.0% | 11.4% | 11.1% | 11.2% |
| pi_S, stochastic | 100% | 2.23 | 99.99% | 39.7% | 70.9% | 78.7% |
| pi_L^(8), league after round 8 | 100% | 1.58 | 99.9% | 99.98% | 95.9% | 91.7% |
| pi_L, league, final | 100% | 1.50 | 99.9% | 99.97% | 91.9% | 82.2% |
| three repeated leagues, final | 100% | 1.52 to 2.02 | 99.99% | 99.93 to 99.98% | 95.2 to 98.2% | 56.3 to 99.6% |

A stored result can be recomputed bit for bit in two minutes: pi_S under random disturbances at
s_8, one of the runs behind Fig. 7.

```bash
python scripts/evaluate.py --lander checkpoints/pi_S.pt --opponent random --severity 0.5 \
    --episodes 1024 --output out.json
python -c "import json; f = lambda p: json.load(open(p))['lane_metrics']; \
print(f('out.json') == f('results/landing/PS_random0.5.eval.json'))"     # True
```

Section 7.9 of [docs/GUIDE.md](docs/GUIDE.md) maps every table and figure of the paper to its data
and to the command that recomputes it, lists the files of the release, and gives the commands that
retrain everything. [figures/README.md](figures/README.md) maps each figure to its script.

### 5. Train your own league

A league starts from the released pi_0, pi_S and alpha_0 and trains new adversaries and new landing
policies with your seed. In every round, new adversaries train against the champion, the best
landing policy so far. Then a copy of the champion trains against the whole population of
adversaries, and it becomes the new champion only if it is clearly better against the population
and still lands as well without them. At the end, fresh adversaries attack the final champion.

```bash
# a league in miniature: two rounds with tiny budgets, five minutes on a laptop, numbers mean nothing
python scripts/repeat_league.py --seed 1 --name my-first-league --smoke --device cpu --slots 2
# a real league on a GPU
make build
python scripts/repeat_league.py --seed 7 --name my-league --rounds 3 --slots 4
```

On one NVIDIA L40S a round takes five to six hours. `--slots` is the number of jobs run at once,
and `LEAGUE_GPUS=0,1,2,3` in front of the command spreads them over several GPUs. A stopped league
resumes with the same command.

Everything else is set in three files. Edit them and start a league with a new `--name`.

| File | What it sets |
|---|---|
| [configs/league.json](configs/league.json) | `attackers`: the adversaries of a round, one entry per strategy with its number of `seeds` (the paper: four strategies with two seeds, eight adversaries). `attacker_steps`, `defender_steps`: the training of an adversary and of the landing policy. `pool`: the share of nominal and random episodes. `gates`: the promotion gate. `final_challengers`: the fresh adversaries of the audit |
| [configs/foundation.json](configs/foundation.json) | the warm-up that trains pi_S and alpha_0 (`make foundation`), and its hyperparameter sweeps: `trials` and `space` of each stage |
| [configs/env_adversarial.ini](configs/env_adversarial.ini) | the simulator: vehicle, disturbance bounds (`adv_*`), reward (`reward_*`, `vref_*`) |

[docs/TRAINING.md](docs/TRAINING.md) explains every field, what a league writes while it trains,
and how to train the warm-up again after changing the vehicle, the reward or the disturbances.

### 6. Evaluate your own league

```bash
python scripts/league_summary.py my-league
```

For one of the repeated leagues of the paper it prints:

```
round  challenger  hardest adversary  population mean
    1  promoted     39.5% ->  99.5%           +30.8%
    2  promoted     83.3% ->  99.6%            +2.3%
  ...
   10  promoted     97.1% ->  97.8%            +0.0%
status: complete / complete
landing policy: campaigns/league-seed2271828/checkpoints/planetary_landing_6dof_adversarial/r09-defender-0-a0/lander_0000000240123904.pt
audit of the landing policy: success over the levels, and at severity 0.5
  alpha_0                           99.9%   99.6%
  r02-attacker-warm-s0-a0           98.0%   88.2%
  ...
  final-attacker-fresh-0-a0        100.0%   99.8%
  final-attacker-fresh-1-a0        100.0%   99.8%
```

Each round shows the success of the champion against the hardest adversary of the population, and
that of the challenger trained to replace it. The summary works while the league trains. Your
policies are checkpoints like the released ones, so everything in step 3 works on them:

```bash
python scripts/evaluate.py --lander <landing policy> --opponent checkpoints/alpha_0.pt --severity 0.5
python scripts/render_flight.py --lander <landing policy> --opponent <one of your adversaries> --severity 0.5
```

The audit of a league only has two fresh adversaries. To look harder for what is left, train more
of them against your final policy, with the training of a league adversary and with more:

```bash
python scripts/longer_training.py attack --name my-audit --seed 7 --lander <landing policy> \
    --budgets 5e8:2 1e9:2 2e9:2
```

Each budget is `steps:count`. In the paper, an adversary breaks a policy when it brings its success
at s_8 below 50%.

## More

| | |
|---|---|
| [docs/TRAINING.md](docs/TRAINING.md) | training your own league in detail |
| [docs/GUIDE.md](docs/GUIDE.md) | the whole code, from the simulator in C to the promotion gate, with recipes to change the reward, the observations, the disturbances and the network |
| [docs/environment.md](docs/environment.md) | the simulator: every observation, action, rule and reward term |
| [figures/README.md](figures/README.md), [render/README.md](render/README.md) | the figures of the paper, and the video renderer |
| [LLM_GUIDE.md](LLM_GUIDE.md) | a compact map of the repository for language-model assistants |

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
