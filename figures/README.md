# Figures

The nine figures of the paper. Each is drawn by one script in [scripts/](scripts/) from the data in
[results/](../results/). From the repository root:

```bash
make figures      # about a minute, rewrites figures/*.pdf and figures/*.png
```

With matplotlib 3.8.4 and the Arial font, the command rewrites every file in this folder byte for
byte, so `git status` stays clean afterwards. The scripts look for the four Arial files (`arial.ttf`,
`arialbd.ttf`, `ariali.ttf`, `arialbi.ttf`) in `~/.local/share/fonts`, or in the Windows fonts folder
under WSL, and otherwise use DejaVu Sans, which shifts the text a little. `make` also sets
`SOURCE_DATE_EPOCH`, which fixes the date written into the PDFs.

| Fig. | Content | Script | Data in results/ |
|---|---|---|---|
| [1](fig_vehicle.png) | the lander and its RCS units | `fig_vehicle.py` | none: a Blender render and the unit layout of `lander3d.py` |
| [2](fig_task.png) | the landing task | `fig_task.py` | `traces/L10_fresh00.5.npz` and `.eval.json` |
| [3](fig_disturbance.png) | the five disturbance channels and the torque authority after the worst outages | `fig_disturbance.py` | `traces/PS_random0.25.npz`, c: none, computed from the RCS layout of `lander3d.py` |
| [4](fig_pipeline_lanes.png) | the training pipeline | `fig_pipeline.py` | none: a diagram |
| [5](fig_severity.png) | success by severity, the gap random testing misses | `fig_severity.py` | `league/final_round10.json` |
| [6](fig_league_progress.png) | league progression during training | `fig_league_progress.py` | `league/league_progress.json` |
| [7](fig_performance.png) | every landing policy after training | `fig_performance.py` | `landing/`, `landing_full_population/`, the band of a: `leagues/leagues.json`, b: `league/final_round10.json`, `league/league_progress.json` |
| [8](fig_budget.png) | what it takes to break a landing policy | `fig_budget.py` | a: `leagues/leagues.json`, b: `long_adversaries/summary.json`, c: `longer_training/summary.json` |
| [9](fig_strategies.png) | three disturbance sources with the same budget | `fig_strategies.py` | `traces/PS_random0.5.*`, `traces/PS_alpha0.5.*`, `traces/L10_gfresh30.5.*` |

The docstring at the top of each script says what every panel shows and which records it reads. Two
figures contain drawn elements. In Fig. 2a the paths, poses and loads and the outage sequence of the
cards are drawn by hand around one recorded flight, whose card moments, thrust loss and touchdown are
data. The success curves at the top right of Fig. 4 sketch those of Fig. 6. Constants of the
vehicle and of the task, such as the mass, the thrust and the success limits, are written into the
scripts as labels and match [configs/env_adversarial.ini](../configs/env_adversarial.ini).

`style.py` holds the page widths, fonts and colours shared by all figures, and `lander3d.py` the
lander geometry. `src/vehicle.png` was rendered with Blender 5.0 by `src/vehicle_scene.py` (the
command is in its docstring), which also writes the image positions of the labelled points to
`src/vehicle_proj.json`. Rendering it again needs Blender and an NVIDIA GPU. Drawing the figures
does not.
