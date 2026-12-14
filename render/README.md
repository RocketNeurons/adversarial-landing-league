# Video renderer

`hd_replay` replays a recorded flight offline and writes an MP4 in one of two styles, or in both:

- **Laboratory** (`--style lab`): a dark floor with a grid, the pad and the cone the flights start in,
  and the lander in plain metal. The colors are those of the paper's figures: blue for the landing
  policy, violet for the adversary (its force as an arrow, its torque as a pale arrow and arc), red for
  what has failed. The display has an altitude scale, a panel with the state of the flight, and a panel
  with the five channels of the disturbance and the 16 thrusters seen from above. It can show every
  flight of a batch at once.
- **Moon** (the default of `hd_replay`): a lunar terrain with craters, an LM-style lander with gold
  insulation, the engine plume and dust, the force (cyan arrow) and torque (lavender ring).

The video at the top of the README starts in the laboratory and ends on the Moon.

| File | Role |
|---|---|
| `pl_render_hd.h` | the renderer (raylib): scene, lander, plume, dust, disturbance arrows, HUD |
| `pl_render_lab.h` | the laboratory style: floor, cone, the other flights of the batch, display |
| `hd_replay.c` | offline replay: reads a trace, renders every frame, pipes them to ffmpeg |
| `apply_render_hd.py` | adds five render hooks to a copy of the simulator header (`build.sh` runs it) |
| `obs_to_trace.py` | one lane of a recorded run (npz with `obs`, `act`) -> trace, and every lane -> batch file |
| `build.sh` | builds `build/hd_replay` against raylib 5.5 from the PufferLib checkout |
| `resources/shared/` | HUD fonts: Roboto and JetBrains Mono, both under the SIL Open Font License 1.1 (license files next to them) |

## One command

```bash
python scripts/render_flight.py --lander checkpoints/pi_L_10.pt --opponent checkpoints/alpha_0.pt \
    --severity 0.5 --output landing.mp4 --size 1280 720 --fps 30 --speed 1
```

It flies 64 landings, picks a typical one (`--flight N` picks another) and renders it in the
laboratory with the camera following the lander. `--moon` renders it on the Moon. It needs `ffmpeg`
and `xvfb-run`, and builds the renderer on its first call. A 70 s flight at 1280x720 takes about one
minute on a laptop in the laboratory and three on the Moon.

```bash
python scripts/render_flight.py --lander checkpoints/pi_L_10.pt \
    --opponent checkpoints/adversaries/fresh-r08-0.pt --severity 0.5 --seed 92011 --showcase
```

`--showcase` makes the video at the top of the README. It flies 256 landings and picks one that
starts high. The first 28 % of that flight shows all of them from far, four times as fast. Then the
camera closes in and the flight plays twice as fast. Below 100 m (`--moon-below`) the laboratory
gives way to the Moon, and the last 30 m play as they happen.

## Step by step

For a chosen flight, camera or frame size, as for the video at the top of the README:

```bash
make render                                   # builds render/build/hd_replay
# 1. record a flight: every lane runs until its first episode ends (tools/probes/probe_trace.py)
PYTHONPATH=$PWD:$PWD/.deps/pufferlib PROBE_OUT=run.npz python tools/probes/probe_trace.py \
    --config runs/paper_data/eval_92011.ini --train-role lander --eval-only --eval-sampling lane-quota \
    --severity-bins 1 --severity-min 0.5 --severity-max 0.5 --stochastic-lander-eval --device cpu \
    --lander-checkpoint checkpoints/pi_L_10.pt --adversary-checkpoint checkpoints/adversaries/fresh-r08-0.pt \
    --total-agents 256 --eval-episodes 256
# 2. one lane -> trace (LANE = -1 picks a typical landing)
python render/obs_to_trace.py run.npz 177 trace.bin --severity 0.5
# 3. render (offscreen with xvfb; ffmpeg must be on PATH; run from render/ for the fonts)
cd render && PL_RENDER_HUD=0 xvfb-run -a -s '-screen 0 3840x2160x24' ./build/hd_replay ../trace.bin landing.mp4 \
    1 0 73.6 --size 3840 2160 --autozoom --outcome 1 70.6 --pscale 0.0112 0.0096
```

`tools/paper_data.py --only traces` writes the configs and recordings of the paper (`runs/paper_data/`); its
`eval_92011.ini` is the evaluation config used above. Lane 177 of `L10_fresh00.5` is the Fig. 2 episode:
pi_L against the strongest fresh adversary of the round-8 audit at s_8, from 870 m.

`hd_replay TRACE OUT.mp4 [speed] [t_start] [t_end] [flags]` (use `-` instead of OUT.mp4 for no video). The
flags start at the sixth argument, so give `t_start` and `t_end` first:

| Flag | Effect |
|---|---|
| `--size W H` | frame size (the HUD is laid out for 1280x720; at 4K hide it with `PL_RENDER_HUD=0`) |
| `--fps N` | frames per second (30 by default) |
| `--autozoom` | the camera follows and zooms with the altitude |
| `--cam dist elev az` | fixed camera; `--cam 16 0.22 0.6` gives a touchdown close-up |
| `--outcome 1/-1 t_end` | show the landing or crash banner from `t_end` |
| `--pscale m_per_N m_per_Nm` | arrow scale; `0.0112 0.0096` draws the s_8 bounds as 14 m and 12 m arrows |
| `--nominal` | no disturbance arrows or panel |
| `--style lab` | the laboratory instead of the Moon |
| `--batch FILE N FLIGHT` | laboratory: the other flights of the batch (`obs_to_trace.py --batch`), `N` lanes, the trace is lane `FLIGHT` |
| `--labels POLICY SOURCE` | laboratory: the two names in the display |
| `--overview T SPEED ZOOM` | laboratory: all flights from far at `SPEED` until `T` s, then `ZOOM` s to close in |
| `--moon-below ALT` | change from the laboratory to the Moon when the lander is below `ALT` m |
| `--still t file.png` | one frame instead of a video |
| `--pane`, `--path`, `--pullback t dur`, `--legacy` | compact HUD, flight path, camera pull-back, old renderer |

Environment variables: `PL_RENDER_SS` (supersampling in percent, default 150), `PL_RENDER_HUD` (0 hides the
HUD). Rendering runs on the CPU (llvmpipe): about 0.25 s per 4K frame.

**Trace format** (`.bin`): raw float32, 48 values per 0.1 s step: position (3), quaternion w x y z (4),
velocity (3), body rate (3), mass, main thrust (N), adversary force (world, 3), adversary torque (body, 3),
main-engine health, RCS health, misalignment, gimbal pitch and yaw, step, severity, the 16 RCS valves
(1 firing, 0 idle, -1 switched off by an outage), the 4 foot contacts.

**Batch file** (`obs_to_trace.py --batch FILE --outcomes EVAL.json`): raw float32, 8 values per step and
lane: position (3), quaternion w x y z (4), state (1 flying, 2 landed, 3 failed).
