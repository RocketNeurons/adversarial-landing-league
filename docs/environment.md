# The simulator: specification

Everything the C environment does, exactly as coded, for a reader who knows
Python and reinforcement learning but not C. Code is cited by function name;
search the file for it.

| File | What it is |
|---|---|
| `ocean/planetary_landing_6dof/planetary_landing_6dof.h` | the whole simulator |
| `ocean/planetary_landing_6dof/binding.c` | `my_init` reads `[env]` keys into the struct, `my_log` exports statistics |
| `ocean/planetary_landing_6dof_adversarial/binding.c` | adversarial build: sets the build switches, includes `binding.c` |
| `ocean/planetary_landing_6dof_nominal/binding.c` | nominal build: same, lander only |
| `src/vecenv.h` (in the PufferLib checkout) | PufferLib's vector layer, which calls the environment |

Two builds exist:

* **Adversarial** `planetary_landing_6dof_adversarial`: lander and adversary share one physical
  environment. 82 observations, 44 actions (19 lander + 25 adversary). Every job of `league/` uses it.
* **Nominal** `planetary_landing_6dof_nominal`: lander only, 68 observations, 19 actions, trained with
  PufferLib's native trainer (stage 1). Its 68 observations are exactly the lander part of the adversarial
  build, so the nominal lander pi_0 is fine-tuned in the adversarial build without any change.

The environment is compiled with `-O2 -DNDEBUG`. `-DNDEBUG` removes the `assert` in `dict_get`: a key that
`my_init` reads with `dict_get` but that is missing from the config prints `dict_get failed to find key` and
then crashes.

## C reading primer

* `env->x` is `self.x`. The environment is one C struct, `struct PlanetaryLanding6DOF`, holding state and
  configuration together.
* `#ifdef PL_ADVERSARIAL ... #endif` is a compile-time `if`: the code exists only in the adversarial build.
  `PL_ADVERSARIAL` is tested with `#ifdef`, so `#define PL_ADVERSARIAL 0` would still switch it on.
* `static` functions are private to the file; `static inline` marks small helpers.
* All floats are 32-bit. `PL_EPS` (1e-6) is added to most denominators.
* `pl_clip(x, lo, hi)` is `np.clip`. `pl_uniform(rng, lo, hi)` draws U[lo, hi] from the environment's own
  `rand_r` state `env->rng`. All randomness of the environment goes through `env->rng`.

## 1. Who calls what

| Caller (vecenv) | Environment function | Notes |
|---|---|---|
| `my_vec_init` | `my_init` | the structs are `calloc`-ed, so every field starts at 0; `rng` is the lane index before `my_init` runs |
| `my_init` | `init` | zeroes the log, sets the inertia, the RCS and leg geometry |
| `vec.reset` | `c_reset` | a new episode for every lane |
| `vec.step` | `c_step` | one 0.1 s control step; resets the episode inside on its end |
| `vec.log` | `my_log` | averages the `Log` over finished episodes, then clears it |
| lane log (`vec.log_lanes`, our patch) | `my_log` | raw per-lane counters, used by the lane-quota evaluation |
| render | `c_render` | raylib viewer, never used in training |
| close | `c_close` | empty |

The `observations`, `actions`, `rewards` and `terminals` pointers are slices of shared vector buffers that
vecenv assigns to each environment.

## 2. Build switches

| Define | Adversarial | Nominal | What it switches on |
|---|---|---|---|
| `PL_ADVERSARIAL` | defined | undefined | the adversary fields of the struct; the adversary observations 68..79; the disturbance filters and the outage selection in `c_step`; thrust loss, misalignment, torque and force; hard-spawn replay and severity sampling in `c_reset`; `terminals` = terminated OR truncated; the `adv_*` keys in `my_init`; the `hard_spawn_replay_rate` log |
| `PL_OUTCOME_OBS` | 1 | 0 (default) | the `last_outcome` field, written to the last observation slot 81 after an automatic reset and cleared at the next step |
| `PL_LANDER_OBS_SIZE` | 68 | 68 | where the adversary part starts |
| `PL_OBS_SIZE` | 82 | 68 | observation buffer length; the outcome slot is `PL_OBS_SIZE - 1` |
| `PL_NUM_ATNS` | 44 | 19 | action buffer length |
| `PL_LANDER_NUM_ATNS` | 19 | 19 | lander actions (always 19) |
| `OBS_SIZE`, `NUM_ATNS`, `OBS_TENSOR_T`, `ACT_SIZES` | set by the bindings | | what PufferLib sees; `ACT_SIZES` is a list of 1s, one per continuous action |
| `PL_NUM_RCS` 16, `PL_NUM_LEGS` 4, `PL_NEARFIELD_BASE` 56 | fixed | fixed | |

## 3. Frames, units, conventions

* World frame: z up, flat ground at z = 0, landing pad centered at the origin. Meters and m/s.
* Body frame: the cube center is the center of mass (CM); body +z points up through the top face; the main
  engine thrusts along body +z before the gimbal.
* Attitude `quat` = [w, x, y, z], Hamilton convention, rotates body vectors to world (`pl_quat_rotate`).
  Not sign-canonicalized (w can be negative).
* `omega`: body-frame angular velocity, rad/s.
* Tilt: the angle between the body +z axis (in world) and world +z.
* Time step `dt` = 0.1 s (one control step = one RK4 step). Episode limit `nsteps` = 1,200 steps = 120 s.

## 4. Vehicle

* **Body**: uniform solid cube, side 4 m, initial mass `m0` = 10,334 kg.
* **Inertia**: I = m0 side^2 / 6 = **27,557 kg m^2** about each axis, computed once in `init` and kept
  constant while the mass drops.
* **Main engine**: thrust 0..27,000 N along the gimbaled body +z axis. The thrust line passes through the
  CM, so neither the gimbal nor the adversary's misalignment produces torque: the RCS is the only attitude
  actuator. Hover throttle at m0 is about 16,793 / 27,000 = 0.62.
* **Gimbal**: two angles (pitch about body X, yaw about body Y), each clamped to +-6 deg and rate-limited to
  0.2 deg/s. Thrust direction in body frame (cos p sin y, -sin p, cos p cos y).
* **RCS**: 16 on/off thrusters of 440 N at the 4 top corners (z = +2 m), built by `init_rcs_layout`. Unit
  index k = 4 corner + {0: +lateral, 1: -lateral, 2: +z, 3: -z}. Every unit produces a force and a torque
  of 880 sqrt(2) = 1,244.5 N m coupling two axes:

| Unit | Corner (body position) | Direction | Torque r x F (N m) | Torque groups |
|---|---|---|---|---|
| 0 | A (+2,+2,+2) | +x | (0, +880, -880) | +y, -z |
| 1 | A | -x | (0, -880, +880) | -y, +z |
| 2 | A | +z | (+880, -880, 0) | +x, -y |
| 3 | A | -z | (-880, +880, 0) | -x, +y |
| 4 | B (-2,-2,+2) | +y | (-880, 0, -880) | -x, -z |
| 5 | B | -y | (+880, 0, +880) | +x, +z |
| 6 | B | +z | (-880, +880, 0) | -x, +y |
| 7 | B | -z | (+880, -880, 0) | +x, -y |
| 8 | C (+2,-2,+2) | +y | (-880, 0, +880) | -x, +z |
| 9 | C | -y | (+880, 0, -880) | +x, -z |
| 10 | C | +z | (-880, -880, 0) | -x, -y |
| 11 | C | -z | (+880, +880, 0) | +x, +y |
| 12 | D (-2,+2,+2) | +x | (0, +880, -880) | +y, -z |
| 13 | D | -x | (0, -880, +880) | -y, +z |
| 14 | D | +z | (+880, +880, 0) | +x, +y |
| 15 | D | -z | (-880, -880, 0) | -x, -y |

  Torque groups (`rcs_torque_groups`): +x, -x, +y, -y have six units each, +z and -z four each.
* **Legs**: four feet at body (+-4, +-4, -3.5) m (`init_leg_layout`): an 8 m square, 1.5 m below the
  bottom face.
* **Body corners**: the 8 cube corners (+-2, +-2, +-2), used only for the crash test.
* **Propellant**: no dry-mass limit, only a 1 kg floor on the mass. In 120 s the lander can burn at most
  11.157 kg/s x 120 s = 1,339 kg, so it never runs out.

## 5. The struct, grouped by purpose

| Group | Fields and meaning |
|---|---|
| vecenv interface | `observations`, `actions`, `rewards`, `terminals` (pointers into shared buffers), `log`, `num_agents` (= 1), `client` (renderer), `rng` (rand_r state) |
| state | `r[3]`, `v[3]` (world), `quat[4]`, `omega[3]` (body), `mass`, `step` |
| reward helper | `r_prev[3]`: position at the start of the step |
| last actuation | `Tnorm_main_last` (render), `rcs_on_last[16]` (observation 24 and render) |
| previous action | `action_prev[19]`: the lander's last clipped action (observations 23, 25, 26 and the control penalty) |
| actuator telemetry | `actuator_accel_body_last`, `actuator_alpha_body_last`, `measured_accel_world_last`, `measured_alpha_body_last`, `main_thrust_health_last`, `rcs_thrust_health_last` (observations 19..20, 27..38, 62..67) |
| gimbal | `gimbal_pitch_deg`, `gimbal_yaw_deg` (state), `gimbal_angle_max_deg`, `gimbal_rate_deg_s` (config) |
| episode return | `episode_return`: sum of the unclamped rewards (log `score`) |
| geometry | `Ixx, Iyy, Izz`, `rcs_pos[16][3]`, `rcs_dir[16][3]`, `leg_foot[4][3]` |
| physics config | `dt`, `nsteps`, `g_moon`, `g0`, `m0`, `isp`, `t_max`, `side`, `rcs_thrust`, `leg_length`, `leg_spread` |
| contact config | `contact_k`, `contact_c`, `contact_mu`, `contact_vt_smooth` |
| settle test | `settle_speed_tol`, `settle_omega_tol`, `settle_tilt_max_deg`, `settle_min_feet`, `settle_steps`, `settle_counter` (state), `foot_contact_last[4]` (render only) |
| reference field and observation scales | `vref_v_min`, `vref_v_max`, `vref_d0`, `vref_h_gate`, `vref_r_switch`, `vref_r0_xy`, `obs_pos_scale`, `obs_vel_scale`, `obs_omega_scale` |
| success config | `success_xy_tol` (used), `success_z_tol` (render HUD only), `success_speed_tol` (one log metric and the HUD only) |
| reward config | `reward_fuel_w`, `reward_ctrl_w`, `reward_scale`, `success_bonus`, `precision_bonus`, `pinpoint_fallback` (logs only), `crash_cost`, `reward_att_w`, `touchdown_speed_max`, `touchdown_omega_max`, `touchdown_tilt_max_deg` |
| spawn config | `init_mass_spread`, `init_tilt_max_deg`, `init_omega_max`, `cone_min_z`, `cone_max_z`, `cone_base_r`, `cone_vel_jitter` |
| adversary limits (adversarial build) | `adv_force_max`, `adv_torque_max`, `adv_force_smooth`, `adv_torque_smooth`, `adv_thrust_loss_max`, `adv_thrust_smooth`, `adv_misalign_max_deg`, `adv_misalign_rate_deg_s`, `adv_alt_gate`, `adv_envelope_min`, `adv_envelope_max`, `adv_nominal_probability`, `adv_envelope_bins`, `adv_envelope_bin` (this lane's severity stratum) |
| hard-spawn replay (adversarial build) | `hard_spawn_replay_probability`, `hard_spawn_replay_max_chain`, `hard_spawn_replay_pending`, `hard_spawn_replay_count`, `hard_spawn_cache_valid`, `episode_hard_spawn_replay`, and the cached start `hard_spawn_r/v/quat/omega/mass/envelope_scale` |
| disturbance state (adversarial build) | `adv_force_world[3]` (N, world), `adv_torque_body[3]` (N m, body), `adv_thrust_scale` (0.8..1), `adv_misalign_pitch_deg`, `adv_misalign_yaw_deg`, `adv_envelope_scale` (the severity s of this episode) |
| RCS outages and first contact | `adv_rcs_thresholds[4]`, `adv_rcs_caps[4]`, `adv_rcs_dwell_seconds`, `adv_rcs_countdown`, `adv_rcs_off[16]`, `adv_rcs_min_alive_per_axis`, `adv_rcs_authority_margin`, `adv_rcs_latch`, `rcs_torque_groups[6]`, `contact_recorded`, `contact_speed/omega/xy/tilt`, `touchdown_violation`, `off_pad_termination`, `peak_rcs_outages`. In the nominal build only `adv_rcs_off` (always 0) and the contact fields are used |
| near-field switch | `nearfield_obs` (1 = on, 0 = observations 56..67 written as zeros) |
| outcome (adversarial build) | `last_outcome` |

## 6. Initialization (`my_init`, `init`)

1. One agent per environment.
2. Every physics, contact, settle, reference-field, observation, success, reward, spawn and gimbal key is
   read with `dict_get` (mandatory). Four keys are optional (`dict_get_unsafe`, default 0 = off):
   `reward_att_w`, `touchdown_speed_max`, `touchdown_omega_max`, `touchdown_tilt_max_deg`. The nominal
   lander pi_0 was trained without them, so they must stay optional.
3. Adversarial build only: the `adv_*` and `hard_spawn_*` keys. Optional with default 0:
   `adv_rcs_min_alive_per_axis`, `adv_rcs_authority_margin`, `adv_rcs_latch`.
   `hard_spawn_replay_max_chain` is clamped to >= 0, `adv_envelope_bins` to >= 1.
   `adv_envelope_bin = rng % bins` is computed while `rng` still equals the lane index, so each lane owns a
   fixed severity stratum.
4. Optional `cohort_seed` (in no config; the trainer injects it, `league/seeding.py`, and the patched
   PufferLib copies a top-level `seed` into it). If >= 0, the pair (cohort seed, lane index) is hashed with
   SplitMix64 into `rng`. Without it, `rng` stays the lane index.
5. `init`: step and return to 0, zero the log, clear the hard-spawn flags, inertia, RCS layout, torque groups,
   leg layout.

## 7. Reset and spawn (`c_reset`)

`c_reset` runs once per lane at `vec.reset` and inside `c_step` whenever an episode ends. In order:

1. `episode_return` and `step` to 0.
2. Adversarial build: **hard-spawn replay decision**. Replay happens if the previous episode failed
   (`hard_spawn_replay_pending`, set for crash, off-pad, touchdown violation or timeout), a cached start
   exists, fewer than `hard_spawn_replay_max_chain` replays happened in a row, and a uniform draw is below
   `hard_spawn_replay_probability`. The `&&` short-circuits: with `max_chain = 0` no random number is
   drawn. On replay, attitude and body rate come from the cache. Episodes ended by the sanitizer are never
   replayed.
3. Otherwise (and always in the nominal build) **attitude**: `sample_initial_attitude` draws yaw ~ U[0, 2 pi)
   and tilt ~ U[0, 15 deg] about a random horizontal axis, q = q_yaw q_tilt. **Body rate**: each axis
   ~ U[-0.1, 0.1] rad/s. (In the source, the `} else {` and its closing `}` sit inside `#ifdef` blocks, so
   in the nominal build these lines run unconditionally.)
4. Clear `rcs_on_last`, foot contacts, `settle_counter`, `action_prev` and all actuator telemetry; health
   values to 1; gimbal angles to 0. Reset the render trail if a window exists.
5. **Position, velocity, mass**:
   * replay (adversarial build): the cached r, v, mass;
   * otherwise the **spawn cone**: altitude z ~ U[50, 1000] m; horizontal position uniform in a disk of
     radius 150 z / 1000 m (area-correct square-root sampling); speed |vref(r)| (at least `vref_v_min`);
     direction straight at the pad plus a transverse jitter uniform in a disk of radius 0.10 x speed;
     mass m0 + U[-0, 0] = m0.
6. `r_prev = r`; thrust health values to 1.
7. Clear the RCS outages and the dwell countdown (0, so the first step makes an outage decision), the
   contact record, the touchdown and off-pad flags, the peak outage count.
8. Adversarial build: clear the four disturbance states (force 0, torque 0, thrust scale 1, misalignment 0);
   **draw the severity** (section 13.5); store this start in the hard-spawn cache (non-replay episodes only).
9. Compute the observations.

Random draws per non-replay reset: 3 (attitude) + 3 (body rate) + 6 (cone, including the zero-width mass
draw) = 12; the adversarial build adds 1 (the nominal test), plus 1 (severity, unless nominal), plus 1 for
the replay test when it is reachable. **Adding or removing any draw changes every later episode for a given
seed**, so evaluation numbers stop being reproducible bit for bit.

## 8. One step (`c_step`)

| # | What happens |
|---|---|
| 0 | (adversarial) clear `last_outcome` |
| 1 | copy all actions, NaN/inf -> 0, clip to [-1, 1] |
| 2 | (adversarial) update the force, torque, thrust-loss and misalignment states from actions 19..27 (section 13.1) |
| 3 | (adversarial) RCS outage decision when the dwell countdown reaches 0, then countdown - 1, update `peak_rcs_outages` (section 13.2) |
| 4 | squared change of the 19 lander actions against `action_prev`, for the control penalty |
| 5 | gimbal: angle += action[17 or 18] x 0.2 deg/s x 0.1 s, clamped to +-6 deg |
| 6 | remember v and omega before the step |
| 7 | `decode_action`: main thrust vector (gimbaled), RCS force and torque (failed units forced off), mass flow, valve states |
| 8 | (adversarial, below `adv_alt_gate`) multiply the main thrust by `adv_thrust_scale`; rotate it by the misalignment (body X, then body Y). The RCS is not scaled; the mass flow is not reduced |
| 9 | actuator telemetry for the observations: delivered actuator acceleration (main + RCS force / mass, body frame), RCS angular acceleration (torque / I, before the adversary torque), main-thrust health, RCS health = 1 - outages / 16 |
| 10 | (adversarial, below the gate) add the adversary body torque to the RCS torque |
| 11 | external acceleration `a_pert` = adversary world force / mass at the start of the step (below the gate) |
| 12 | store the main thrust magnitude and valve states (render, observation 24); `action_prev` = the 19 lander actions; `r_prev` = r |
| 13 | one RK4 step of the 14-state ODE (section 9) |
| 14 | write back the state, `step++`, measured accelerations by finite difference over the step |
| 15 | sanitizer: a non-finite state, abs(r_i) > 50 km, speed > 1 km/s or abs(omega) > 50 rad/s ends the episode as a crash with reward 0 and a minimal log, then resets; `last_outcome` = -1 |
| 16 | tilt of the new attitude |
| 17 | dense reward (section 11) |
| 18 | foot contacts at the end-of-step state |
| 19 | lowest body corner, xy distance, speed, body rate; first-contact record and touchdown-limit test |
| 20 | settle counter |
| 21 | termination chain: body crash, touchdown violation, settled (success or off-pad), timeout (section 12) |
| 22 | write the reward, add it to `episode_return`; `terminals` = done (adversarial) or terminated only (nominal) |
| 23 | on done: `add_log`, flag failed episodes for replay, `c_reset`, then `last_outcome` = +1 (success) or -1 |
| 24 | compute the observations (of the new episode if it just reset) |

PufferLib's automatic reset: on the terminal step, the reward belongs to the finished episode and the
observation is the first observation of the next one.

## 9. Dynamics

### 9.1 Actions (`decode_action`)

* Throttle = 0.5 (a[0] + 1) in [0, 1]; main thrust T = throttle x 27,000 N.
* Main thrust body vector T (cos p sin y, -sin p, cos p cos y) with gimbal pitch p and yaw y. No torque.
* RCS unit i fires if a[1+i] > 0 (strictly) and the unit has not failed. Each firing unit adds
  440 N x `rcs_dir[i]` to the body force and `rcs_pos[i]` x F to the body torque.
* Mass flow = (T + n_on x 440) / (isp g0): the commanded main thrust plus the firing RCS units, at the same
  Isp. Maximum 11.157 kg/s (main engine alone 8.850 kg/s). A thrust loss does not reduce it.

### 9.2 Integrator (`rk4_step_6dof`)

* State X[14] = [r(3), v(3), q(4), omega(3), m].
* Classical RK4 with dt = 0.1 s. Inputs are held over the step: body thrust force, body torque (RCS +
  adversary), mass flow, and the world-frame external acceleration (adversary force over the mass at the
  start of the step).
* Contact forces are recomputed inside every RK4 stage.
* After the step the quaternion is renormalized (identity if degenerate) and the mass floored at 1 kg.

### 9.3 Equations of motion (`ode_rhs_6dof`)

* dr/dt = v
* dv/dt = R(q) (F_thrust_body + F_contact_body) / m + a_pert - g_moon z_hat, with the stage mass and
  quaternion, so body-fixed thrust rotates with the body within a step.
* dq/dt = 0.5 q (x) (0, omega)
* domega/dt = I^-1 (tau_body + tau_contact - omega x I omega). With an isotropic inertia the gyroscopic term
  is always zero; the general form is kept.
* dm/dt = -mass_flow

### 9.4 Contact (`compute_contact_forces`)

For each foot below the ground:

* depth = -z_foot; foot velocity v_foot = v + (R omega) x (R foot_body).
* Normal force (world z): F_spring = k depth, F_damp = clip(-c v_foot_z, 0, 4 F_spring),
  Fn = min(F_spring + F_damp, 2e6 N), with k = 5e4 N/m and c = 18,000 N s/m. The damper can only push and is
  capped at 4 times the spring force to prevent spin runaway.
* Friction (world x, y): F_t = -mu Fn v_t / sqrt(|v_t|^2 + vt_smooth^2), a smooth Coulomb law with
  mu = 0.7 and vt_smooth = 0.5 m/s.
* The world force is rotated to the body frame; its torque about the CM is foot_body x F_body.

At rest with a quarter of the weight on each foot, a foot sinks about 8.4 cm; the damping ratio is about 0.79.
Body corners produce no force: any corner below the ground is a crash (section 12).

## 10. Observations

All float32. R(q) is the body-to-world rotation; "previous" means the previous `c_step`. Ranges such as
68..81 include both ends.

### 10.1 Lander observations 0..67 (both builds; the lander sees exactly these)

| Index | Quantity | Normalization and clip |
|---|---|---|
| 0, 1, 2 | position r (world, m) | / `obs_pos_scale` (3000), clip [-1, 1] |
| 3, 4, 5 | velocity v (world, m/s) | / `obs_vel_scale` (100), clip [-1, 1] |
| 6, 7, 8 | reference velocity vref(r) (section 11.1) | / 100, clip [-1, 1] |
| 9..12 | quaternion w, x, y, z | none |
| 13, 14, 15 | body rate omega (rad/s) | / `obs_omega_scale` (2), clip [-1, 1] |
| 16, 17 | gimbal pitch, yaw angle (deg) | / 6 |
| 18 | mass / m0 | clip [0, 1.1] |
| 19 | main-thrust health: the delivered main-engine factor, `adv_thrust_scale` (adversarial, below the gate) | clip [0, 1] |
| 20 | RCS health: 1 - (failed units) / 16 | clip [0, 1] |
| 21, 22 | `gimbal_rate_deg_s` / 0.2 (two identical slots) | constant 1.0 |
| 23 | previous throttle 0.5 (a_prev[0] + 1); 0 at step 0 | [0, 1] |
| 24 | fraction of RCS valves that fired on the previous step (failed units count as closed) | / 16 |
| 25, 26 | previous gimbal rate commands a_prev[17], a_prev[18] | clip [-1, 1] |
| 27, 28, 29 | delivered actuator acceleration, body frame (main + RCS force / mass, m/s^2), after thrust loss and misalignment | / 10, clip [-1, 1] |
| 30, 31, 32 | RCS angular acceleration, body frame (RCS torque / I, rad/s^2), without adversary and contact torque | / 5, clip [-1, 1] |
| 33, 34, 35 | measured acceleration, world frame, (v_now - v_prev) / dt (includes gravity, contact, adversary) | / 10, clip [-1, 1] |
| 36, 37, 38 | measured angular acceleration, body frame, (omega_now - omega_prev) / dt | / 5, clip [-1, 1] |
| 39 | step / nsteps | clip [0, 1] |
| 40..55 | health of RCS unit i at index 40 + i: 1 working, 0 failed (always 1 in the nominal build) | none |
| 56 | **near field**: height of the lowest foot above the ground (m) | / 50, clip [-1, 1] |
| 57, 58 | near field: x, y position | / 50, clip [-1, 1] |
| 59, 60, 61 | near field: velocity | / 5, clip [-1, 1] |
| 62, 63, 64 | **disturbance observer**: measured acceleration - R(q) actuator acceleration + (0, 0, g_moon), world frame; 0 at step 0. In practice contact force / m + adversary force / m | / 0.5, clip [-1, 1] |
| 65, 66, 67 | disturbance observer: measured angular acceleration - RCS angular acceleration + (omega x I omega) / I, body frame; 0 at step 0. In practice adversary torque / I + contact torque / I | / 0.25, clip [-1, 1] |

With `nearfield_obs = 0` indices 56..67 are written as 0 (the size does not change); this is the
observation ablation of the paper. After every step any non-finite value is replaced by 0.

### 10.2 Adversary-only observations 68..81 (adversarial build)

| Index | Quantity | Normalization and clip |
|---|---|---|
| 68, 69, 70 | adversary force state (world, N) | / `adv_force_max` (2500), clip [-1, 1] |
| 71, 72, 73 | adversary torque state (body, N m) | / `adv_torque_max` (2500), clip [-1, 1] |
| 74 | thrust loss 1 - `adv_thrust_scale` | / `adv_thrust_loss_max` (0.2), clip [0, 1] |
| 75, 76 | misalignment pitch, yaw (deg) | / `adv_misalign_max_deg` (5), clip [-1, 1] |
| 77 | altitude gate flag: 1 if r_z <= `adv_alt_gate` (3000 m) | always 1 for the spawns used |
| 78 | step / nsteps (same as 39) | clip [0, 1] |
| 79 | severity s of this episode | clip [0, 1] |
| 80 | RCS dwell clock: countdown x dt / max(dwell, dt); 0.95 right after an outage decision, 0 on the step before the next | clip [0, 1] |
| 81 | outcome of the previous episode: +1 landed, -1 failed, 0 otherwise; nonzero only on the first observation after an automatic reset. The trainer uses it for the adversary's reward and zeroes it before any policy sees it (`league/runner.py`) | none |

68..76 are divided by the bounds at s = 1, so at severity s they stay within [-s, s]. The trainer gives the
lander `observations[:, :68]` and an adversary all 82.

## 11. Reward

The environment writes one reward per step to `rewards[0]` and does not clamp it. Both trainers clamp it to
[-1, 1] per step (`reward_clamp = 1.0`; the native trainer always does), see 11.3.

The values below are those used by every lander of the paper: the nominal lander's sweep winner, written in
`configs/env_adversarial.ini` and in every job config (paper Table 5).

### 11.1 Reference velocity field (`compute_vref`)

With d = |r| and d_xy the horizontal distance:

* speed s(d) = v_min + (v_max - v_min) d / (d + d0): 0.8 m/s at the pad, 6.8 m/s at 100 m, 33.9 m/s at
  1 km (v_min 0.8, v_max 67, d0 1000 m).
* direction: toward a virtual aim point raised by beta h_gate above the pad, beta = d_xy / (d_xy + r_switch),
  blended with straight down by alpha = d_xy / (d_xy + r0_xy):
  u = normalize(alpha u_to_aim + (1 - alpha) (0, 0, -1)). Gate height h_gate = 154 m, r_switch = 400 m,
  r0_xy = 214 m.
* vref = s(d) u.

### 11.2 Dense step reward

* progress = (r_new - r_prev) . unit(vref(r_prev)), in m.
* p_opt = max(|vref(r_new)|, 1 m/s) dt.
* r_raw = progress - 2 max(0, progress - p_opt). With x = progress / p_opt this is x for x <= 1 and 2 - x
  above: the maximum is at exactly the reference speed along the reference direction (overshoot counts twice).
* fuel penalty = `reward_fuel_w` (5.0e-4) x mass_flow / max_mass_flow (11.157 kg/s).
* control penalty = `reward_ctrl_w` (2.4e-3) x ||a_lander - a_prev_lander|| / (2 sqrt(19)), over the 19
  lander actions.
* steady-flight penalty = `reward_att_w` (0.05) x ((|omega| / 0.4 rad/s)^2 + (tilt / 20 deg)^2), active when
  `reward_att_w` > 1e-6 (absent, so off, in the nominal config that trained pi_0).
* reward = clip(r_raw / p_opt - fuel - control - attitude, -5, 2) x `reward_scale` (0.106), so at most
  0.21 per step.

### 11.3 Terminal terms (added after the dense reward, not scaled)

| Outcome | Reward change |
|---|---|
| body crash | - `crash_cost` (13.8) |
| touchdown violation at first contact | - `crash_cost` |
| settled on the pad (success) | + `success_bonus` (23.2) x factor(speed) + `precision_bonus` (1.48) x (1 - d_xy / 15 m)^2 |
| settled off the pad | - `crash_cost` (off the pad means d_xy > 15 m, so the "proportional" factor is always 1) |
| timeout | nothing |

factor(speed): speed clamped to [1, 7] m/s; 1 - 0.15 t^2 with t = v - 1 up to 2 m/s, then 0.85 - 0.75 t^3
with t = (v - 2) / 5. A success needs speed <= 1.5 m/s, so the factor is always in [0.9625, 1].

**Important for tuning:** both trainers clamp every per-step reward to [-1, 1] before PPO. Every terminal
step therefore reaches PPO as exactly +1 (success) or -1 (crash, touchdown violation, off pad): the size of
`success_bonus`, `crash_cost` and `precision_bonus` does not change the training signal, only the logged
`score`. The adversary's reward is built from the clamped lander reward:
-`adversary_dense_weight` r - effort - delta - `adversary_failure_bonus` x outcome (`league/runner.py`, `collect`).

## 12. Termination and success

All tests use the state after the RK4 step.

1. **First contact**: the first step in which any foot or any body corner is below the ground records
   speed, |omega|, xy distance and tilt. It is a **touchdown violation** if any enabled limit is exceeded:
   speed > `touchdown_speed_max` (1.5 m/s), |omega| > `touchdown_omega_max` (0.4 rad/s), tilt >
   `touchdown_tilt_max_deg` (20 deg). A limit of 0 disables its test (the nominal config has none). The
   resolution is one integration step.
2. **Settle counter**: a step counts as settled if at least 3 feet are in contact, speed <= 1.5 m/s,
   |omega| <= 0.4 rad/s and tilt <= 20 deg. Any other step resets it. Position is not checked here.
3. **Termination chain**, first match wins:
   * **body crash**: any of the 8 cube corners below z = 0: terminated, reason 1;
   * **touchdown violation** (flag set at first contact): terminated, reason 1;
   * **settled** for 5 consecutive steps: terminated; **success** (reason 0) if the horizontal distance to
     the pad center is <= `success_xy_tol` (15 m), else **off pad** (reason 1);
   * **timeout**: step >= 1,200: truncated, reason 2.
4. The sanitizer (section 8, row 15): a non-finite or absurd state is a crash with reward 0.

`success_z_tol` and `success_speed_tol` are not part of the test. `terminals[0]` is 1 at any episode end in
the adversarial build, but only on termination (not timeout) in the nominal build, the contract under which
pi_0 was trained. There is no separate truncation flag.

## 13. Disturbance channels (adversarial build)

The adversary (or a random source) sends 25 commands in [-1, 1] each step (action indices 19..43). The
environment never applies them directly: every channel goes through a filter or a rate limit, and its bound
is multiplied by the episode severity s. The four continuous channels act only while r_z <= `adv_alt_gate`
(3000 m), which always holds for spawns below 1000 m; the filter states update regardless.

### 13.1 Continuous channels

| Channel | Actions | Update per step | Constants | Applied as |
|---|---|---|---|---|
| force (world, N) | 19, 20, 21 | u = a[19:22], scaled to norm 1 if longer; F = fs F + (1 - fs) u x 2500 x s | fs = 0.95: time constant 1.95 s, 95% after 58 steps | acceleration F / m in the world frame, held over the RK4 step |
| torque (body, N m) | 22, 23, 24 | the same with ts = 0.95 and 2500 N m | | added to the RCS torque |
| thrust loss | 25 | L = 0.2 s; target = 1 - max(0, a[25]) L; scale = es scale + (1 - es) target, clipped to [1 - L, 1] | es = 0.98: time constant 4.95 s | multiplies the main-engine force only (not the RCS, not the mass flow) |
| misalignment pitch, yaw (deg) | 26, 27 | target = a x 5 x s; angle += clip(target - angle, -0.1, +0.1) per step | 1 deg/s, not scaled by s | the main thrust is rotated about body X by pitch, then body Y by yaw; no torque |

The smoothing factors are clipped to [0, 0.9999]. Negative thrust-loss commands mean nominal thrust. All four
states are reset at the start of each episode. All-zero commands give exactly nominal physics at any severity.

### 13.2 Thruster outages and the admission rule

Actions 28..43 are outage scores for units 0..15.

1. **When**: only when `adv_rcs_countdown` <= 0. The countdown is 0 after a reset, is set to
   ceil(2 s / dt) = 20 after each decision and decreases by 1 every step, so decisions happen on steps 1, 21,
   41, ... (t = 0, 2, 4, ... s), with that step's actions; new outages apply in the same step.
2. **Cap**: with s > 0 (and below the altitude gate), cap = `adv_rcs_caps[b]` for the largest b with
   s >= `adv_rcs_thresholds[b]`: s < 0.03125: 0; [0.03125, 0.09375): 1; [0.09375, 0.15625): 2;
   [0.15625, 0.3125): 3; s >= 0.3125: 4.
3. **Latch**: with `adv_rcs_latch = 1` an outage lasts for the rest of the episode and new ones can only be
   added up to the cap (with 0, every decision clears and re-selects them).
4. **Requests**: units with a score > 0.5 that have not already failed, highest score first (ties keep the
   lower unit index first).
5. **Greedy admission**: for each free slot up to the cap, take the first request that passes both tests:
   * per-axis rule (`adv_rcs_min_alive_per_axis` = 3): every torque group the unit belongs to must keep at
     least 3 working units, so at most one outage in each of the +z and -z groups (4 units) and at most
     three in each x or y group (6 units);
   * authority rule (`adv_rcs_authority_margin` = 1.5): the worst-direction torque authority of the
     remaining units must be at least 1.5 x 2500 x s = 3750 s N m.
6. **Effect**: a failed unit gives no force, torque or propellant flow; the lander sees it in observations
   40..55 and 20.

**Authority** (`pl_rcs_authority`): the torques reachable with valve duty cycles in [0, 1] form a zonotope
Z = {sum_i lambda_i tau_i}. The function returns the radius of the largest ball centered at zero inside Z:
for every pair of non-parallel unit torques, the normal n = tau_i x tau_j, and the smaller of the two support
values sum max(0, n.tau_k) and sum max(0, -n.tau_k) (normalized); the minimum over all pairs is the result.
More outages never increase it. The intact vehicle has **3,048.4 N m**. One outage leaves 2,640.0 (units 0,
1, 12, 13) or 2,032.3 (all others); after 2 to 4 outages the possible levels are 2,640, 2,032.3, 1,760,
1,016.1, 880 and 0. Exactly four triples leave zero authority about a body diagonal: {3, 6, 8}, {2, 7, 9},
{5, 11, 14} and {4, 10, 15}; the per-axis rule alone admits them, the authority rule does not.

### 13.3 Severity scaling

s multiplies the force, torque, thrust-loss and misalignment bounds and the authority floor, and selects the
outage cap. It does not change the filters, the misalignment rate, the dwell time or the altitude gate.
Outage sets the environment accepts at the paper's levels s_j = j/16 (computed by enumerating every set):

| j | s | force / torque bound | thrust loss | misalignment | cap | authority floor (N m) | sets of size 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | none |
| 1 | 0.0625 | 156 N / 156 N m | 1.25% | 0.31 deg | 1 | 234 | 16 / - / - / - |
| 2 | 0.125 | 313 | 2.5% | 0.63 deg | 2 | 469 | 16 / 108 / - / - |
| 3 | 0.1875 | 469 | 3.75% | 0.94 deg | 3 | 703 | 16 / 108 / 404 / - |
| 4 | 0.25 | 625 | 5% | 1.25 deg | 3 | 938 | 16 / 108 / 404 / - |
| 5 | 0.3125 | 781 | 6.25% | 1.56 deg | 4 | 1,172 | 16 / 96 / 272 / 384 |
| 6 | 0.375 | 938 | 7.5% | 1.88 deg | 4 | 1,406 | 16 / 96 / 272 / 384 |
| 7 | 0.4375 | 1,094 | 8.75% | 2.19 deg | 4 | 1,641 | 16 / 96 / 272 / 384 |
| 8 | 0.5 | 1,250 | 10% | 2.5 deg | 4 | 1,875 | 16 / 96 / 272 / 384 |

Beyond the paper's range: s = 9/16..11/16 admit only 4 single and 4 double outages, and from s = 0.75 the
floor (2,813 N m) is above every outage set, so no outage is admitted. Lunar weight at m0 is 16,793 N: the
s = 0.5 force bound is 7.4% of it.

### 13.4 Severity per episode

* With probability `adv_nominal_probability` (0.20 in the config, 0 in every campaign job), s = 0.
* Otherwise s ~ U[bin_lo, bin_hi] with width = (max - min) / bins, bin_lo = min + width x bin, bin_hi = max
  for the last bin, where bin is this lane's fixed stratum. Training uses min 0, max 0.5, 8 bins; evaluation
  uses min = max = s_j and 1 bin, so s is exactly s_j.
* A replayed start reuses its cached s.

## 14. Logged metrics

`add_log(env, reason)` runs once per episode end, with reason 0 success, 1 failure (crash, touchdown
violation, off pad), 2 timeout. vecenv sums the logs of all environments, divides every field by the episode
count `n` and clears them, so every metric is an average over finished episodes. The `Log` struct must hold
only floats (vecenv treats it as a float array).

| Metric | Per-episode value |
|---|---|
| `score` | sum of the unclamped rewards |
| `episode_length` | steps |
| `fuel_consumption` | m0 - final mass (kg) |
| `final_speed`, `final_xy_dist`, `final_tilt_deg`, `final_omega` | state at the end |
| `success_rate`, `crash_rate`, `timeout_rate` | 1 if reason 0 / 1 / 2 |
| `hard_spawn_replay_rate` | 1 if the episode replayed a failed start (adversarial build) |
| `landing_error` | d_xy / `success_xy_tol` + speed / `success_speed_tol` |
| `pinpoint_m` | d_xy on success, else `pinpoint_fallback` (200 m) |
| `composite_m` | pinpoint value + 0.05 x propellant (kg) |
| `landing_score` | 1[success] (1 - 0.002 d_xy) - 0.00002 x propellant: the paper's Eq. 4, the stage-1 sweep metric |
| `first_contact_rate` | 1 if a first contact was recorded |
| `first_contact_speed`, `_omega`, `_xy`, `_tilt` | values at first contact (0 if none) |
| `touchdown_violation_rate` | 1 if ended by a touchdown violation |
| `off_pad_rate` | 1 if settled off the pad |
| `body_crash_rate` | 1 if reason 1 and neither off pad nor touchdown violation |
| `peak_rcs_outages` | maximum simultaneous outages |
| `n` | 1 |

First-contact averages are over all episodes (an episode without contact adds 0); divide by
`first_contact_rate` for the mean over contacted episodes. A body crash and a touchdown violation on the same
step count as a touchdown violation. Sanitizer episodes add only `episode_length`, `crash_rate` and `n`.

## 15. Config keys

### 15.1 `[env]` of `configs/env_adversarial.ini`

Every key is read by `my_init`. The nominal config `configs/env_nominal.ini` has the same physics keys but
no `reward_att_w`, `touchdown_*`, `adv_rcs_min_alive_per_axis`, `adv_rcs_authority_margin` or
`adv_rcs_latch` (all 0 = off), and its reward and field values are the center of the stage-1 sweep (each
sweep trial overrides them). The nominal build reads no `adv_*` or `hard_spawn_*` key.

| Key | Value | Controls |
|---|---|---|
| `dt` | 0.1 | step and RK4 size, gimbal and misalignment rate steps, outage dwell, finite differences, p_opt |
| `nsteps` | 1200 | timeout, observations 39 and 78 |
| `g_moon`, `g0` | 1.625, 9.81 | gravity; mass flow |
| `m0`, `isp`, `t_max` | 10334, 311, 27000 | mass, inertia, spawn mass, observation 18, logs; mass flow; maximum thrust and mass flow |
| `side`, `rcs_thrust` | 4.0, 440 | cube size (inertia, RCS positions, legs, corners); thrust per RCS unit |
| `gimbal_angle_max_deg`, `gimbal_rate_deg_s` | 6.0, 0.2 | gimbal clamp and rate, observations 16-17 and 21-22 |
| `leg_length`, `leg_spread` | 1.5, 4.0 | foot depth below the bottom face, foot half-spacing |
| `contact_k`, `contact_c`, `contact_mu`, `contact_vt_smooth` | 5e4, 18000, 0.7, 0.5 | contact model |
| `settle_speed_tol`, `settle_omega_tol`, `settle_tilt_max_deg`, `settle_min_feet`, `settle_steps` | 1.5, 0.4, 20, 3, 5 | settle test; the first two also scale the steady-flight penalty |
| `vref_v_min`, `vref_v_max`, `vref_d0` | 0.8, 67, 1000 | reference speed (and the minimum spawn speed) |
| `vref_h_gate`, `vref_r_switch`, `vref_r0_xy` | 154.4, 400, 213.6 | reference direction |
| `obs_pos_scale`, `obs_vel_scale`, `obs_omega_scale` | 3000, 100, 2 | observation scales (`obs_pos_scale` is also used by `league/disturbances.py`) |
| `success_xy_tol` | 15 | on-pad test, precision bonus, off-pad penalty |
| `success_z_tol`, `success_speed_tol` | 8, 2 | render HUD and `landing_error` only |
| `reward_fuel_w`, `reward_ctrl_w`, `reward_scale` | 5.0e-4, 2.4e-3, 0.106 | dense reward |
| `success_bonus`, `precision_bonus`, `crash_cost` | 23.2, 1.48, 13.8 | terminal terms (saturated by the clamp) |
| `pinpoint_fallback` | 200 | `pinpoint_m`, `composite_m` logs |
| `reward_att_w` (optional) | 0.05 | steady-flight penalty |
| `touchdown_speed_max`, `touchdown_omega_max`, `touchdown_tilt_max_deg` (optional) | 1.5, 0.4, 20 | first-contact limits |
| `init_mass_spread`, `init_tilt_max_deg`, `init_omega_max` | 0, 15, 0.1 | spawn mass spread (zero width, still one draw), initial tilt, initial body rate |
| `cone_min_z`, `cone_max_z`, `cone_base_r`, `cone_vel_jitter` | 50, 1000, 150, 0.10 | spawn cone |
| `nearfield_obs` | 1 | observations 56..67 on/off |
| `adv_force_max`, `adv_torque_max` | 2500, 2500 | force and torque bounds at s = 1 (the torque bound also sets the authority floor) |
| `adv_force_smooth`, `adv_torque_smooth`, `adv_thrust_smooth` | 0.95, 0.95, 0.98 | channel filters |
| `adv_thrust_loss_max`, `adv_misalign_max_deg`, `adv_misalign_rate_deg_s` | 0.20, 5, 1 | thrust-loss and misalignment bounds, misalignment rate |
| `adv_rcs_threshold_0..3`, `adv_rcs_cap_0..3` | 0.03125, 0.09375, 0.15625, 0.3125; 1, 2, 3, 4 | outage cap by severity |
| `adv_rcs_dwell_seconds` | 2.0 | time between outage decisions, observation 80 |
| `adv_rcs_min_alive_per_axis`, `adv_rcs_authority_margin`, `adv_rcs_latch` (optional) | 3, 1.5, 1 | the outage rule |
| `adv_alt_gate` | 3000 | disturbances act below this altitude (always, for the spawns used) |
| `adv_envelope_min`, `adv_envelope_max`, `adv_envelope_bins` | 0, 1, 8 | severity range and strata (the trainer's `--severity-*` options override them) |
| `adv_nominal_probability` | 0.20 | share of s = 0 episodes (0 in every campaign job) |
| `hard_spawn_replay_probability`, `hard_spawn_replay_max_chain` | 0, 0 | replay of failed starts (0.25 and 2 in defender jobs) |

`cohort_seed` is in no config: the trainer injects it at run time.

### 15.2 The other sections (read by Python)

| Section | Keys | Read by |
|---|---|---|
| `[base]` | `env_name` (must match the compiled build), `checkpoint_interval`, `cudagraphs` (-1) | `league/train.py`, PufferLib |
| `[vec]` | `total_agents` (lanes, one environment each), `num_buffers` (1), `num_threads` | PufferLib's vector layer |
| `[policy]`, `[torch]` | native-trainer schema (MinGRU 3 x 128) | PufferLib; `league/` reads the role sections instead |
| `[lander_policy]` | `observation_size` 68, `action_size` 19, `hidden_size` 128, `num_layers` 3, `checkpoint_alignment` 8, `architecture` native_mingru, `recurrent_reset_interval` 128 | `league/train.py`, `league/layout.py` |
| `[adversary_policy]` | `observation_size` 82, `action_size` 25, `hidden_size` 128, `num_layers` 3, `architecture` native_mingru, `recurrent_reset_interval` 0 | the same |
| `[adversarial]` | `train_role`, `lander_checkpoint`, `adversary_checkpoint`, `adversary_effort_coef`, `adversary_delta_coef`, `outcome_observation` 1, `adversary_dense_weight`, `adversary_failure_bonus` (campaign jobs set the sweep-3 values) | `league/runner.py` |
| `[train]` | PPO settings; `seed` also becomes the cohort seed; `reward_clamp` 1.0 | `league/train.py`, `league/ppo.py` |
| `[sweep]` | Protein settings | the stage-1 native sweep |

## 16. Where to edit what

| To change | Edit | Also check |
|---|---|---|
| physics constants | the `[env]` keys (section 15) | hard-coded: the inertia formula in `init`, the 1 kg mass floor, the sanitizer bounds in `c_step` |
| RCS layout | `init_rcs_layout` | torque groups follow automatically; the outage numbers and the authority values change; observations 40..55 follow the unit order |
| dynamics | `decode_action`, `ode_rhs_6dof`, `rk4_step_6dof`, the gimbal update in `c_step` | the 14-state layout is shared by `ode_rhs_6dof`, `compute_contact_forces` and `c_step` |
| contact | `compute_contact_forces`, `init_leg_layout`, the `contact_*` keys | it runs inside every RK4 stage and once more for the termination tests |
| crash test | `lowest_body_corner_z` and the termination chain in `c_step` | |
| observation values | `compute_observations`; the telemetry it reads is set in `c_step` and reset in `c_reset` | `league/disturbances.py` reads observation 2 (altitude) |
| observation size | the recipe below | |
| lander actions | `decode_action` (0..16), the gimbal update (17..18), the control penalty | `PL_NUM_ATNS` and `ACT_SIZES` in both bindings; `[lander_policy] action_size` |
| adversary actions | the adversarial blocks at the start of `c_step` (index 19 = first adversary action) | `[adversary_policy] action_size`; `league/layout.py`; `league/disturbances.py` |
| reward | the dense reward and the termination chain in `c_step`; the reward keys | the trainers clamp it to [-1, 1]; the adversary reward in `league/runner.py` |
| success test | settle counter, on-pad test, first-contact limits, timeout in `c_step` | `settle_*`, `success_xy_tol`, `touchdown_*`; `add_log` reasons |
| disturbance channels | the filters at the start of `c_step`, their application after `decode_action`, their reset in `c_reset`, the adversary observations | the `adv_*` keys; the delivered-acceleration telemetry (27..29) is taken after thrust loss and misalignment, and the adversary torque is added after the telemetry |
| outage rule | the outage block in `c_step`, `pl_rcs_authority`, the torque groups, the failed-unit gate in `decode_action`, observations 20 and 40..55 | `adv_rcs_*` keys; `tests/test_environment.py` |
| severity | the sampling in `c_reset`, every use of `adv_envelope_scale` | `--severity-*` options; `league/opponents.py` (`weighted_lane_assignment`) |
| spawn | the cone block in `c_reset`, `sample_initial_attitude`, `cone_*`, `init_*` keys | the random-draw count (section 7) |
| hard-spawn replay | `c_reset` and the end of `c_step` | the campaign passes the replay options |
| logging | `struct Log` (floats only), `add_log`, `my_log` | some metrics are read by name in `league/foundation.py` |
| a new config key | a struct field and a `dict_get` line in `my_init` | `dict_get` is mandatory: add the key to both configs, or read it with `dict_get_unsafe` and a default |

### Recipe: changing the observation size

1. **Header**: write the new values in `compute_observations`. The lander part uses fixed indices 0..55 and
   `PL_NEARFIELD_BASE` (56) for 56..67; inserting inside it shifts the later indices and
   `PL_NEARFIELD_BASE`. The adversary part starts at `PL_LANDER_OBS_SIZE` and the outcome slot is
   `PL_OBS_SIZE - 1`, so both move by themselves. The non-finite guard covers `PL_OBS_SIZE`.
2. **Bindings**: set `PL_LANDER_OBS_SIZE` and `PL_OBS_SIZE` in both thin bindings. Keep the adversarial
   `PL_OBS_SIZE` = `PL_LANDER_OBS_SIZE` + 14.
3. **Configs**: `observation_size` in `[lander_policy]` and `[adversary_policy]`. `league/layout.py` checks
   that the adversary observation is the lander's plus 14, and the runner checks the compiled size.
4. **Native trainer**: takes the size from the compiled module; nothing to set.
5. **Rebuild** both builds.
6. **Consequences**: every checkpoint has an input layer of the old size, so every policy must be
   retrained, and campaigns refuse to resume after any edit of the header or bindings (protocol lock).
