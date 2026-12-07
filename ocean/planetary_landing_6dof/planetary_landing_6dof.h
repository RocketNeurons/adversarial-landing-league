// Planetary landing, six degrees of freedom: the simulator of the lunar landing league.
//
// One struct PlanetaryLanding6DOF is one environment. PufferLib's vector layer (src/vecenv.h)
// allocates thousands of them and calls, for each one:
//   c_reset(env)    new episode: spawn in the approach cone, draw the severity, clear faults
//   c_step(env)     read env->actions, advance 0.1 s, write env->observations, rewards, terminals
//   c_render(env)   raylib viewer, never used in training
// binding.c fills the struct from the [env] section of a config (my_init) and exports the
// statistics of finished episodes (my_log). docs/environment.md specifies everything below.
//
// Vehicle: a rigid cube of side 4 m and initial mass 10,334 kg, with the fixed inertia
// m0 side^2 / 6 = 27,557 kg m^2 about every axis, under lunar gravity (1.625 m/s^2).
//   - Main engine: throttle in [0, 27 kN] along body +z on a gimbal (+-6 deg, 0.2 deg/s).
//     Its thrust always passes through the center of mass, so it produces no torque.
//   - 16 on-off RCS thrusters of 440 N, four on each top corner (a lateral and a vertical
//     pair): attitude depends on them alone. Propellant flow counts main and RCS thrust.
//   - Four legs ending in feet on an 8 m square, with spring-damper-friction contact.
//
// Build switches, defined by the thin bindings before they include this file:
//   PL_ADVERSARIAL      the 25 disturbance commands and the 14 adversary-only observations
//   PL_OUTCOME_OBS      the last observation slot carries the outcome of the episode that ended
//   PL_LANDER_OBS_SIZE, PL_OBS_SIZE, PL_NUM_ATNS   68, 82, 44 (adversarial) or 68, 68, 19 (nominal)
// PL_ADVERSARIAL is tested with #ifdef: defining it as 0 still turns it on.
//
// Reading order: struct and helpers; physics (decode_action, ode_rhs_6dof, rk4_step_6dof,
// compute_contact_forces); observations (compute_observations); c_reset; c_step (actions,
// disturbances, dynamics, contact, termination, reward); rendering.

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"

#define PL_NUM_RCS  16   // attitude thrusters
#define PL_NUM_LEGS 4    // feet at the bottom corners, dropped by leg_length

#define PL_EPS 1e-6f

#ifndef PL_OUTCOME_OBS
#define PL_OUTCOME_OBS 0      // the nominal build has no outcome slot
#endif
#define PL_NEARFIELD_BASE 56  // near field after 40 state/health values and 16 RCS flags
#define PL_LANDER_NUM_ATNS 19 // lander actions: throttle, 16 RCS valves, 2 gimbal rates

// Render
#define PL_WIDTH  800
#define PL_HEIGHT 600

// Logging
typedef struct Log Log;
struct Log {
    float score;
    float episode_length;
    float fuel_consumption;
    float final_speed;
    float final_xy_dist;
    float final_tilt_deg;       // tilt of body +z from world +z at termination
    float final_omega;          // ||ω|| at termination
    float success_rate;
    float crash_rate;
    float timeout_rate;
    // Fraction of completed episodes that replayed a previously failed start.
    // This is a training diagnostic; evaluation keeps replay disabled.
    float hard_spawn_replay_rate;
    float landing_error;
    // Pinpoint precision: mean XY landing radius (m) over SUCCESSFUL episodes only.
    // Use this as the sweep metric (minimize). pinpoint_n is the success counter
    // used as a separate denominator at aggregation time. Crashed/timed-out
    // episodes contribute pinpoint_fallback meters so the metric stays well
    // defined when success_rate is low.
    float pinpoint_m;
    // Composite metric for fuel-efficient precision sweeps.
    // composite_m = XY_radius_or_fallback + 0.05 * fuel_burned_kg
    // Calibration: 400 kg fuel ≈ 20 m penalty, 1500 kg ≈ 75 m penalty.
    // Lower is strictly better in both dimensions. Goal: minimize.
    float composite_m;
    // Landing score of the paper, per episode: 1[success] * (1 - 0.002 * miss_m)
    // - 0.00002 * fuel_kg, so 1 pp of success = 5 m of precision = 500 kg of propellant.
    float landing_score;
    float first_contact_rate;
    float first_contact_speed;
    float first_contact_omega;
    float first_contact_xy;
    float first_contact_tilt;      // tilt (deg) at first ground contact
    float touchdown_violation_rate; // first contact outside the touchdown limits
    float off_pad_rate;
    float body_crash_rate;
    float peak_rcs_outages;
    float n;
};

// Client (rendering)
typedef struct Client Client;
struct Client {
    Camera3D camera;
    float cam_distance;
    float cam_azimuth;
    float cam_elevation;
    bool  is_dragging;
    Vector2 last_mouse;
    bool  follow_mode;
    Vector3 trail[2048];
    int trail_len;
    int trail_idx;
};

// Environment struct
typedef struct PlanetaryLanding6DOF PlanetaryLanding6DOF;
struct PlanetaryLanding6DOF {
    // Required by vecenv.h
    float* observations;
    float* actions;
    float* rewards;
    float* terminals;
    Log log;
    int num_agents;
    Client* client;
    unsigned int rng;

    // Simulation state
    float r[3];           // position (m)
    float v[3];           // velocity (m/s, inertial)
    float quat[4];        // attitude [w,x,y,z]; identity = body axes aligned with world
    float omega[3];       // body-frame angular velocity (rad/s)
    float mass;
    int   step;

    // Previous position (for reward)
    float r_prev[3];

    // Last forces/torques (for rendering and diagnostics)
    float Tnorm_main_last;   // main engine magnitude (N)
    int   rcs_on_last[PL_NUM_RCS];

    // Previous raw action
    float action_prev[PL_LANDER_NUM_ATNS];

    // Health-aware telemetry. These are causal onboard-style signals, not
    // privileged adversary actions. The actor sees the actuator contribution
    // and measured motion, allowing its recurrent state to infer unmodelled
    // external forces/torques from their residual.
    float actuator_accel_body_last[3];
    float actuator_alpha_body_last[3];
    float measured_accel_world_last[3];
    float measured_alpha_body_last[3];
    float main_thrust_health_last;
    float rcs_thrust_health_last;

    // Gimbal state: main engine thrust vector deflection (degrees, body frame).
    // Pitch rotates around body-X; yaw rotates around body-Y.
    float gimbal_pitch_deg;     // current pitch deflection (deg, ±gimbal_angle_max_deg)
    float gimbal_yaw_deg;       // current yaw deflection   (deg, ±gimbal_angle_max_deg)
    float gimbal_angle_max_deg; // Apollo LM: ±6°
    float gimbal_rate_deg_s;    // Apollo LM: 0.2°/s

    float episode_return;

    // Inertia (diagonal, body frame)
    float Ixx, Iyy, Izz;

    // RCS geometry (16 thrusters): position in body frame and direction in body frame.
    // Filled in init() based on side length.
    float rcs_pos[PL_NUM_RCS][3];
    float rcs_dir[PL_NUM_RCS][3];

    // Contact-leg foot positions in the body frame. Filled in init().
    float leg_foot[PL_NUM_LEGS][3];

    // Configurable parameters (from .ini)
    float dt;
    int   nsteps;
    float g_moon;
    float g0;
    float m0;
    float isp;
    float t_max;
    float side;
    float rcs_thrust;
    float leg_length;
    float leg_spread;      // half-width of the foot square in body XY (m)

    // Contact model parameters
    float contact_k;
    float contact_c;
    float contact_mu;
    float contact_vt_smooth;

    // Settled-landing thresholds
    float settle_speed_tol;
    float settle_omega_tol;
    float settle_tilt_max_deg;
    int   settle_min_feet;
    int   settle_steps;

    // Number of consecutive steps the lander has been in a “settled” state.
    int   settle_counter;

    // Foot contact state for rendering / logging (last step).
    int   foot_contact_last[PL_NUM_LEGS];

    // Reference velocity field
    float vref_v_min;
    float vref_v_max;
    float vref_d0;
    float vref_h_gate;
    float vref_r_switch;
    float vref_r0_xy;

    // Observation normalization
    float obs_pos_scale;
    float obs_vel_scale;
    float obs_omega_scale;

    // Success criteria
    float success_xy_tol;
    float success_z_tol;
    float success_speed_tol;

    // Reward
    float reward_fuel_w;
    float reward_ctrl_w;
    float reward_scale;
    float success_bonus;
    float precision_bonus;     // quadratic terminal bonus at success: bonus*(1 - d_xy/xy_tol)^2
    float pinpoint_fallback;   // meters credited to pinpoint_m on non-success episodes
    float crash_cost;
    // Steady flight: per-step penalty reward_att_w * [(|w|/settle_omega_tol)^2 +
    // (tilt/settle_tilt_max_deg)^2] over the whole descent (0 = off). It removes the tilted,
    // rotating descent (down spiral) that landers adopted under disturbances without it.
    float reward_att_w;
    // Touchdown limits at the FIRST ground contact (0 = off). A first contact above any
    // limit ends the episode as a failure, so the limits hold at touchdown and not only
    // once the lander has settled.
    float touchdown_speed_max;
    float touchdown_omega_max;
    float touchdown_tilt_max_deg;

    // Initial state spread (the spawn cone is below)
    float init_mass_spread;
    float init_tilt_max_deg;
    float init_omega_max;

    // Spawn cone: every episode starts inside an inverted cone above the pad
    float cone_min_z;            // minimum spawn altitude (m)
    float cone_max_z;            // maximum spawn altitude = cone height (m)
    float cone_base_r;           // XY radius at cone_max_z (m)
    float cone_vel_jitter;       // fractional transverse velocity jitter [0,1]

#ifdef PL_ADVERSARIAL
    // Learned adversary limits. Actions never set physical values directly:
    // force/torque/effectiveness are low-pass filtered and misalignment is
    // rate-limited. This removes the one-step engine-kill exploit.
    float adv_force_max;
    float adv_torque_max;
    float adv_force_smooth;
    float adv_torque_smooth;
    float adv_thrust_loss_max;
    float adv_thrust_smooth;
    float adv_misalign_max_deg;
    float adv_misalign_rate_deg_s;
    float adv_alt_gate;
    float adv_envelope_min;
    float adv_envelope_max;
    float adv_nominal_probability;
    int   adv_envelope_bins;
    int   adv_envelope_bin;

    // Failure-conditioned initial-state replay for defender training. A failed
    // cone-spawn state may be retried a bounded number of times, concentrating
    // updates on difficult starts without changing the evaluation distribution.
    float hard_spawn_replay_probability;
    int   hard_spawn_replay_max_chain;
    int   hard_spawn_replay_pending;
    int   hard_spawn_replay_count;
    int   hard_spawn_cache_valid;
    int   episode_hard_spawn_replay;
    float hard_spawn_r[3];
    float hard_spawn_v[3];
    float hard_spawn_quat[4];
    float hard_spawn_omega[3];
    float hard_spawn_mass;
    float hard_spawn_envelope_scale;

    float adv_force_world[3];
    float adv_torque_body[3];
    float adv_thrust_scale;
    float adv_misalign_pitch_deg;
    float adv_misalign_yaw_deg;
    float adv_envelope_scale;
#endif
    // Individual RCS health and first-contact telemetry. Outages are only ever
    // set by the adversarial build; the nominal build keeps all units on
    // so its observation layout matches the adversarial lander prefix.
    float adv_rcs_thresholds[4];
    int adv_rcs_caps[4];
    float adv_rcs_dwell_seconds;
    int adv_rcs_countdown;
    int adv_rcs_off[PL_NUM_RCS];
    // Feasibility limit: outages never leave fewer than this many working
    // units on any of the six body torque directions (0 = unlimited).
    int adv_rcs_min_alive_per_axis;
    // Authority limit: an outage set is admitted only if the remaining
    // units can still produce at least this multiple of the adversary's body
    // torque bound about every axis (0 = off). The per-axis count alone leaves
    // body diagonals unprotected: three outages can remove all torque about one.
    float adv_rcs_authority_margin;
    int adv_rcs_latch;                   // 1 = outages are permanent until episode reset
    unsigned int rcs_torque_groups[6];   // bitmask of units producing +x,-x,+y,-y,+z,-z torque
    int contact_recorded;
    float contact_speed, contact_omega, contact_xy, contact_tilt;
    int touchdown_violation;
    int off_pad_termination;
    int peak_rcs_outages;
    int nearfield_obs;   // runtime switch: 0 writes zeros (same ABI, for ablations)
#if PL_OUTCOME_OBS
    // Outcome of the episode that ended on the previous step: +1 success,
    // -1 crash/off-pad/timeout/invalid state, 0 otherwise. Exposed for one
    // step after an auto-reset so the trainer can shape attacker rewards.
    float last_outcome;
#endif
};

// Utility
static inline float pl_clip(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}
static inline float pl_norm3(const float v[3]) {
    return sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
}
static inline float pl_norm2(float x, float y) {
    return sqrtf(x*x + y*y);
}
static inline float pl_dot3(const float a[3], const float b[3]) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
static inline void pl_cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1]*b[2] - a[2]*b[1];
    out[1] = a[2]*b[0] - a[0]*b[2];
    out[2] = a[0]*b[1] - a[1]*b[0];
}
static inline float pl_randf(unsigned int* rng) {
    return (float)rand_r(rng) / (float)RAND_MAX;
}
static inline float pl_uniform(unsigned int* rng, float lo, float hi) {
    return lo + pl_randf(rng) * (hi - lo);
}

// Quaternion helpers (Hamilton convention, [w,x,y,z])
static inline void pl_quat_normalize(float q[4]) {
    float n = sqrtf(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    if (n < PL_EPS) { q[0] = 1.0f; q[1] = q[2] = q[3] = 0.0f; return; }
    q[0] /= n; q[1] /= n; q[2] /= n; q[3] /= n;
}

// Rotate vector v from body to world: v_w = q * v_b * q_conj.
static inline void pl_quat_rotate(const float q[4], const float v[3], float out[3]) {
    float w = q[0], x = q[1], y = q[2], z = q[3];
    // v_w = v + 2 * cross(qv, cross(qv, v) + w * v)
    float qv[3] = { x, y, z };
    float c1[3];
    pl_cross3(qv, v, c1);
    c1[0] += w * v[0];
    c1[1] += w * v[1];
    c1[2] += w * v[2];
    float c2[3];
    pl_cross3(qv, c1, c2);
    out[0] = v[0] + 2.0f * c2[0];
    out[1] = v[1] + 2.0f * c2[1];
    out[2] = v[2] + 2.0f * c2[2];
}

// Rotate vector v from world to body: v_b = q_conj * v_w * q  (use negated qv).
static inline void pl_quat_rotate_inv(const float q[4], const float v[3], float out[3]) {
    float qc[4] = { q[0], -q[1], -q[2], -q[3] };
    pl_quat_rotate(qc, v, out);
}

// Quaternion derivative q̇ = 0.5 * q ⊗ (0, ω_body)
static inline void pl_quat_dot(const float q[4], const float w[3], float dq[4]) {
    float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    float wx = w[0], wy = w[1], wz = w[2];
    dq[0] = 0.5f * (-qx*wx - qy*wy - qz*wz);
    dq[1] = 0.5f * ( qw*wx + qy*wz - qz*wy);
    dq[2] = 0.5f * ( qw*wy - qx*wz + qz*wx);
    dq[3] = 0.5f * ( qw*wz + qx*wy - qy*wx);
}

// Build a quaternion from axis-angle
static inline void pl_quat_from_axis_angle(const float axis[3], float ang, float q[4]) {
    float n = pl_norm3(axis);
    if (n < PL_EPS) { q[0] = 1.0f; q[1] = q[2] = q[3] = 0.0f; return; }
    float s = sinf(0.5f * ang) / n;
    q[0] = cosf(0.5f * ang);
    q[1] = axis[0] * s;
    q[2] = axis[1] * s;
    q[3] = axis[2] * s;
}

// Quaternion multiplication q = a * b
static inline void pl_quat_mul(const float a[4], const float b[4], float q[4]) {
    q[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    q[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    q[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    q[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}

// Reference velocity field

static void compute_vref(const PlanetaryLanding6DOF* env, const float r[3], float vref[3]) {
    float d_pad = pl_norm3(r);
    float d_xy  = pl_norm2(r[0], r[1]);

    float beta = d_xy / (d_xy + env->vref_r_switch + PL_EPS);
    float r_virt[3] = { r[0], r[1], r[2] - beta * env->vref_h_gate };
    float d_virt = pl_norm3(r_virt);

    float s = env->vref_v_min
        + (env->vref_v_max - env->vref_v_min) * d_pad / (d_pad + env->vref_d0 + PL_EPS);

    float u_to_virt[3];
    if (d_virt < PL_EPS) {
        u_to_virt[0] = 0.0f; u_to_virt[1] = 0.0f; u_to_virt[2] = -1.0f;
    } else {
        u_to_virt[0] = -r_virt[0] / d_virt;
        u_to_virt[1] = -r_virt[1] / d_virt;
        u_to_virt[2] = -r_virt[2] / d_virt;
    }

    float alpha = d_xy / (d_xy + env->vref_r0_xy + PL_EPS);
    float u_raw[3] = {
        alpha * u_to_virt[0],
        alpha * u_to_virt[1],
        alpha * u_to_virt[2] + (1.0f - alpha) * (-1.0f)
    };
    float u_raw_norm = pl_norm3(u_raw);
    float u[3];
    if (u_raw_norm < PL_EPS) {
        u[0] = 0.0f; u[1] = 0.0f; u[2] = -1.0f;
    } else {
        u[0] = u_raw[0] / u_raw_norm;
        u[1] = u_raw[1] / u_raw_norm;
        u[2] = u_raw[2] / u_raw_norm;
    }

    vref[0] = s * u[0];
    vref[1] = s * u[1];
    vref[2] = s * u[2];
}

// RCS geometry init
//
// Cube side = side; half = h. Top face at z = +h.
// Corners (top):
//   A: (+h,+h,+h)  →  ±x, ±z
//   B: (-h,-h,+h)  →  ±y, ±z
//   C: (+h,-h,+h)  →  ±y, ±z
//   D: (-h,+h,+h)  →  ±x, ±z
// That gives 4 ±x, 4 ±y, 8 ±z thrusters. Total = 16.

static void init_rcs_layout(PlanetaryLanding6DOF* env) {
    float h = 0.5f * env->side;
    float corners[4][3] = {
        { +h, +h, +h },  // A
        { -h, -h, +h },  // B
        { +h, -h, +h },  // C
        { -h, +h, +h },  // D
    };
    // Per-corner active axes other than z. Each corner also has ±z.
    // A: x ; B: y ; C: y ; D: x
    int axis[4] = { 0, 1, 1, 0 };

    int k = 0;
    for (int c = 0; c < 4; c++) {
        // Lateral pair (±axis[c])
        for (int s = 0; s < 2; s++) {
            float dir[3] = {0,0,0};
            dir[axis[c]] = (s == 0) ? +1.0f : -1.0f;
            env->rcs_pos[k][0] = corners[c][0];
            env->rcs_pos[k][1] = corners[c][1];
            env->rcs_pos[k][2] = corners[c][2];
            env->rcs_dir[k][0] = dir[0];
            env->rcs_dir[k][1] = dir[1];
            env->rcs_dir[k][2] = dir[2];
            k++;
        }
        // Vertical pair (±z)
        for (int s = 0; s < 2; s++) {
            float dir[3] = { 0, 0, (s == 0) ? +1.0f : -1.0f };
            env->rcs_pos[k][0] = corners[c][0];
            env->rcs_pos[k][1] = corners[c][1];
            env->rcs_pos[k][2] = corners[c][2];
            env->rcs_dir[k][0] = dir[0];
            env->rcs_dir[k][1] = dir[1];
            env->rcs_dir[k][2] = dir[2];
            k++;
        }
    }
    // k should equal 16
    // Six units serve each of +-x and +-y, four each of +-z (r x d has a component along
    // the direction).
    memset(env->rcs_torque_groups, 0, sizeof(env->rcs_torque_groups));
    for (int i = 0; i < PL_NUM_RCS; i++) {
        const float* r = env->rcs_pos[i];
        const float* d = env->rcs_dir[i];
        float tau[3] = { r[1] * d[2] - r[2] * d[1],
                         r[2] * d[0] - r[0] * d[2],
                         r[0] * d[1] - r[1] * d[0] };
        for (int a = 0; a < 3; a++) {
            if (tau[a] > PL_EPS)  env->rcs_torque_groups[2 * a]     |= 1u << i;
            if (tau[a] < -PL_EPS) env->rcs_torque_groups[2 * a + 1] |= 1u << i;
        }
    }
}

#ifdef PL_ADVERSARIAL   // only the outage rule of the adversarial build needs it
// Worst-direction RCS torque authority with the units in off_mask failed: the
// radius of the largest zero-centred ball inside the set of torques reachable
// with valve duty cycles in [0, 1] (a zonotope). Every facet of a 3-D zonotope
// is spanned by two generators, so the smallest support value over the normals
// of all generator pairs is exact. The main engine acts through the centre of
// mass, so the RCS is the only attitude actuator.
static float pl_rcs_authority(const PlanetaryLanding6DOF* env, unsigned int off_mask) {
    float tau[PL_NUM_RCS][3];
    int n = 0;
    for (int i = 0; i < PL_NUM_RCS; i++) {
        if ((off_mask >> i) & 1u) continue;
        float f[3] = { env->rcs_dir[i][0] * env->rcs_thrust,
                       env->rcs_dir[i][1] * env->rcs_thrust,
                       env->rcs_dir[i][2] * env->rcs_thrust };
        pl_cross3(env->rcs_pos[i], f, tau[n++]);
    }
    float best = INFINITY;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            float normal[3];
            pl_cross3(tau[i], tau[j], normal);
            float len = pl_norm3(normal);
            if (len <= 1e-6f * pl_norm3(tau[i]) * pl_norm3(tau[j])) continue;  // parallel pair
            float up = 0.0f, down = 0.0f;   // support values along +normal and -normal
            for (int k = 0; k < n; k++) {
                float d = (normal[0] * tau[k][0] + normal[1] * tau[k][1]
                           + normal[2] * tau[k][2]) / len;
                if (d > 0.0f)
                    up += d;
                else
                    down -= d;
            }
            best = fminf(best, fminf(up, down));
        }
    }
    return isinf(best) ? 0.0f : best;   // fewer than two independent torques: no authority
}
#endif

// Contact legs
// 4 feet at the bottom corners of the cube, dropped vertically by leg_length.

static void init_leg_layout(PlanetaryLanding6DOF* env) {
    float h  = 0.5f * env->side;
    float sp = env->leg_spread;          // half-width of foot square
    float fz = -(h + env->leg_length);   // foot z in body frame
    int k = 0;
    for (int sx = -1; sx <= 1; sx += 2) {
        for (int sy = -1; sy <= 1; sy += 2) {
            env->leg_foot[k][0] = (float)sx * sp;
            env->leg_foot[k][1] = (float)sy * sp;
            env->leg_foot[k][2] = fz;
            k++;
        }
    }
}

// Returns the smallest world-z among the leg feet (and writes the index).
// Used for diagnostics only — the actual contact response is in the ODE RHS.
static float lowest_foot_z(const PlanetaryLanding6DOF* env, int* idx_out) {
    float zmin = 1e30f;
    int idx = 0;
    for (int i = 0; i < PL_NUM_LEGS; i++) {
        float fw[3];
        pl_quat_rotate(env->quat, env->leg_foot[i], fw);
        float z = env->r[2] + fw[2];
        if (z < zmin) { zmin = z; idx = i; }
    }
    if (idx_out) *idx_out = idx;
    return zmin;
}

// Returns the smallest world-z among the 8 cube body corners. If this drops
// below 0 the actual cube has hit the ground — that's a hard crash.
static float lowest_body_corner_z(const PlanetaryLanding6DOF* env) {
    float h = 0.5f * env->side;
    float zmin = 1e30f;
    for (int sx = -1; sx <= 1; sx += 2) {
        for (int sy = -1; sy <= 1; sy += 2) {
            for (int sz = -1; sz <= 1; sz += 2) {
                float c_b[3] = { (float)sx*h, (float)sy*h, (float)sz*h };
                float c_w[3];
                pl_quat_rotate(env->quat, c_b, c_w);
                float z = env->r[2] + c_w[2];
                if (z < zmin) zmin = z;
            }
        }
    }
    return zmin;
}

// Contact forces (penalty model + smooth Coulomb friction)
//
// For each foot whose world z < 0:
//   F_n_z = max(0, k * depth - c * v_foot_z)            (Kelvin–Voigt normal)
//   F_t   = -mu * |F_n| * v_t / sqrt(|v_t|^2 + vt_smooth^2)   (smooth Coulomb)
// Forces are converted to body frame and accumulated as body force + torque
// (lever arm = foot position in body frame).
//
// Inputs: r,v,q,ω from X. Foot geometry from env. Outputs sum F_b, τ_b in body
// frame and the count of feet currently in contact.

static void compute_contact_forces(const float X[14],
                                   const PlanetaryLanding6DOF* env,
                                   float F_b_out[3], float tau_b_out[3],
                                   int* n_contacts_out,
                                   int contacts_out[PL_NUM_LEGS]) {
    F_b_out[0] = F_b_out[1] = F_b_out[2] = 0.0f;
    tau_b_out[0] = tau_b_out[1] = tau_b_out[2] = 0.0f;
    int n_c = 0;
    if (contacts_out) memset(contacts_out, 0, PL_NUM_LEGS * sizeof(int));

    const float* q = &X[6];
    const float* w_b = &X[10];
    float r_w[3] = { X[0], X[1], X[2] };
    float v_w[3] = { X[3], X[4], X[5] };

    // ω in world frame (for foot velocity calc).
    float w_w[3];
    pl_quat_rotate(q, w_b, w_w);

    float k_c   = env->contact_k;
    float c_c   = env->contact_c;
    float mu    = env->contact_mu;
    float v_smt = env->contact_vt_smooth;

    for (int i = 0; i < PL_NUM_LEGS; i++) {
        // Foot position in world frame
        float arm_w[3];
        pl_quat_rotate(q, env->leg_foot[i], arm_w);
        float f_w[3] = { r_w[0] + arm_w[0], r_w[1] + arm_w[1], r_w[2] + arm_w[2] };
        if (f_w[2] >= 0.0f) continue;

        // Foot velocity in world frame: v_foot = v_com + ω_w × arm_w
        float wxa[3];
        pl_cross3(w_w, arm_w, wxa);
        float v_f[3] = { v_w[0] + wxa[0], v_w[1] + wxa[1], v_w[2] + wxa[2] };

        float depth = -f_w[2];
        // Kelvin–Voigt normal: spring + damper, clamp ≥ 0 (no pulling).
        // Hunt–Crossley-style cap on the damper: limit the damper contribution
        // to at most PL_DAMP_CAP_RATIO × the spring contribution. This keeps
        // F_n bounded and prevents a runaway feedback loop where high spin
        // produces a huge damper force (via foot velocity from ω×arm), which
        // torques the body into even higher spin within a single RK4 step.
        const float PL_DAMP_CAP_RATIO = 4.0f;
        float F_spring = k_c * depth;                         // ≥ 0
        float F_damp_raw = -c_c * v_f[2];                     // >0 only if v_z<0
        if (F_damp_raw < 0.0f) F_damp_raw = 0.0f;
        float F_damp_cap = PL_DAMP_CAP_RATIO * F_spring;
        float F_damp = (F_damp_raw < F_damp_cap) ? F_damp_raw : F_damp_cap;
        float Fnz = F_spring + F_damp;
        // (Hard absolute safety cap: ≤ ~100× lunar weight per foot.)
        const float PL_FN_HARD_CAP = 2.0e6f;
        if (Fnz > PL_FN_HARD_CAP) Fnz = PL_FN_HARD_CAP;

        // Tangential friction (smooth Coulomb)
        float vt_norm = sqrtf(v_f[0]*v_f[0] + v_f[1]*v_f[1] + v_smt*v_smt);
        float scale = -mu * Fnz / vt_norm;
        float F_w[3] = {
            scale * v_f[0],
            scale * v_f[1],
            Fnz
        };

        // Convert world force to body force, accumulate, and add torque.
        float F_b[3];
        pl_quat_rotate_inv(q, F_w, F_b);
        F_b_out[0] += F_b[0];
        F_b_out[1] += F_b[1];
        F_b_out[2] += F_b[2];
        float tau_i[3];
        pl_cross3(env->leg_foot[i], F_b, tau_i);
        tau_b_out[0] += tau_i[0];
        tau_b_out[1] += tau_i[1];
        tau_b_out[2] += tau_i[2];

        n_c++;
        if (contacts_out) contacts_out[i] = 1;
    }

    if (n_contacts_out) *n_contacts_out = n_c;
}

// Action decoding
static void decode_action(const PlanetaryLanding6DOF* env, const float action[PL_NUM_ATNS],
                          float F_main_body[3], float* main_mag,
                          float F_rcs_body[3], float tau_body[3],
                          float* fuel_mass_flow,
                          int rcs_on[PL_NUM_RCS]) {
    // Main throttle [-1,1] -> [0, T_max], along body +z
    float throttle = 0.5f * (pl_clip(action[0], -1.0f, 1.0f) + 1.0f);
    float main_thrust = throttle * env->t_max;
    // Apply gimbal deflection: pitch around body-X, then yaw around body-Y.
    // Thrust direction in body frame: (cp*sy, -sp, cp*cy)
    // where cp=cos(pitch), sp=sin(pitch), cy=cos(yaw), sy=sin(yaw).
    float tp = env->gimbal_pitch_deg * ((float)M_PI / 180.0f);
    float ty = env->gimbal_yaw_deg   * ((float)M_PI / 180.0f);
    float cp = cosf(tp), sp = sinf(tp);
    float cy = cosf(ty), sy = sinf(ty);
    F_main_body[0] = main_thrust * cp * sy;
    F_main_body[1] = main_thrust * (-sp);
    F_main_body[2] = main_thrust * cp * cy;
    *main_mag = main_thrust;

    F_rcs_body[0] = F_rcs_body[1] = F_rcs_body[2] = 0.0f;
    tau_body[0]   = tau_body[1]   = tau_body[2]   = 0.0f;

    int n_on = 0;
    for (int i = 0; i < PL_NUM_RCS; i++) {
        int on = (action[i + 1] > 0.0f) ? 1 : 0;
        if (env->adv_rcs_off[i]) on = 0; // stuck-closed: no force or fuel flow
        rcs_on[i] = on;
        if (!on) continue;
        n_on++;
        float Fi[3] = {
            env->rcs_dir[i][0] * env->rcs_thrust,
            env->rcs_dir[i][1] * env->rcs_thrust,
            env->rcs_dir[i][2] * env->rcs_thrust
        };
        F_rcs_body[0] += Fi[0];
        F_rcs_body[1] += Fi[1];
        F_rcs_body[2] += Fi[2];

        float ti[3];
        pl_cross3(env->rcs_pos[i], Fi, ti);
        tau_body[0] += ti[0];
        tau_body[1] += ti[1];
        tau_body[2] += ti[2];
    }

    // Mass flow: total propellant burn rate = total thrust magnitude / (Isp*g0)
    // Treat all thrusters as consuming the same Isp.
    float total_mag = main_thrust + (float)n_on * env->rcs_thrust;
    *fuel_mass_flow = total_mag / (env->isp * env->g0 + PL_EPS);
}

// ODE RHS
//
// State X[14] = [r(3), v(3), q(4), omega(3), m]
// Inputs (constant over a step):
//   F_main_body, F_rcs_body, tau_body, mass_flow, perturbation accel a_pert[3]
//
// Inertia is diagonal with Ixx=Iyy=Izz (spherical top), so omega × (I·omega) = 0
// when I is isotropic. We keep the general form for robustness.

static void ode_rhs_6dof(const float X[14],
                         const float F_main_b[3], const float F_rcs_b[3],
                         const float tau_b[3], float mass_flow,
                         const float a_pert[3], float g_moon,
                         float Ixx, float Iyy, float Izz,
                         const PlanetaryLanding6DOF* env,
                         float dX[14]) {
    float m = X[13];
    if (m < 1.0f) m = 1.0f;
    const float* q = &X[6];
    const float* w = &X[10];

    // Contact forces (computed at the *current* state; included in the RK4
    // intermediate evaluations, so the integrator sees a continuous f(X)).
    float F_c_b[3], tau_c_b[3];
    int n_c = 0;
    compute_contact_forces(X, env, F_c_b, tau_c_b, &n_c, NULL);

    // Body force in world frame (thrusters + contact)
    float F_body[3] = {
        F_main_b[0] + F_rcs_b[0] + F_c_b[0],
        F_main_b[1] + F_rcs_b[1] + F_c_b[1],
        F_main_b[2] + F_rcs_b[2] + F_c_b[2]
    };
    float F_world[3];
    pl_quat_rotate(q, F_body, F_world);

    // dr/dt = v
    dX[0] = X[3]; dX[1] = X[4]; dX[2] = X[5];
    // dv/dt = F_world/m + g + a_pert
    dX[3] = F_world[0] / m + a_pert[0];
    dX[4] = F_world[1] / m + a_pert[1];
    dX[5] = F_world[2] / m + a_pert[2] - g_moon;

    // dq/dt = 0.5 * q ⊗ (0, ω)
    float dq[4];
    pl_quat_dot(q, w, dq);
    dX[6] = dq[0]; dX[7] = dq[1]; dX[8] = dq[2]; dX[9] = dq[3];

    // dω/dt = I^-1 * (τ_thrust + τ_contact - ω × (I·ω))
    float Iw[3] = { Ixx * w[0], Iyy * w[1], Izz * w[2] };
    float wIw[3];
    pl_cross3(w, Iw, wIw);
    dX[10] = (tau_b[0] + tau_c_b[0] - wIw[0]) / Ixx;
    dX[11] = (tau_b[1] + tau_c_b[1] - wIw[1]) / Iyy;
    dX[12] = (tau_b[2] + tau_c_b[2] - wIw[2]) / Izz;

    // dm/dt = -mass_flow
    dX[13] = -mass_flow;
}

// RK4 integrator
static void rk4_step_6dof(float X[14],
                          const float F_main_b[3], const float F_rcs_b[3],
                          const float tau_b[3], float mass_flow,
                          const float a_pert[3], float dt, float g_moon,
                          float Ixx, float Iyy, float Izz,
                          const PlanetaryLanding6DOF* env) {
    float k1[14], k2[14], k3[14], k4[14], Xt[14];
    ode_rhs_6dof(X, F_main_b, F_rcs_b, tau_b, mass_flow, a_pert, g_moon, Ixx, Iyy, Izz, env, k1);
    for (int i = 0; i < 14; i++) Xt[i] = X[i] + 0.5f * dt * k1[i];
    ode_rhs_6dof(Xt, F_main_b, F_rcs_b, tau_b, mass_flow, a_pert, g_moon, Ixx, Iyy, Izz, env, k2);
    for (int i = 0; i < 14; i++) Xt[i] = X[i] + 0.5f * dt * k2[i];
    ode_rhs_6dof(Xt, F_main_b, F_rcs_b, tau_b, mass_flow, a_pert, g_moon, Ixx, Iyy, Izz, env, k3);
    for (int i = 0; i < 14; i++) Xt[i] = X[i] + dt * k3[i];
    ode_rhs_6dof(Xt, F_main_b, F_rcs_b, tau_b, mass_flow, a_pert, g_moon, Ixx, Iyy, Izz, env, k4);
    for (int i = 0; i < 14; i++)
        X[i] = X[i] + dt / 6.0f * (k1[i] + 2.0f*k2[i] + 2.0f*k3[i] + k4[i]);

    // Renormalize quaternion
    float qn = sqrtf(X[6]*X[6] + X[7]*X[7] + X[8]*X[8] + X[9]*X[9]);
    if (qn > PL_EPS && isfinite(qn)) {
        X[6] /= qn; X[7] /= qn; X[8] /= qn; X[9] /= qn;
    } else {
        X[6] = 1.0f; X[7] = X[8] = X[9] = 0.0f;
    }

    // Note: mass clamp is *not* a NaN guard (NaN<1.0f is false). The c_step
    // sanitizer below catches any non-finite slip-through and ends the episode.
    if (isfinite(X[13])) {
        if (X[13] < 1.0f) X[13] = 1.0f;
    } else {
        X[13] = 1.0f;
    }
}

// Observations
static void compute_observations(PlanetaryLanding6DOF* env) {
    float r_obs[3], v_obs[3];
    for (int i = 0; i < 3; i++) {
        r_obs[i] = env->r[i];
        v_obs[i] = env->v[i];
    }

    float vref[3];
    compute_vref(env, r_obs, vref);

    env->observations[0] = pl_clip(r_obs[0] / env->obs_pos_scale, -1.0f, 1.0f);
    env->observations[1] = pl_clip(r_obs[1] / env->obs_pos_scale, -1.0f, 1.0f);
    env->observations[2] = pl_clip(r_obs[2] / env->obs_pos_scale, -1.0f, 1.0f);
    env->observations[3] = pl_clip(v_obs[0] / env->obs_vel_scale, -1.0f, 1.0f);
    env->observations[4] = pl_clip(v_obs[1] / env->obs_vel_scale, -1.0f, 1.0f);
    env->observations[5] = pl_clip(v_obs[2] / env->obs_vel_scale, -1.0f, 1.0f);
    env->observations[6] = pl_clip(vref[0]  / env->obs_vel_scale, -1.0f, 1.0f);
    env->observations[7] = pl_clip(vref[1]  / env->obs_vel_scale, -1.0f, 1.0f);
    env->observations[8] = pl_clip(vref[2]  / env->obs_vel_scale, -1.0f, 1.0f);
    // Quaternion already in [-1,1]
    env->observations[9]  = env->quat[0];
    env->observations[10] = env->quat[1];
    env->observations[11] = env->quat[2];
    env->observations[12] = env->quat[3];
    // Angular velocity
    env->observations[13] = pl_clip(env->omega[0] / env->obs_omega_scale, -1.0f, 1.0f);
    env->observations[14] = pl_clip(env->omega[1] / env->obs_omega_scale, -1.0f, 1.0f);
    env->observations[15] = pl_clip(env->omega[2] / env->obs_omega_scale, -1.0f, 1.0f);
    // Gimbal angles normalized to [-1,1] by max deflection
    float g_scale = env->gimbal_angle_max_deg > PL_EPS ? env->gimbal_angle_max_deg : 6.0f;
    env->observations[16] = env->gimbal_pitch_deg / g_scale;
    env->observations[17] = env->gimbal_yaw_deg   / g_scale;

    // Health-aware lander suffix (18:40). Internal actuator state is explicit;
    // external perturbations remain latent and must be inferred from motion.
    env->observations[18] = pl_clip(env->mass / (env->m0 + PL_EPS), 0.0f, 1.1f);
    env->observations[19] = pl_clip(env->main_thrust_health_last, 0.0f, 1.0f);
    env->observations[20] = pl_clip(env->rcs_thrust_health_last, 0.0f, 1.0f);
    env->observations[21] = pl_clip(env->gimbal_rate_deg_s / 0.2f, 0.0f, 1.0f);
    env->observations[22] = env->observations[21];
    env->observations[23] = env->step > 0
        ? 0.5f * (pl_clip(env->action_prev[0], -1.0f, 1.0f) + 1.0f)
        : 0.0f;
    float rcs_duty = 0.0f;
    for (int i = 0; i < PL_NUM_RCS; i++) rcs_duty += (float)env->rcs_on_last[i];
    env->observations[24] = rcs_duty / (float)PL_NUM_RCS;
    env->observations[25] = pl_clip(env->action_prev[17], -1.0f, 1.0f);
    env->observations[26] = pl_clip(env->action_prev[18], -1.0f, 1.0f);
    for (int i = 0; i < 3; i++) {
        env->observations[27 + i] = pl_clip(env->actuator_accel_body_last[i] / 10.0f, -1.0f, 1.0f);
        env->observations[30 + i] = pl_clip(env->actuator_alpha_body_last[i] / 5.0f, -1.0f, 1.0f);
        env->observations[33 + i] = pl_clip(env->measured_accel_world_last[i] / 10.0f, -1.0f, 1.0f);
        env->observations[36 + i] = pl_clip(env->measured_alpha_body_last[i] / 5.0f, -1.0f, 1.0f);
    }
    env->observations[39] = pl_clip(
        (float)env->step / (float)(env->nsteps > 0 ? env->nsteps : 1), 0.0f, 1.0f);
    for (int i = 0; i < PL_NUM_RCS; i++)
        env->observations[40 + i] = env->adv_rcs_off[i] ? 0.0f : 1.0f;
    {
        // Near-field resolution (56:62). The global scales above (3 km, 100 m/s)
        // leave 1 m of altitude ~3e-4 of input range near the pad.
        const int nf = PL_NEARFIELD_BASE;
        int foot_idx = 0;
        float h_foot = lowest_foot_z(env, &foot_idx);
        env->observations[nf + 0] = pl_clip(h_foot / 50.0f, -1.0f, 1.0f);
        env->observations[nf + 1] = pl_clip(r_obs[0] / 50.0f, -1.0f, 1.0f);
        env->observations[nf + 2] = pl_clip(r_obs[1] / 50.0f, -1.0f, 1.0f);
        for (int i = 0; i < 3; i++)
            env->observations[nf + 3 + i] = pl_clip(v_obs[i] / 5.0f, -1.0f, 1.0f);

        // Disturbance-observer residual (62:68): measured motion minus the
        // modelled actuator, gravity and gyroscopic terms, i.e. the external
        // (adversarial/contact) acceleration the policy would otherwise have
        // to infer by learning the body-to-world rotation itself. Derived
        // only from quantities already in the observation vector.
        float act_world[3];
        pl_quat_rotate(env->quat, env->actuator_accel_body_last, act_world);
        float a_ext[3] = {
            env->measured_accel_world_last[0] - act_world[0],
            env->measured_accel_world_last[1] - act_world[1],
            env->measured_accel_world_last[2] - act_world[2] + env->g_moon,
        };
        const float* w = env->omega;
        float Iw[3] = { env->Ixx * w[0], env->Iyy * w[1], env->Izz * w[2] };
        float wIw[3];
        pl_cross3(w, Iw, wIw);
        float alpha_ext[3] = {
            env->measured_alpha_body_last[0] - env->actuator_alpha_body_last[0]
                + wIw[0] / fmaxf(env->Ixx, 1.0f),
            env->measured_alpha_body_last[1] - env->actuator_alpha_body_last[1]
                + wIw[1] / fmaxf(env->Iyy, 1.0f),
            env->measured_alpha_body_last[2] - env->actuator_alpha_body_last[2]
                + wIw[2] / fmaxf(env->Izz, 1.0f),
        };
        // Before the first step there is no measurement: report zero.
        for (int i = 0; i < 3; i++) {
            env->observations[nf + 6 + i] =
                env->step > 0 ? pl_clip(a_ext[i] / 0.5f, -1.0f, 1.0f) : 0.0f;
            env->observations[nf + 9 + i] =
                env->step > 0 ? pl_clip(alpha_ext[i] / 0.25f, -1.0f, 1.0f) : 0.0f;
        }
        if (!env->nearfield_obs)
            for (int i = 0; i < 12; i++) env->observations[nf + i] = 0.0f;
    }

#ifdef PL_ADVERSARIAL
    // Adversary-only suffix. The custom trainer gives the lander only [0:18]
    // and the adversary the full vector, so the native lander checkpoint sees
    // the observation ABI on which it was trained.
    float af = env->adv_force_max > PL_EPS ? env->adv_force_max : 1.0f;
    float at = env->adv_torque_max > PL_EPS ? env->adv_torque_max : 1.0f;
    float am = env->adv_misalign_max_deg > PL_EPS ? env->adv_misalign_max_deg : 1.0f;
    float al = env->adv_thrust_loss_max > PL_EPS ? env->adv_thrust_loss_max : 1.0f;
    const int ao = PL_LANDER_OBS_SIZE;
    env->observations[ao + 0] = pl_clip(env->adv_force_world[0] / af, -1.0f, 1.0f);
    env->observations[ao + 1] = pl_clip(env->adv_force_world[1] / af, -1.0f, 1.0f);
    env->observations[ao + 2] = pl_clip(env->adv_force_world[2] / af, -1.0f, 1.0f);
    env->observations[ao + 3] = pl_clip(env->adv_torque_body[0] / at, -1.0f, 1.0f);
    env->observations[ao + 4] = pl_clip(env->adv_torque_body[1] / at, -1.0f, 1.0f);
    env->observations[ao + 5] = pl_clip(env->adv_torque_body[2] / at, -1.0f, 1.0f);
    env->observations[ao + 6] = pl_clip((1.0f - env->adv_thrust_scale) / al, 0.0f, 1.0f);
    env->observations[ao + 7] = pl_clip(env->adv_misalign_pitch_deg / am, -1.0f, 1.0f);
    env->observations[ao + 8] = pl_clip(env->adv_misalign_yaw_deg / am, -1.0f, 1.0f);
    env->observations[ao + 9] = env->r[2] <= env->adv_alt_gate ? 1.0f : 0.0f;
    env->observations[ao + 10] =
        pl_clip((float)env->step / (float)(env->nsteps > 0 ? env->nsteps : 1), 0.0f, 1.0f);
    env->observations[ao + 11] = pl_clip(env->adv_envelope_scale, 0.0f, 1.0f);
    env->observations[ao + 12] = pl_clip(
        env->adv_rcs_countdown * env->dt / fmaxf(env->adv_rcs_dwell_seconds, env->dt), 0.0f, 1.0f);
#if PL_OUTCOME_OBS
    // Last slot; the trainer reads it and zeroes it before any policy sees it.
    env->observations[PL_OBS_SIZE - 1] = env->last_outcome;
#endif
#endif

    // Defense in depth: if any obs is non-finite, replace with 0. This should
    // never happen given the c_step sanitizer, but keeps training safe.
    for (int i = 0; i < PL_OBS_SIZE; i++) {
        if (!isfinite(env->observations[i])) env->observations[i] = 0.0f;
    }
}

// Logging
static void add_log(PlanetaryLanding6DOF* env, int reason) {
    env->log.first_contact_rate += env->contact_recorded ? 1.0f : 0.0f;
    env->log.first_contact_speed += env->contact_speed;
    env->log.first_contact_omega += env->contact_omega;
    env->log.first_contact_xy += env->contact_xy;
    env->log.first_contact_tilt += env->contact_tilt;
    env->log.touchdown_violation_rate += env->touchdown_violation ? 1.0f : 0.0f;
    env->log.off_pad_rate += env->off_pad_termination ? 1.0f : 0.0f;
    env->log.body_crash_rate +=
        (reason == 1 && !env->off_pad_termination && !env->touchdown_violation) ? 1.0f : 0.0f;
    env->log.peak_rcs_outages += (float)env->peak_rcs_outages;
    env->log.score += env->episode_return;
    env->log.episode_length += (float)env->step;
    env->log.fuel_consumption += (env->m0 - env->mass);
    env->log.final_speed += pl_norm3(env->v);
    env->log.final_xy_dist += pl_norm2(env->r[0], env->r[1]);

    // Tilt = angle between body +z (rotated to world) and world +z
    float zb[3] = { 0, 0, 1 };
    float zw[3];
    pl_quat_rotate(env->quat, zb, zw);
    float cos_t = pl_clip(zw[2], -1.0f, 1.0f);
    env->log.final_tilt_deg += acosf(cos_t) * 180.0f / (float)M_PI;
    env->log.final_omega += pl_norm3(env->omega);

    env->log.success_rate += (reason == 0) ? 1.0f : 0.0f;
    env->log.crash_rate   += (reason == 1) ? 1.0f : 0.0f;
    env->log.timeout_rate += (reason == 2) ? 1.0f : 0.0f;
#ifdef PL_ADVERSARIAL
    env->log.hard_spawn_replay_rate +=
        env->episode_hard_spawn_replay ? 1.0f : 0.0f;
#endif
    float d_xy  = pl_norm2(env->r[0], env->r[1]);
    float speed = pl_norm3(env->v);
    env->log.landing_error += d_xy / (env->success_xy_tol + PL_EPS)
                            + speed / (env->success_speed_tol + PL_EPS);
    // Pinpoint precision (m). Only credit the actual landing radius on success;
    // on crash/timeout charge pinpoint_fallback so the metric is well defined
    // even when no episode succeeds yet.
    env->log.pinpoint_m += (reason == 0) ? d_xy : env->pinpoint_fallback;
    // Composite = precision + fuel cost (0.05 m per kg burned).
    // On failure the full pinpoint_fallback applies so failures always cost
    // more than a poor-but-successful landing.
    float fuel_ep = env->m0 - env->mass;   // kg burned this episode
    float prec_ep = (reason == 0) ? d_xy : env->pinpoint_fallback;
    env->log.composite_m += prec_ep + 0.05f * fuel_ep;
    env->log.landing_score += (reason == 0 ? 1.0f - 0.002f * d_xy : 0.0f) - 0.00002f * fuel_ep;
    env->log.n += 1.0f;
}

// Init / Allocate / Free
static void init(PlanetaryLanding6DOF* env) {
    env->step = 0;
    env->episode_return = 0.0f;
#if PL_OUTCOME_OBS
    env->last_outcome = 0.0f;
#endif
    memset(&env->log, 0, sizeof(Log));
#ifdef PL_ADVERSARIAL
    env->hard_spawn_replay_pending = 0;
    env->hard_spawn_replay_count = 0;
    env->hard_spawn_cache_valid = 0;
    env->episode_hard_spawn_replay = 0;
#endif

    // Inertia (uniform solid cube): I = m * l^2 / 6
    float I0 = env->m0 * env->side * env->side / 6.0f;
    env->Ixx = I0;
    env->Iyy = I0;
    env->Izz = I0;

    init_rcs_layout(env);
    init_leg_layout(env);
}

static void c_close(PlanetaryLanding6DOF* env) {
}

// Sample initial attitude: random yaw, random tilt in [0, init_tilt_max_deg].
// This guarantees the lander is never upside-down.
static void sample_initial_attitude(PlanetaryLanding6DOF* env) {
    float yaw = pl_uniform(&env->rng, 0.0f, 2.0f * (float)M_PI);
    float tilt_deg = pl_uniform(&env->rng, 0.0f, env->init_tilt_max_deg);
    float tilt_rad = tilt_deg * (float)M_PI / 180.0f;
    // Tilt axis: pick a random horizontal axis
    float phi = pl_uniform(&env->rng, 0.0f, 2.0f * (float)M_PI);
    float tilt_axis[3] = { cosf(phi), sinf(phi), 0.0f };

    // q = yaw_z * tilt_axis
    float q_yaw[4];
    float yaw_axis[3] = { 0, 0, 1 };
    pl_quat_from_axis_angle(yaw_axis, yaw, q_yaw);
    float q_tilt[4];
    pl_quat_from_axis_angle(tilt_axis, tilt_rad, q_tilt);
    pl_quat_mul(q_yaw, q_tilt, env->quat);
    pl_quat_normalize(env->quat);
}

// Reset
static void c_reset(PlanetaryLanding6DOF* env) {
    env->episode_return = 0.0f;
    env->step = 0;

#ifdef PL_ADVERSARIAL
    // Hard-spawn replay (defender training only): with some probability, retry the
    // start of the last failed episode instead of drawing a new one.
    bool replay_hard_spawn =
        env->hard_spawn_replay_pending &&
        env->hard_spawn_cache_valid &&
        env->hard_spawn_replay_count < env->hard_spawn_replay_max_chain &&
        pl_randf(&env->rng) <
            pl_clip(env->hard_spawn_replay_probability, 0.0f, 1.0f);
    env->hard_spawn_replay_pending = 0;
    env->episode_hard_spawn_replay = replay_hard_spawn ? 1 : 0;
    if (replay_hard_spawn) {
        env->hard_spawn_replay_count++;
        memcpy(env->quat, env->hard_spawn_quat, sizeof(env->quat));
        memcpy(env->omega, env->hard_spawn_omega, sizeof(env->omega));
    } else {
        env->hard_spawn_replay_count = 0;
#endif
        // Attitude (constrained random — never upside-down)
        sample_initial_attitude(env);

        // Angular velocity (small random spin)
        env->omega[0] = pl_uniform(&env->rng, -env->init_omega_max, env->init_omega_max);
        env->omega[1] = pl_uniform(&env->rng, -env->init_omega_max, env->init_omega_max);
        env->omega[2] = pl_uniform(&env->rng, -env->init_omega_max, env->init_omega_max);
#ifdef PL_ADVERSARIAL
    }
#endif

    // Clear thrust visuals
    env->Tnorm_main_last = 0.0f;
    memset(env->rcs_on_last, 0, sizeof(env->rcs_on_last));
    memset(env->foot_contact_last, 0, sizeof(env->foot_contact_last));
    env->settle_counter = 0;

    memset(env->action_prev, 0, sizeof(env->action_prev));
    memset(env->actuator_accel_body_last, 0, sizeof(env->actuator_accel_body_last));
    memset(env->actuator_alpha_body_last, 0, sizeof(env->actuator_alpha_body_last));
    memset(env->measured_accel_world_last, 0, sizeof(env->measured_accel_world_last));
    memset(env->measured_alpha_body_last, 0, sizeof(env->measured_alpha_body_last));
    env->main_thrust_health_last = 1.0f;
    env->rcs_thrust_health_last = 1.0f;
    env->gimbal_pitch_deg = 0.0f;
    env->gimbal_yaw_deg   = 0.0f;

    if (env->client) {
        env->client->trail_len = 0;
        env->client->trail_idx = 0;
    }

#ifdef PL_ADVERSARIAL
    if (replay_hard_spawn) {
        memcpy(env->r, env->hard_spawn_r, sizeof(env->r));
        memcpy(env->v, env->hard_spawn_v, sizeof(env->v));
        env->mass = env->hard_spawn_mass;
    } else
#endif
    {
        // Cone spawn (simple upright-descent mode)
        // Inverted cone above the pad: tip at origin, axis along +z.
        // At altitude z the max XY radius is cone_base_r * (z / cone_max_z).
        // Velocity is directed straight toward the pad with a small
        // fractional transverse jitter; speed is taken from the vref field.

        // 1. Sample altitude uniformly in [cone_min_z, cone_max_z].
        float z = pl_uniform(&env->rng, env->cone_min_z, env->cone_max_z);

        // 2. Max XY radius at this altitude (cone walls are straight).
        float r_max = env->cone_base_r * (z / (env->cone_max_z + PL_EPS));

        // 3. Uniform disk of radius r_max (area-correct sqrt sampling).
        float ang_pos = pl_uniform(&env->rng, 0.0f, 2.0f * (float)M_PI);
        float rho     = r_max * sqrtf(pl_randf(&env->rng));
        env->r[0] = rho * cosf(ang_pos);
        env->r[1] = rho * sinf(ang_pos);
        env->r[2] = z;

        // 4. Velocity speed from vref magnitude at this position.
        float vref_at_r[3];
        compute_vref(env, env->r, vref_at_r);
        float v_mag = pl_norm3(vref_at_r);
        if (v_mag < env->vref_v_min) v_mag = env->vref_v_min;

        // Unit vector pointing from spawn position toward pad (origin).
        float d_pad = pl_norm3(env->r);
        float dir[3];
        if (d_pad > PL_EPS) {
            dir[0] = -env->r[0] / d_pad;
            dir[1] = -env->r[1] / d_pad;
            dir[2] = -env->r[2] / d_pad;
        } else {
            dir[0] = 0.0f; dir[1] = 0.0f; dir[2] = -1.0f;
        }

        // Build an orthonormal pair (perp1, perp2) perpendicular to dir for
        // the transverse jitter.
        float aux[3];
        if (fabsf(dir[0]) < 0.9f) { aux[0] = 1.0f; aux[1] = 0.0f; aux[2] = 0.0f; }
        else                       { aux[0] = 0.0f; aux[1] = 1.0f; aux[2] = 0.0f; }
        float perp1[3], perp2[3];
        pl_cross3(dir, aux, perp1);
        float p1n = pl_norm3(perp1);
        if (p1n > PL_EPS) { perp1[0] /= p1n; perp1[1] /= p1n; perp1[2] /= p1n; }
        pl_cross3(dir, perp1, perp2);

        // Transverse jitter: uniform disk of radius (cone_vel_jitter * v_mag).
        float jitter_r   = env->cone_vel_jitter * v_mag * sqrtf(pl_randf(&env->rng));
        float jitter_ang = pl_uniform(&env->rng, 0.0f, 2.0f * (float)M_PI);
        float jx = jitter_r * cosf(jitter_ang);
        float jy = jitter_r * sinf(jitter_ang);

        env->v[0] = v_mag * dir[0] + jx * perp1[0] + jy * perp2[0];
        env->v[1] = v_mag * dir[1] + jx * perp1[1] + jy * perp2[1];
        env->v[2] = v_mag * dir[2] + jx * perp1[2] + jy * perp2[2];

        // 5. Mass
        env->mass = env->m0 + pl_uniform(&env->rng, -env->init_mass_spread, env->init_mass_spread);

    }

    memcpy(env->r_prev, env->r, sizeof(env->r_prev));

    // Internal actuator-health telemetry is available immediately at reset.
    // This is an onboard diagnostic, unlike external forces/torques, which the
    // lander must infer from the measured-motion residuals after stepping.
    float initial_actuator_health = 1.0f;
    env->main_thrust_health_last = initial_actuator_health;
    env->rcs_thrust_health_last = initial_actuator_health;
    memset(env->adv_rcs_off, 0, sizeof(env->adv_rcs_off));
    env->adv_rcs_countdown = 0;
    env->contact_recorded = env->off_pad_termination = env->peak_rcs_outages = 0;
    env->touchdown_violation = 0;
    env->contact_speed = env->contact_omega = env->contact_xy = env->contact_tilt = 0.0f;
#ifdef PL_ADVERSARIAL
    memset(env->adv_force_world, 0, sizeof(env->adv_force_world));
    memset(env->adv_torque_body, 0, sizeof(env->adv_torque_body));
    env->adv_thrust_scale = 1.0f;
    env->adv_misalign_pitch_deg = 0.0f;
    env->adv_misalign_yaw_deg = 0.0f;
    float envelope_lo = pl_clip(env->adv_envelope_min, 0.0f, 1.0f);
    float envelope_hi = pl_clip(env->adv_envelope_max, envelope_lo, 1.0f);
    if (replay_hard_spawn) {
        env->adv_envelope_scale = env->hard_spawn_envelope_scale;
    } else {
        if (pl_randf(&env->rng) <
                pl_clip(env->adv_nominal_probability, 0.0f, 1.0f)) {
            env->adv_envelope_scale = 0.0f;
        } else {
            int bins = env->adv_envelope_bins > 0 ? env->adv_envelope_bins : 1;
            int bin = env->adv_envelope_bin % bins;
            float width = (envelope_hi - envelope_lo) / (float)bins;
            float bin_lo = envelope_lo + width * (float)bin;
            float bin_hi = bin == bins - 1 ? envelope_hi : bin_lo + width;
            env->adv_envelope_scale = pl_uniform(&env->rng, bin_lo, bin_hi);
        }
        memcpy(env->hard_spawn_r, env->r, sizeof(env->r));
        memcpy(env->hard_spawn_v, env->v, sizeof(env->v));
        memcpy(env->hard_spawn_quat, env->quat, sizeof(env->quat));
        memcpy(env->hard_spawn_omega, env->omega, sizeof(env->omega));
        env->hard_spawn_mass = env->mass;
        env->hard_spawn_envelope_scale = env->adv_envelope_scale;
        env->hard_spawn_cache_valid = 1;
    }
#endif
    compute_observations(env);
}

// 3D Render
static const Color PL_BACKGROUND  = {6, 24, 24, 255};
static const Color PL_GROUND      = {60, 60, 65, 255};
static const Color PL_PAD         = {0, 200, 80, 255};
static const Color PL_PAD_RING    = {0, 255, 100, 255};
static const Color PL_BODY        = {200, 200, 210, 255};
static const Color PL_BODY_DARK   = {120, 120, 130, 255};
static const Color PL_NOZZLE      = {120, 120, 130, 255};
static const Color PL_LEG         = {160, 160, 170, 255};
static const Color PL_LEG_PAD     = {130, 130, 140, 255};  // footpad (resting)
static const Color PL_LEG_CONTACT = {220, 195, 100, 255};  // footpad lit when in contact
static const Color PL_FLAME_CORE  = {255, 200, 60, 255};
static const Color PL_FLAME_OUTER = {255, 80, 20, 180};
static const Color PL_RCS_FLAME   = {120, 200, 255, 220};
static const Color PL_TRAIL       = {100, 180, 255, 100};
static const Color PL_VREF        = {80, 255, 80, 180};
static const Color PL_HUD         = {241, 241, 241, 241};
static const Color PL_CYAN        = {0, 187, 187, 255};

#define PL_PAD_RADIUS     15.0f
#define PL_GROUND_SIZE    8000.0f
#define PL_TRAIL_MAX      2048
#define PL_TRAIL_INTERVAL 2

// Quaternion → raylib Matrix (w,x,y,z)
static inline Matrix pl_quat_to_matrix(const float q[4]) {
    float w = q[0], x = q[1], y = q[2], z = q[3];
    float xx = x*x, yy = y*y, zz = z*z;
    float xy = x*y, xz = x*z, yz = y*z;
    float wx = w*x, wy = w*y, wz = w*z;
    Matrix m = {0};
    m.m0  = 1.0f - 2.0f*(yy + zz);
    m.m1  = 2.0f*(xy + wz);
    m.m2  = 2.0f*(xz - wy);
    m.m4  = 2.0f*(xy - wz);
    m.m5  = 1.0f - 2.0f*(xx + zz);
    m.m6  = 2.0f*(yz + wx);
    m.m8  = 2.0f*(xz + wy);
    m.m9  = 2.0f*(yz - wx);
    m.m10 = 1.0f - 2.0f*(xx + yy);
    m.m15 = 1.0f;
    return m;
}

static void pl_update_camera(Client* c, Vector3 target) {
    float r  = c->cam_distance;
    float az = c->cam_azimuth;
    float el = c->cam_elevation;
    float cx = r * cosf(el) * cosf(az);
    float cy = r * cosf(el) * sinf(az);
    float cz = r * sinf(el);
    if (c->follow_mode) {
        c->camera.target   = target;
        c->camera.position = (Vector3){target.x + cx, target.y + cy, target.z + cz};
    } else {
        c->camera.target   = (Vector3){0, 0, 0};
        c->camera.position = (Vector3){cx, cy, cz};
    }
}

static Client* make_client(PlanetaryLanding6DOF* env) {
    Client* client = (Client*)calloc(1, sizeof(Client));
    SetConfigFlags(FLAG_MSAA_4X_HINT);
    InitWindow(PL_WIDTH, PL_HEIGHT, "Planetary Landing 6DOF");
    SetTargetFPS(0);

    client->cam_distance  = 80.0f;
    client->cam_azimuth   = 0.8f;
    client->cam_elevation = 0.35f;
    client->follow_mode   = true;
    client->camera.up         = (Vector3){0.0f, 0.0f, 1.0f};
    client->camera.fovy       = 45.0f;
    client->camera.projection = CAMERA_PERSPECTIVE;

    rlSetClipPlanes(0.5f, 20000.0f);

    Vector3 tgt = {env->r[0], env->r[1], env->r[2]};
    pl_update_camera(client, tgt);

    client->trail_len = 0;
    client->trail_idx = 0;
    return client;
}

// Draw the cube-shaped lander with corner RCS modules and a bottom-mounted main nozzle.
static void draw_lander(const PlanetaryLanding6DOF* env) {
    Vector3 pos = {env->r[0], env->r[1], env->r[2]};
    Matrix mRot   = pl_quat_to_matrix(env->quat);
    Matrix mTrans = MatrixTranslate(pos.x, pos.y, pos.z);
    Matrix world  = MatrixMultiply(mRot, mTrans);

    float h = 0.5f * env->side;

    // Main cube body
    // Build 8 corners in body frame, transform to world, draw 12 edges + faces
    // We approximate with a transformed cube by placing a cube at origin then rotating.
    rlPushMatrix();
    {
        // raylib's DrawCube draws axis-aligned at a given position. We need orientation.
        // Workaround: push the world transform onto rlgl.
        float mat[16] = {
            world.m0, world.m1, world.m2,  world.m3,
            world.m4, world.m5, world.m6,  world.m7,
            world.m8, world.m9, world.m10, world.m11,
            world.m12,world.m13,world.m14, world.m15
        };
        rlMultMatrixf(mat);
        DrawCube((Vector3){0,0,0}, env->side, env->side, env->side, PL_BODY);
        DrawCubeWires((Vector3){0,0,0}, env->side, env->side, env->side, PL_BODY_DARK);

        // Body axis indicator (small +z arrow)
        DrawLine3D((Vector3){0, 0, h}, (Vector3){0, 0, h + 0.6f}, RED);

        // RCS thruster nozzles at corners (small cylinders)
        for (int i = 0; i < PL_NUM_RCS; i++) {
            Vector3 p = { env->rcs_pos[i][0], env->rcs_pos[i][1], env->rcs_pos[i][2] };
            Vector3 d = { env->rcs_dir[i][0], env->rcs_dir[i][1], env->rcs_dir[i][2] };
            float nlen = 0.25f;
            Vector3 tip = { p.x + d.x*nlen, p.y + d.y*nlen, p.z + d.z*nlen };
            DrawCylinderEx(p, tip, 0.10f, 0.06f, 6, PL_NOZZLE);
            // Active flame
            if (env->rcs_on_last[i]) {
                float flen = 0.7f;
                Vector3 ft = { p.x + d.x*(nlen+flen), p.y + d.y*(nlen+flen),
                               p.z + d.z*(nlen+flen) };
                DrawCylinderEx(tip, ft, 0.10f, 0.0f, 6, PL_RCS_FLAME);
            }
        }

        // Main nozzle below the body (along body -z)
        Vector3 nzTop = { 0, 0, -h };
        Vector3 nzBot = { 0, 0, -h - 1.2f };
        DrawCylinderEx(nzTop, nzBot, 0.7f, 1.0f, 12, PL_NOZZLE);

        // Main flame (along body -z, length scales with thrust)
        if (env->Tnorm_main_last > 100.0f) {
            float thrust_frac = env->Tnorm_main_last / env->t_max;
            float flame_len = 2.0f + 8.0f * thrust_frac;
            float flame_rad = 1.0f * (0.5f + 0.5f * thrust_frac);
            Vector3 ft = { 0, 0, -h - 1.2f - flame_len };
            DrawCylinderEx(nzBot, ft, flame_rad, 0.0f, 8, PL_FLAME_CORE);
            DrawCylinderEx(nzBot, ft, flame_rad * 1.4f, 0.0f, 8, PL_FLAME_OUTER);
        }

        // Apollo LM-style landing legs.
        // Each leg has:
        //   1. Primary strut  (thick): outer-bottom cube corner → footpad.
        //   2. Secondary brace (thin): outer mid-height corner → footpad.
        //   3. Large flat footpad disk (glows when in contact with ground).
        for (int i = 0; i < PL_NUM_LEGS; i++) {
            Vector3 foot = { env->leg_foot[i][0], env->leg_foot[i][1], env->leg_foot[i][2] };
            float sx = (foot.x >= 0.0f) ? 1.0f : -1.0f;
            float sy = (foot.y >= 0.0f) ? 1.0f : -1.0f;

            // 1. Primary strut: outer-bottom body corner → foot
            Vector3 corner_bot = { sx * h, sy * h, -h };
            DrawCylinderEx(corner_bot, foot, 0.20f, 0.18f, 6, PL_LEG);

            // 2. Secondary brace: outer-mid-height body corner → foot
            Vector3 corner_mid = { sx * h, sy * h, h * 0.35f };
            DrawCylinderEx(corner_mid, foot, 0.10f, 0.10f, 6, PL_LEG);

            // 3. Footpad: large octagonal disk; glows when in contact.
            Color pad_col = env->foot_contact_last[i] ? PL_LEG_CONTACT : PL_LEG_PAD;
            Vector3 pad_top = { foot.x, foot.y, foot.z + 0.22f };
            DrawCylinderEx(foot, pad_top, 0.80f, 0.80f, 10, pad_col);
        }
    }
    rlPopMatrix();
}

static void c_render(PlanetaryLanding6DOF* env) {
    if (IsKeyDown(KEY_ESCAPE))
        exit(0);
    if (IsKeyPressed(KEY_TAB))
        ToggleFullscreen();

    if (env->client == NULL)
        env->client = make_client(env);

    Client* c = env->client;
    Vector3 lander_pos = {env->r[0], env->r[1], env->r[2]};

    if (IsKeyPressed(KEY_F)) c->follow_mode = !c->follow_mode;

    Vector2 mouse = GetMousePosition();
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
        c->is_dragging = true;
        c->last_mouse = mouse;
    }
    if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) c->is_dragging = false;
    if (c->is_dragging && IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
        float dx = mouse.x - c->last_mouse.x;
        float dy = mouse.y - c->last_mouse.y;
        c->cam_azimuth   -= dx * 0.005f;
        c->cam_elevation += dy * 0.005f;
        c->cam_elevation  = pl_clip(c->cam_elevation, -1.4f, 1.4f);
        c->last_mouse = mouse;
    }

    float wheel = GetMouseWheelMove();
    if (wheel != 0.0f) {
        c->cam_distance -= wheel * c->cam_distance * 0.1f;
        c->cam_distance  = pl_clip(c->cam_distance, 5.0f, 10000.0f);
    }

    pl_update_camera(c, lander_pos);

    if (env->step % PL_TRAIL_INTERVAL == 0 && env->step > 0) {
        int idx = c->trail_idx % PL_TRAIL_MAX;
        c->trail[idx] = lander_pos;
        c->trail_idx++;
        if (c->trail_len < PL_TRAIL_MAX) c->trail_len++;
    }

    BeginDrawing();
    ClearBackground(PL_BACKGROUND);
    BeginMode3D(c->camera);

    rlPushMatrix();
    rlRotatef(90.0f, 1.0f, 0.0f, 0.0f);
    DrawPlane((Vector3){0, 0, 0}, (Vector2){PL_GROUND_SIZE, PL_GROUND_SIZE}, PL_GROUND);
    rlPopMatrix();

    rlPushMatrix();
    rlTranslatef(0, 0, 0.1f);
    rlRotatef(90.0f, 1.0f, 0.0f, 0.0f);
    DrawGrid(40, 100.0f);
    rlPopMatrix();

    DrawCircle3D((Vector3){0, 0, 0.2f}, PL_PAD_RADIUS, (Vector3){0,0,1}, 0.0f, PL_PAD);
    DrawCircle3D((Vector3){0, 0, 0.2f}, PL_PAD_RADIUS * 0.5f, (Vector3){0,0,1}, 0.0f, PL_PAD_RING);
    DrawCircle3D((Vector3){0, 0, 0.15f}, 100.0f, (Vector3){0,0,1}, 0.0f, (Color){0, 150, 60, 120});
    DrawCircle3D((Vector3){0, 0, 0.15f}, 250.0f, (Vector3){0,0,1}, 0.0f, (Color){0, 120, 50, 80});
    DrawCircle3D((Vector3){0, 0, 0.15f}, 500.0f, (Vector3){0,0,1}, 0.0f, (Color){0, 100, 40, 60});
    DrawLine3D((Vector3){-200, 0, 0.3f}, (Vector3){200, 0, 0.3f}, PL_PAD_RING);
    DrawLine3D((Vector3){0, -200, 0.3f}, (Vector3){0, 200, 0.3f}, PL_PAD_RING);

    float beacon_top = fmaxf(env->r[2] + 500.0f, 2500.0f);
    DrawLine3D((Vector3){0, 0, 0}, (Vector3){0, 0, beacon_top}, (Color){0, 200, 80, 100});
    for (float h = 500.0f; h < beacon_top; h += 500.0f) {
        float arm = 20.0f;
        DrawLine3D((Vector3){-arm, 0, h}, (Vector3){arm, 0, h}, (Color){0, 200, 80, 60});
        DrawLine3D((Vector3){0, -arm, h}, (Vector3){0, arm, h}, (Color){0, 200, 80, 60});
    }

    DrawLine3D(lander_pos, (Vector3){lander_pos.x, lander_pos.y, 0.5f}, (Color){255, 255, 255, 40});

    {
        float vref[3];
        compute_vref(env, env->r, vref);
        float vscale = 2.0f;
        Vector3 vend = {
            lander_pos.x + vref[0] * vscale,
            lander_pos.y + vref[1] * vscale,
            lander_pos.z + vref[2] * vscale
        };
        DrawLine3D(lander_pos, vend, PL_VREF);
    }

    if (c->trail_len > 1) {
        int start = (c->trail_len < PL_TRAIL_MAX) ? 0 : (c->trail_idx % PL_TRAIL_MAX);
        for (int i = 1; i < c->trail_len; i++) {
            int i0 = (start + i - 1) % PL_TRAIL_MAX;
            int i1 = (start + i)     % PL_TRAIL_MAX;
            unsigned char alpha = (unsigned char)(40 + 160 * i / c->trail_len);
            Color tc = {PL_TRAIL.r, PL_TRAIL.g, PL_TRAIL.b, alpha};
            DrawLine3D(c->trail[i0], c->trail[i1], tc);
        }
    }

    draw_lander(env);

    {
        float vscale = 1.5f;
        Vector3 vend = {
            lander_pos.x + env->v[0] * vscale,
            lander_pos.y + env->v[1] * vscale,
            lander_pos.z + env->v[2] * vscale
        };
        DrawLine3D(lander_pos, vend, PL_CYAN);
    }

    EndMode3D();

    // HUD
    float d_xy = pl_norm2(env->r[0], env->r[1]);
    float spd = pl_norm3(env->v);
    int y = 10;
    DrawText(TextFormat("Step: %d / %d", env->step, env->nsteps), 10, y, 18, PL_HUD); y += 22;
    DrawText(TextFormat("Altitude: %.1f m", env->r[2]), 10, y, 18, PL_HUD); y += 22;
    DrawText(TextFormat("Speed: %.1f m/s", spd), 10, y, 18, PL_HUD); y += 22;
    DrawText(TextFormat("Mass: %.0f / %.0f kg", env->mass, env->m0), 10, y, 18, PL_HUD); y += 22;
    DrawText(TextFormat("Fuel used: %.0f kg", env->m0 - env->mass), 10, y, 18, PL_HUD); y += 22;
    DrawText(TextFormat("XY dist: %.1f m", d_xy), 10, y, 18, PL_HUD); y += 22;
    DrawText(TextFormat("Main thrust: %.0f / %.0f N", env->Tnorm_main_last, env->t_max),
             10, y, 18, PL_HUD); y += 22;
    int n_rcs = 0;
    for (int i = 0; i < PL_NUM_RCS; i++) n_rcs += env->rcs_on_last[i];
    DrawText(TextFormat("RCS active: %d / %d", n_rcs, PL_NUM_RCS), 10, y, 18, PL_HUD); y += 22;

    // Tilt
    float zb[3] = { 0, 0, 1 };
    float zw[3];
    pl_quat_rotate(env->quat, zb, zw);
    float tilt_deg = acosf(pl_clip(zw[2], -1.0f, 1.0f)) * 180.0f / (float)M_PI;
    DrawText(TextFormat("Tilt: %.1f deg", tilt_deg), 10, y, 18, PL_HUD); y += 22;
    float w_norm = pl_norm3(env->omega);
    DrawText(TextFormat("|omega|: %.2f rad/s", w_norm), 10, y, 18, PL_HUD); y += 22;
    DrawText(TextFormat("Reward: %.3f", env->episode_return), 10, y, 18, PL_HUD); y += 22;

    int boty = PL_HEIGHT - 70;
    DrawText("Mouse: orbit | Scroll: zoom | F: follow | Tab: fullscreen | Esc: quit",
             10, boty, 14, (Color){150,150,150,200});

    // Landing criteria
    int bx = PL_WIDTH - 220, by = 10;
    DrawText("Landing criteria:", bx, by, 16, PL_HUD); by += 22;
    Color ok = {0, 200, 80, 255};
    Color bad = {200, 60, 60, 255};
    DrawText(TextFormat("XY < %.0f m: %.1f", env->success_xy_tol, d_xy), bx, by, 14,
             d_xy <= env->success_xy_tol ? ok : bad); by += 18;
    DrawText(TextFormat("Z  < %.0f m: %.1f", env->success_z_tol, fabsf(env->r[2])), bx, by, 14,
             fabsf(env->r[2]) <= env->success_z_tol ? ok : bad); by += 18;
    DrawText(TextFormat("Spd < %.0f: %.1f", env->success_speed_tol, spd), bx, by, 14,
             spd <= env->success_speed_tol ? ok : bad);

    DrawFPS(PL_WIDTH - 90, PL_HEIGHT - 30);
    EndDrawing();

    double frame_time = GetFrameTime();
    double wait = (double)env->dt - frame_time;
    if (wait > 0.0) WaitTime(wait);
}

// Step
static void c_step(PlanetaryLanding6DOF* env) {
#if PL_OUTCOME_OBS
    env->last_outcome = 0.0f;
#endif
    // 1. Read and clamp actions
    float action[PL_NUM_ATNS];
    for (int i = 0; i < PL_NUM_ATNS; i++) {
        action[i] = env->actions[i];
        if (!isfinite(action[i])) action[i] = 0.0f;
        action[i] = pl_clip(action[i], -1.0f, 1.0f);
    }

#ifdef PL_ADVERSARIAL
    // Actions [19:28] are the heterogeneous adversary:
    // world force xyz, body torque xyz, thrust loss, pitch/yaw misalignment.
    // Vector commands are norm-limited, then filtered to make the disturbance
    // persistent and physically controllable rather than timestep noise.
    float force_target[3] = {action[19], action[20], action[21]};
    float force_norm = pl_norm3(force_target);
    if (force_norm > 1.0f) {
        force_target[0] /= force_norm;
        force_target[1] /= force_norm;
        force_target[2] /= force_norm;
    }
    float torque_target[3] = {action[22], action[23], action[24]};
    float torque_norm = pl_norm3(torque_target);
    if (torque_norm > 1.0f) {
        torque_target[0] /= torque_norm;
        torque_target[1] /= torque_norm;
        torque_target[2] /= torque_norm;
    }
    float fs = pl_clip(env->adv_force_smooth, 0.0f, 0.9999f);
    float ts = pl_clip(env->adv_torque_smooth, 0.0f, 0.9999f);
    for (int i = 0; i < 3; i++) {
        env->adv_force_world[i] = fs * env->adv_force_world[i]
            + (1.0f - fs) * force_target[i] * env->adv_force_max * env->adv_envelope_scale;
        env->adv_torque_body[i] = ts * env->adv_torque_body[i]
            + (1.0f - ts) * torque_target[i] * env->adv_torque_max * env->adv_envelope_scale;
    }

    // Zero means nominal thrust. Positive action requests bounded degradation;
    // negative action cannot improve the engine or create an accidental offset.
    float thrust_loss_limit = env->adv_thrust_loss_max * env->adv_envelope_scale;
    float thrust_target = 1.0f - fmaxf(0.0f, action[25]) * thrust_loss_limit;
    float es = pl_clip(env->adv_thrust_smooth, 0.0f, 0.9999f);
    env->adv_thrust_scale = es * env->adv_thrust_scale + (1.0f - es) * thrust_target;
    env->adv_thrust_scale = pl_clip(env->adv_thrust_scale,
        1.0f - thrust_loss_limit, 1.0f);

    float misalign_step = env->adv_misalign_rate_deg_s * env->dt;
    float misalign_limit = env->adv_misalign_max_deg * env->adv_envelope_scale;
    float pitch_target = action[26] * misalign_limit;
    float yaw_target = action[27] * misalign_limit;
    env->adv_misalign_pitch_deg += pl_clip(
        pitch_target - env->adv_misalign_pitch_deg, -misalign_step, misalign_step);
    env->adv_misalign_yaw_deg += pl_clip(
        yaw_target - env->adv_misalign_yaw_deg, -misalign_step, misalign_step);

    // Rank positive outage requests, subject to a hard severity cardinality
    // limit. A mask is held for a full dwell period; no rapid valve flicker.
    if (env->adv_rcs_countdown <= 0) {
        int cap = 0;
        if (env->r[2] <= env->adv_alt_gate && env->adv_envelope_scale > 0.0f)
            for (int b = 0; b < 4; b++)
                if (env->adv_envelope_scale >= env->adv_rcs_thresholds[b])
                    cap = env->adv_rcs_caps[b];
        // Latched mode: a failed unit stays failed for the rest of the episode
        // (stuck-closed valve); new requests can only add outages up to the cap.
        unsigned int off_mask = 0;
        int n_off = 0;
        if (env->adv_rcs_latch) {
            for (int i = 0; i < PL_NUM_RCS; i++)
                if (env->adv_rcs_off[i]) { off_mask |= 1u << i; n_off++; }
        } else {
            memset(env->adv_rcs_off, 0, sizeof(env->adv_rcs_off));
        }
        // Requests above 0.5, strongest first (stable: ties keep unit order).
        int order[PL_NUM_RCS];
        int n_req = 0;
        for (int i = 0; i < PL_NUM_RCS; i++) {
            if (env->adv_rcs_off[i] || action[28 + i] <= 0.5f) continue;
            int j = n_req++;
            while (j > 0 && action[28 + order[j - 1]] < action[28 + i]) {
                order[j] = order[j - 1];
                j--;
            }
            order[j] = i;
        }
        float authority_floor =
            env->adv_rcs_authority_margin * env->adv_torque_max * env->adv_envelope_scale;
        for (int k = n_off; k < cap && k < PL_NUM_RCS; k++) {
            int best = -1;
            for (int r = 0; r < n_req && best < 0; r++) {
                int i = order[r];
                if (env->adv_rcs_off[i]) continue;
                // Skip units whose loss would leave a torque direction with
                // fewer than the minimum working units (keeps the task doable).
                int feasible = 1;
                for (int g = 0; g < 6 && env->adv_rcs_min_alive_per_axis > 0; g++) {
                    unsigned int group = env->rcs_torque_groups[g];
                    if ((group >> i) & 1u
                        && __builtin_popcount(group & ~(off_mask | (1u << i)))
                           < env->adv_rcs_min_alive_per_axis)
                        feasible = 0;
                }
                // ... and units whose loss would leave less torque about the
                // weakest direction than the margin over the adversary's own.
                if (feasible && env->adv_rcs_authority_margin > 0.0f
                    && pl_rcs_authority(env, off_mask | (1u << i)) < authority_floor)
                    feasible = 0;
                if (feasible) best = i;
            }
            if (best < 0) break;
            env->adv_rcs_off[best] = 1;
            off_mask |= 1u << best;
        }
        env->adv_rcs_countdown = (int)ceilf(env->adv_rcs_dwell_seconds / env->dt);
    }
    env->adv_rcs_countdown--;
    int n_outages = 0;
    for (int i = 0; i < PL_NUM_RCS; i++) n_outages += env->adv_rcs_off[i];
    if (n_outages > env->peak_rcs_outages) env->peak_rcs_outages = n_outages;

    // Capture the real lander action delta before updating action_prev. The
    // original single-policy build intentionally retains its old reward path.
    float lander_ctrl_s2 = 0.0f;
    for (int i = 0; i < PL_LANDER_NUM_ATNS; i++) {
        float d = action[i] - env->action_prev[i];
        lander_ctrl_s2 += d * d;
    }
#else
    // Nominal build: the same control-change penalty as the adversarial build,
    // taken against the previous action before it is overwritten (after the
    // update it would always be zero).
    float lander_ctrl_s2 = 0.0f;
    for (int i = 0; i < PL_LANDER_NUM_ATNS; i++) {
        float d = action[i] - env->action_prev[i];
        lander_ctrl_s2 += d * d;
    }
#endif

    // 1b. Update gimbal angles (rate-limited, clamped to ±max).
    // action[17] = gimbal pitch rate command [-1,1]
    // action[18] = gimbal yaw   rate command [-1,1]
    {
        float dg = env->gimbal_rate_deg_s * env->dt;
        env->gimbal_pitch_deg = pl_clip(
            env->gimbal_pitch_deg + action[17] * dg,
            -env->gimbal_angle_max_deg, env->gimbal_angle_max_deg);
        env->gimbal_yaw_deg = pl_clip(
            env->gimbal_yaw_deg + action[18] * dg,
            -env->gimbal_angle_max_deg, env->gimbal_angle_max_deg);
    }

    float v_before[3] = {env->v[0], env->v[1], env->v[2]};
    float omega_before[3] = {env->omega[0], env->omega[1], env->omega[2]};

    // 2. Decode action -> body force, torque, mass flow
    float F_main_b[3], F_rcs_b[3], tau_b[3];
    float main_mag, mass_flow;
    int rcs_on[PL_NUM_RCS];
    decode_action(env, action, F_main_b, &main_mag, F_rcs_b, tau_b, &mass_flow, rcs_on);

    float actuator_health = 1.0f;

#ifdef PL_ADVERSARIAL
    if (env->r[2] <= env->adv_alt_gate) {
        float scale = env->adv_thrust_scale;
        actuator_health *= scale;
        F_main_b[0] *= scale; F_main_b[1] *= scale; F_main_b[2] *= scale;
        main_mag    *= scale;

        // Sequential body-X then body-Y rotations. Propellant flow is not
        // reduced: actuator effectiveness loss still burns the commanded fuel.
        float pitch = env->adv_misalign_pitch_deg * (float)M_PI / 180.0f;
        float yaw = env->adv_misalign_yaw_deg * (float)M_PI / 180.0f;
        float cp = cosf(pitch), sp = sinf(pitch);
        float cy = cosf(yaw), sy = sinf(yaw);
        float x1 = F_main_b[0];
        float y1 = cp * F_main_b[1] - sp * F_main_b[2];
        float z1 = sp * F_main_b[1] + cp * F_main_b[2];
        F_main_b[0] = cy * x1 + sy * z1;
        F_main_b[1] = y1;
        F_main_b[2] = -sy * x1 + cy * z1;

    }
#endif

    // Store the delivered actuator contribution before external adversarial
    // torque is applied. This is legitimate actuator feedback for the lander.
    float safe_mass = fmaxf(env->mass, 1.0f);
    for (int i = 0; i < 3; i++) {
        env->actuator_accel_body_last[i] = (F_main_b[i] + F_rcs_b[i]) / safe_mass;
    }
    env->actuator_alpha_body_last[0] = tau_b[0] / fmaxf(env->Ixx, 1.0f);
    env->actuator_alpha_body_last[1] = tau_b[1] / fmaxf(env->Iyy, 1.0f);
    env->actuator_alpha_body_last[2] = tau_b[2] / fmaxf(env->Izz, 1.0f);
    env->main_thrust_health_last = actuator_health;
    env->rcs_thrust_health_last = actuator_health;
    env->rcs_thrust_health_last = 1.0f;
    for (int i = 0; i < PL_NUM_RCS; i++)
        env->rcs_thrust_health_last -= (float)env->adv_rcs_off[i] / PL_NUM_RCS;

#ifdef PL_ADVERSARIAL
    if (env->r[2] <= env->adv_alt_gate) {
        tau_b[0] += env->adv_torque_body[0];
        tau_b[1] += env->adv_torque_body[1];
        tau_b[2] += env->adv_torque_body[2];
    }
#endif

    // 5. External perturbation accel
    float a_pert[3] = {0,0,0};   // external acceleration (adversary force / mass)
#ifdef PL_ADVERSARIAL
    if (env->r[2] <= env->adv_alt_gate) {
        a_pert[0] += env->adv_force_world[0] / env->mass;
        a_pert[1] += env->adv_force_world[1] / env->mass;
        a_pert[2] += env->adv_force_world[2] / env->mass;
    }
#endif

    // 5b. Store for rendering: rotate forces to world frame
    env->Tnorm_main_last = main_mag;
    memcpy(env->rcs_on_last, rcs_on, sizeof(rcs_on));

    // 5c. Save lander action prefix
    memcpy(env->action_prev, action, PL_LANDER_NUM_ATNS * sizeof(float));

    // 6. Save previous position
    memcpy(env->r_prev, env->r, sizeof(env->r_prev));

    // 7. Integrate (RK4) — 14-state
    float X[14] = {
        env->r[0], env->r[1], env->r[2],
        env->v[0], env->v[1], env->v[2],
        env->quat[0], env->quat[1], env->quat[2], env->quat[3],
        env->omega[0], env->omega[1], env->omega[2],
        env->mass
    };
    rk4_step_6dof(X, F_main_b, F_rcs_b, tau_b, mass_flow, a_pert,
                  env->dt, env->g_moon, env->Ixx, env->Iyy, env->Izz, env);

    // 8. Update state
    env->r[0] = X[0]; env->r[1] = X[1]; env->r[2] = X[2];
    env->v[0] = X[3]; env->v[1] = X[4]; env->v[2] = X[5];
    env->quat[0] = X[6]; env->quat[1] = X[7]; env->quat[2] = X[8]; env->quat[3] = X[9];
    env->omega[0] = X[10]; env->omega[1] = X[11]; env->omega[2] = X[12];
    env->mass = X[13];
    env->step++;
    for (int i = 0; i < 3; i++) {
        env->measured_accel_world_last[i] = (env->v[i] - v_before[i]) / (env->dt + PL_EPS);
        env->measured_alpha_body_last[i] = (env->omega[i] - omega_before[i]) / (env->dt + PL_EPS);
    }

    // 8b. Sanitize: catch non-finite or absurd state caused by integrator
    // blow-ups. If anything looks broken, terminate the episode as a crash
    // with zero reward and a clean (zero) log entry — better than poisoning
    // training with NaNs / 1e15 values.
    bool state_broken = false;
    for (int i = 0; i < 3; i++) {
        if (!isfinite(env->r[i])) state_broken = true;
        if (!isfinite(env->v[i])) state_broken = true;
        if (!isfinite(env->omega[i])) state_broken = true;
    }
    for (int i = 0; i < 4; i++) {
        if (!isfinite(env->quat[i])) state_broken = true;
    }
    if (!isfinite(env->mass)) state_broken = true;
    // Physical sanity bounds (very generous — the lander should never reach
    // these in any valid trajectory).
    const float PL_R_MAX     = 50000.0f;   // 50 km
    const float PL_V_MAX     = 1000.0f;    // 1 km/s
    const float PL_OMEGA_MAX = 50.0f;      // rad/s
    if (fabsf(env->r[0]) > PL_R_MAX || fabsf(env->r[1]) > PL_R_MAX ||
        fabsf(env->r[2]) > PL_R_MAX) state_broken = true;
    if (pl_norm3(env->v) > PL_V_MAX) state_broken = true;
    if (pl_norm3(env->omega) > PL_OMEGA_MAX) state_broken = true;

    if (state_broken) {
        // Reset state to safe values so the rest of c_step (logging, obs)
        // can't propagate garbage.
        env->r[0] = env->r[1] = 0.0f; env->r[2] = 0.0f;
        env->v[0] = env->v[1] = env->v[2] = 0.0f;
        env->quat[0] = 1.0f; env->quat[1] = env->quat[2] = env->quat[3] = 0.0f;
        env->omega[0] = env->omega[1] = env->omega[2] = 0.0f;
        env->mass = env->m0;
        env->rewards[0] = 0.0f;
        env->terminals[0] = 1.0f;
        // Log as a crash but with zeroed metrics (don't pollute averages).
        env->log.episode_length += (float)env->step;
        env->log.crash_rate += 1.0f;
        env->log.n += 1.0f;
#ifdef PL_ADVERSARIAL
        env->hard_spawn_replay_pending = 0;
#endif
        c_reset(env);
#if PL_OUTCOME_OBS
        env->last_outcome = -1.0f;
#endif
        compute_observations(env);
        return;
    }

    // Tilt (deg) of body +z from world +z
    float zb[3] = {0,0,1};
    float zw_axis[3];
    pl_quat_rotate(env->quat, zb, zw_axis);
    float tilt_deg = acosf(pl_clip(zw_axis[2], -1.0f, 1.0f)) * 180.0f / (float)M_PI;

    // 10. Step reward (same formulation as 3DOF: vref-progress dense reward)
    float reward = 0.0f;
    {
        float vref_prev[3], vref_curr[3];
        compute_vref(env, env->r_prev, vref_prev);
        compute_vref(env, env->r, vref_curr);

        float vref_prev_norm = pl_norm3(vref_prev);
        float vref_dir[3];
        if (vref_prev_norm < PL_EPS) {
            vref_dir[0] = 0.0f; vref_dir[1] = 0.0f; vref_dir[2] = -1.0f;
        } else {
            vref_dir[0] = vref_prev[0] / vref_prev_norm;
            vref_dir[1] = vref_prev[1] / vref_prev_norm;
            vref_dir[2] = vref_prev[2] / vref_prev_norm;
        }
        float disp[3] = { env->r[0] - env->r_prev[0],
                          env->r[1] - env->r_prev[1],
                          env->r[2] - env->r_prev[2] };
        float progress = pl_dot3(disp, vref_dir);

        float v_targ = pl_norm3(vref_curr);
        float v_floor = 1.0f;
        float p_opt = fmaxf(v_targ, v_floor) * env->dt;

        float excess = fmaxf(0.0f, progress - p_opt);
        float r_raw = progress - 2.0f * excess;

        // Fuel penalty: total normalized propellant burn rate this step.
        // mass_flow * dt is mass burned this step; normalize by max possible.
        float max_mass_flow = (env->t_max + (float)PL_NUM_RCS * env->rcs_thrust)
                              / (env->isp * env->g0 + PL_EPS);
        float fuel_penalty = env->reward_fuel_w * (mass_flow / (max_mass_flow + PL_EPS));

        // Control smoothness: L2 of action delta, normalized to [0,1].
        // Max delta per component is 2; total components = PL_NUM_ATNS.
        float ctrl_penalty = 0.0f;
        if (env->reward_ctrl_w > PL_EPS) {
            float s2 = 0.0f;
            s2 = lander_ctrl_s2;
            float delta_norm = sqrtf(s2);
            float max_norm = 2.0f * sqrtf((float)PL_LANDER_NUM_ATNS);
            ctrl_penalty = env->reward_ctrl_w * (delta_norm / max_norm);
        }

        // Steady flight: body rate and tilt, normalized by the settle tolerances.
        float att_penalty = 0.0f;
        if (env->reward_att_w > PL_EPS) {
            float wr = pl_norm3(env->omega) / (env->settle_omega_tol + PL_EPS);
            float tr = tilt_deg / (env->settle_tilt_max_deg + PL_EPS);
            att_penalty = env->reward_att_w * (wr * wr + tr * tr);
        }

        reward = r_raw / (p_opt + PL_EPS) - fuel_penalty - ctrl_penalty - att_penalty;
        reward = pl_clip(reward, -5.0f, 2.0f);
        reward *= env->reward_scale;
    }

    // 11. Terminal conditions — true rigid-body contact dynamics.
    //
    //   * The feet exert spring/damper/friction contact forces every step
    //     (computed inside ode_rhs_6dof). Bouncing, sliding and tipping over
    //     are emergent.
    //   * Crash: any of the 8 cube body corners passes through the ground
    //     plane (the actual rigid body slammed the ground).
    //   * Success: the lander has come to rest on its legs near the pad —
    //     ≥ settle_min_feet feet in contact, low |v|, low |ω|, small tilt,
    //     within success_xy_tol of pad — held for settle_steps consecutive
    //     steps.
    //   * Timeout: as before.
    bool terminated = false;
    bool truncated  = false;
    int  reason     = -1;

    // Update foot-contact state for rendering / settled check.
    int n_contacts = 0;
    {
        float dummyF[3], dummyT[3];
        // Reuse contact computation just to read which feet are touching.
        float Xnow[14] = {
            env->r[0], env->r[1], env->r[2],
            env->v[0], env->v[1], env->v[2],
            env->quat[0], env->quat[1], env->quat[2], env->quat[3],
            env->omega[0], env->omega[1], env->omega[2], env->mass
        };
        compute_contact_forces(Xnow, env, dummyF, dummyT, &n_contacts,
                               env->foot_contact_last);
    }

    float zmin_corner = lowest_body_corner_z(env);
    float d_xy        = pl_norm2(env->r[0], env->r[1]);
    float speed       = pl_norm3(env->v);
    float wnorm       = pl_norm3(env->omega);
    // First detected contact at integration-step resolution; not a continuous
    // impact solver. Values are zero for episodes with no detected contact.
    if (!env->contact_recorded && (n_contacts > 0 || zmin_corner < 0.0f)) {
        env->contact_recorded = 1;
        env->contact_speed = speed;
        env->contact_omega = wnorm;
        env->contact_xy = d_xy;
        env->contact_tilt = tilt_deg;
        env->touchdown_violation =
            (env->touchdown_speed_max > PL_EPS && speed > env->touchdown_speed_max) ||
            (env->touchdown_omega_max > PL_EPS && wnorm > env->touchdown_omega_max) ||
            (env->touchdown_tilt_max_deg > PL_EPS && tilt_deg > env->touchdown_tilt_max_deg);
    }
    bool touchdown_failed = env->touchdown_violation != 0;

    // Settled check (single step). Counter must reach settle_steps.
    // NOTE: d_xy is intentionally NOT checked here — the lander can come to
    // rest anywhere. Success vs. off-pad termination is resolved in the reward
    // block below using success_xy_tol.
    bool single_step_settled =
        (n_contacts >= env->settle_min_feet) &&
        (speed   <= env->settle_speed_tol) &&
        (wnorm   <= env->settle_omega_tol) &&
        (tilt_deg <= env->settle_tilt_max_deg);
    if (single_step_settled) env->settle_counter++;
    else env->settle_counter = 0;

    if (zmin_corner < 0.0f) {
        // Body of the cube hit the ground → crash, regardless of feet.
        terminated = true;
        reason = 1;
        reward -= env->crash_cost;
    } else if (touchdown_failed) {
        // The first contact exceeded a touchdown limit (hard, tilted or rotating
        // touchdown). It ends the episode as a failure, like a crash.
        terminated = true;
        reason = 1;
        reward -= env->crash_cost;
    } else if (env->settle_counter >= env->settle_steps) {
        // Lander has come to rest on its feet. Success only if on the pad.
        terminated = true;
        bool on_pad = (d_xy <= env->success_xy_tol);
        reason = on_pad ? 0 : 1;   // reason 1 = crash/off-pad, same log bucket
        env->off_pad_termination = !on_pad;
        if (on_pad) {
            // Shaped success bonus (same as 3DOF).
            float v_min_bonus = 1.0f;
            float v_excellent = 2.0f;
            float v_max_bonus = 7.0f;
            float min_factor  = 0.1f;
            float speed_clamped = pl_clip(speed, v_min_bonus, v_max_bonus);
            float factor;
            if (speed_clamped <= v_excellent) {
                float t_val = (speed_clamped - v_min_bonus) / (v_excellent - v_min_bonus + PL_EPS);
                factor = 1.0f - 0.15f * t_val * t_val;
            } else {
                float t_val = (speed_clamped - v_excellent) / (v_max_bonus - v_excellent + PL_EPS);
                factor = 0.85f - (0.85f - min_factor) * t_val * t_val * t_val;
            }
            reward += env->success_bonus * factor;
            // Quadratic precision bonus: 1 at the bullseye, 0 at xy_tol.
            // Drives pinpoint behaviour after the agent can already land.
            if (env->precision_bonus > PL_EPS) {
                float f = 1.0f - pl_clip(d_xy / (env->success_xy_tol + PL_EPS), 0.0f, 1.0f);
                reward += env->precision_bonus * f * f;
            }
        } else {
            // Settled but off-pad: small negative reward proportional to miss distance.
            float miss_penalty =
                env->crash_cost * pl_clip(d_xy / (env->success_xy_tol + PL_EPS), 0.0f, 1.0f);
            reward -= miss_penalty;
        }
    } else if (env->step >= env->nsteps) {
        truncated = true;
        reason = 2;
    }

    bool done = terminated || truncated;
    env->rewards[0] = reward;
    env->episode_return += reward;
#ifdef PL_ADVERSARIAL
    // The heterogeneous trainer must reset both recurrent states when the C
    // environment auto-resets, including time-limit truncations.
    env->terminals[0] = done ? 1.0f : 0.0f;
#else
    env->terminals[0] = terminated ? 1.0f : 0.0f;
#endif

    if (done) {
        add_log(env, reason);
#ifdef PL_ADVERSARIAL
        env->hard_spawn_replay_pending = reason != 0 ? 1 : 0;
#endif
        c_reset(env);
#if PL_OUTCOME_OBS
        env->last_outcome = reason == 0 ? 1.0f : -1.0f;
#endif
    }

    compute_observations(env);
}
