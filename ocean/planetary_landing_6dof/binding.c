#include "planetary_landing_6dof.h"
#include <stdint.h>

#ifndef OBS_SIZE
#define OBS_SIZE PL_OBS_SIZE
#endif
#ifndef NUM_ATNS
#define NUM_ATNS PL_NUM_ATNS
#endif
// 19 continuous heads: 1 main throttle + 16 RCS + 2 gimbal (pitch/yaw rate)
#ifndef ACT_SIZES
#define ACT_SIZES {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
#endif
#ifndef OBS_TENSOR_T
#define OBS_TENSOR_T FloatTensor
#endif

#define Env PlanetaryLanding6DOF
#include "vecenv.h"

void my_init(Env* env, Dict* kwargs) {
    env->num_agents = 1;

    // Physics
    env->dt       = dict_get(kwargs, "dt")->value;
    env->nearfield_obs = (int)dict_get(kwargs, "nearfield_obs")->value;
    env->nsteps   = (int)dict_get(kwargs, "nsteps")->value;
    env->g_moon   = dict_get(kwargs, "g_moon")->value;
    env->g0       = dict_get(kwargs, "g0")->value;
    env->m0       = dict_get(kwargs, "m0")->value;
    env->isp      = dict_get(kwargs, "isp")->value;
    env->t_max    = dict_get(kwargs, "t_max")->value;
    env->side       = dict_get(kwargs, "side")->value;
    env->rcs_thrust = dict_get(kwargs, "rcs_thrust")->value;
    env->leg_length = dict_get(kwargs, "leg_length")->value;
    env->leg_spread = dict_get(kwargs, "leg_spread")->value;

    // Contact model
    env->contact_k         = dict_get(kwargs, "contact_k")->value;
    env->contact_c         = dict_get(kwargs, "contact_c")->value;
    env->contact_mu        = dict_get(kwargs, "contact_mu")->value;
    env->contact_vt_smooth = dict_get(kwargs, "contact_vt_smooth")->value;

    // Settled-landing thresholds
    env->settle_speed_tol    = dict_get(kwargs, "settle_speed_tol")->value;
    env->settle_omega_tol    = dict_get(kwargs, "settle_omega_tol")->value;
    env->settle_tilt_max_deg = dict_get(kwargs, "settle_tilt_max_deg")->value;
    env->settle_min_feet     = (int)dict_get(kwargs, "settle_min_feet")->value;
    env->settle_steps        = (int)dict_get(kwargs, "settle_steps")->value;

    // Reference velocity field
    env->vref_v_min   = dict_get(kwargs, "vref_v_min")->value;
    env->vref_v_max   = dict_get(kwargs, "vref_v_max")->value;
    env->vref_d0      = dict_get(kwargs, "vref_d0")->value;
    env->vref_h_gate  = dict_get(kwargs, "vref_h_gate")->value;
    env->vref_r_switch = dict_get(kwargs, "vref_r_switch")->value;
    env->vref_r0_xy   = dict_get(kwargs, "vref_r0_xy")->value;

    // Observation normalization
    env->obs_pos_scale   = dict_get(kwargs, "obs_pos_scale")->value;
    env->obs_vel_scale   = dict_get(kwargs, "obs_vel_scale")->value;
    env->obs_omega_scale = dict_get(kwargs, "obs_omega_scale")->value;

    // Success criteria
    env->success_xy_tol    = dict_get(kwargs, "success_xy_tol")->value;
    env->success_z_tol     = dict_get(kwargs, "success_z_tol")->value;
    env->success_speed_tol = dict_get(kwargs, "success_speed_tol")->value;

    // Reward
    env->reward_fuel_w  = dict_get(kwargs, "reward_fuel_w")->value;
    env->reward_ctrl_w  = dict_get(kwargs, "reward_ctrl_w")->value;
    env->reward_scale   = dict_get(kwargs, "reward_scale")->value;
    env->success_bonus    = dict_get(kwargs, "success_bonus")->value;
    env->precision_bonus  = dict_get(kwargs, "precision_bonus")->value;
    env->pinpoint_fallback = dict_get(kwargs, "pinpoint_fallback")->value;
    env->crash_cost       = dict_get(kwargs, "crash_cost")->value;
    // Optional keys: a config without them turns steady flight and the touchdown limits off.
    DictItem* opt;
    opt = dict_get_unsafe(kwargs, "reward_att_w");
    env->reward_att_w = opt ? opt->value : 0.0f;
    opt = dict_get_unsafe(kwargs, "touchdown_speed_max");
    env->touchdown_speed_max = opt ? opt->value : 0.0f;
    opt = dict_get_unsafe(kwargs, "touchdown_omega_max");
    env->touchdown_omega_max = opt ? opt->value : 0.0f;
    opt = dict_get_unsafe(kwargs, "touchdown_tilt_max_deg");
    env->touchdown_tilt_max_deg = opt ? opt->value : 0.0f;

    // Initial conditions
    env->init_mass_spread = dict_get(kwargs, "init_mass_spread")->value;
    env->init_tilt_max_deg = dict_get(kwargs, "init_tilt_max_deg")->value;
    env->init_omega_max    = dict_get(kwargs, "init_omega_max")->value;

    // Spawn cone
    env->cone_min_z      = dict_get(kwargs, "cone_min_z")->value;
    env->cone_max_z      = dict_get(kwargs, "cone_max_z")->value;
    env->cone_base_r     = dict_get(kwargs, "cone_base_r")->value;
    env->cone_vel_jitter = dict_get(kwargs, "cone_vel_jitter")->value;

    // Gimbal (Apollo LM main engine: ±6° max, 0.2°/s rate)
    env->gimbal_angle_max_deg = dict_get(kwargs, "gimbal_angle_max_deg")->value;
    env->gimbal_rate_deg_s    = dict_get(kwargs, "gimbal_rate_deg_s")->value;

#ifdef PL_ADVERSARIAL
    env->adv_force_max            = dict_get(kwargs, "adv_force_max")->value;
    env->adv_rcs_thresholds[0] = dict_get(kwargs, "adv_rcs_threshold_0")->value;
    env->adv_rcs_thresholds[1] = dict_get(kwargs, "adv_rcs_threshold_1")->value;
    env->adv_rcs_thresholds[2] = dict_get(kwargs, "adv_rcs_threshold_2")->value;
    env->adv_rcs_thresholds[3] = dict_get(kwargs, "adv_rcs_threshold_3")->value;
    env->adv_rcs_caps[0] = (int)dict_get(kwargs, "adv_rcs_cap_0")->value;
    env->adv_rcs_caps[1] = (int)dict_get(kwargs, "adv_rcs_cap_1")->value;
    env->adv_rcs_caps[2] = (int)dict_get(kwargs, "adv_rcs_cap_2")->value;
    env->adv_rcs_caps[3] = (int)dict_get(kwargs, "adv_rcs_cap_3")->value;
    env->adv_rcs_dwell_seconds = dict_get(kwargs, "adv_rcs_dwell_seconds")->value;
    // Optional (older configs omit it): 0 keeps the historical unlimited selection.
    DictItem* min_alive = dict_get_unsafe(kwargs, "adv_rcs_min_alive_per_axis");
    env->adv_rcs_min_alive_per_axis = min_alive != NULL ? (int)min_alive->value : 0;
    DictItem* authority = dict_get_unsafe(kwargs, "adv_rcs_authority_margin");
    env->adv_rcs_authority_margin = authority != NULL ? authority->value : 0.0f;
    DictItem* latch = dict_get_unsafe(kwargs, "adv_rcs_latch");
    env->adv_rcs_latch = latch != NULL ? (int)latch->value : 0;
    env->adv_torque_max           = dict_get(kwargs, "adv_torque_max")->value;
    env->adv_force_smooth         = dict_get(kwargs, "adv_force_smooth")->value;
    env->adv_torque_smooth        = dict_get(kwargs, "adv_torque_smooth")->value;
    env->adv_thrust_loss_max      = dict_get(kwargs, "adv_thrust_loss_max")->value;
    env->adv_thrust_smooth        = dict_get(kwargs, "adv_thrust_smooth")->value;
    env->adv_misalign_max_deg     = dict_get(kwargs, "adv_misalign_max_deg")->value;
    env->adv_misalign_rate_deg_s  = dict_get(kwargs, "adv_misalign_rate_deg_s")->value;
    env->adv_alt_gate             = dict_get(kwargs, "adv_alt_gate")->value;
    env->adv_envelope_min         = dict_get(kwargs, "adv_envelope_min")->value;
    env->adv_envelope_max         = dict_get(kwargs, "adv_envelope_max")->value;
    env->adv_nominal_probability  = dict_get(kwargs, "adv_nominal_probability")->value;
    env->hard_spawn_replay_probability =
        dict_get(kwargs, "hard_spawn_replay_probability")->value;
    env->hard_spawn_replay_max_chain =
        (int)dict_get(kwargs, "hard_spawn_replay_max_chain")->value;
    if (env->hard_spawn_replay_max_chain < 0)
        env->hard_spawn_replay_max_chain = 0;
    env->adv_envelope_bins        = (int)dict_get(kwargs, "adv_envelope_bins")->value;
    if (env->adv_envelope_bins < 1) env->adv_envelope_bins = 1;
    // vecenv seeds each one-agent environment with its stable lane index before
    // my_init. Round-robin bins therefore remain represented after every reset.
    env->adv_envelope_bin         = (int)(env->rng % (unsigned int)env->adv_envelope_bins);
#endif

    // Keep severity strata tied to lane identity, not to the randomized RNG.
    // A missing seed (or -1) reproduces historical lane-index cohorts.
    DictItem* cohort_seed = dict_get_unsafe(kwargs, "cohort_seed");
    if (cohort_seed != NULL && cohort_seed->value >= 0) {
        // SplitMix64 hashes the distinct (cohort, lane) pair into rand_r state.
        // uint32 seeds are represented exactly by the native double dictionary.
        uint64_t state = ((uint64_t)(uint32_t)cohort_seed->value << 32)
            | (uint64_t)env->rng;
        state += UINT64_C(0x9e3779b97f4a7c15);
        state = (state ^ (state >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        state = (state ^ (state >> 27)) * UINT64_C(0x94d049bb133111eb);
        env->rng = (uint32_t)(state ^ (state >> 31));
    }
    init(env);
}

void my_log(Log* log, Dict* out) {
    dict_set(out, "first_contact_rate", log->first_contact_rate);
    dict_set(out, "first_contact_speed", log->first_contact_speed);
    dict_set(out, "first_contact_omega", log->first_contact_omega);
    dict_set(out, "first_contact_xy", log->first_contact_xy);
    dict_set(out, "first_contact_tilt", log->first_contact_tilt);
    dict_set(out, "touchdown_violation_rate", log->touchdown_violation_rate);
    dict_set(out, "off_pad_rate", log->off_pad_rate);
    dict_set(out, "body_crash_rate", log->body_crash_rate);
    dict_set(out, "peak_rcs_outages", log->peak_rcs_outages);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "fuel_consumption", log->fuel_consumption);
    dict_set(out, "final_speed", log->final_speed);
    dict_set(out, "final_xy_dist", log->final_xy_dist);
    dict_set(out, "final_tilt_deg", log->final_tilt_deg);
    dict_set(out, "final_omega", log->final_omega);
    dict_set(out, "success_rate", log->success_rate);
    dict_set(out, "crash_rate", log->crash_rate);
    dict_set(out, "timeout_rate", log->timeout_rate);
    dict_set(out, "hard_spawn_replay_rate", log->hard_spawn_replay_rate);
    dict_set(out, "landing_error", log->landing_error);
    dict_set(out, "pinpoint_m", log->pinpoint_m);
    dict_set(out, "composite_m", log->composite_m);
    dict_set(out, "landing_score", log->landing_score);
    dict_set(out, "n", log->n);
}
