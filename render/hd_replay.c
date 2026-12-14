// Offline replay of recorded 6DOF flights through the HD renderer (or legacy).
// Usage: hd_replay trace.bin out.mp4|- [speed] [t_start] [t_end] [flags], see README.md
#define PL_ADVERSARIAL 1
#define PL_HEALTH_OBS 1
#define PL_LANDER_OBS_SIZE 40
#define PL_OBS_SIZE 52
#define PL_NUM_ATNS 28
#include "planetary_landing_6dof.h"

#define NF 48
static float* trace; static int T;

static void row_to_env(PlanetaryLanding6DOF* e, float f) {
    if (f < 0) f = 0; if (f > T - 1) f = T - 1;
    int i0 = (int)floorf(f), i1 = i0 + 1 < T ? i0 + 1 : i0; float a = f - i0;
    float* p = trace + i0 * NF; float* q = trace + i1 * NF;
    for (int j = 0; j < 3; j++) { e->r[j] = p[j] + (q[j] - p[j]) * a; e->v[j] = p[7+j] + (q[7+j]-p[7+j]) * a; e->omega[j] = p[10+j]; }
    Quaternion qa = {p[4], p[5], p[6], p[3]}, qb = {q[4], q[5], q[6], q[3]};
    Quaternion qq = QuaternionSlerp(qa, qb, a);
    e->quat[0] = qq.w; e->quat[1] = qq.x; e->quat[2] = qq.y; e->quat[3] = qq.z;
    e->mass = p[13] + (q[13] - p[13]) * a; e->Tnorm_main_last = p[14] + (q[14] - p[14]) * a;
    e->main_thrust_health_last = p[21]; e->rcs_thrust_health_last = p[22];
    e->gimbal_pitch_deg = p[24] + (q[24]-p[24]) * a; e->gimbal_yaw_deg = p[25] + (q[25]-p[25]) * a;
    e->step = (int)p[26];
    for (int j = 0; j < 3; j++) { e->adv_force_world[j] = p[15 + j]; e->adv_torque_body[j] = p[18 + j]; }
    e->adv_misalign_pitch_deg = p[23]; e->adv_misalign_yaw_deg = 0;
    for (int j = 0; j < 16; j++) e->rcs_on_last[j] = p[28 + j] > 0.5f;
    for (int j = 0; j < 4; j++) e->foot_contact_last[j] = p[44 + j] > 0.5f;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage\n"); return 1; }
    FILE* f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f) / sizeof(float); fseek(f, 0, SEEK_SET);
    trace = malloc(n * sizeof(float)); n = fread(trace, sizeof(float), n, f); fclose(f); T = n / NF;
    float speed = argc > 3 ? atof(argv[3]) : 1.0f;
    float t0 = argc > 4 ? atof(argv[4]) : 0.0f, t1 = argc > 5 ? atof(argv[5]) : 1e9f;
    int legacy = 0; float still_t[16]; const char* still_f[16]; int nstill = 0;
    float cam_dist = -1, cam_el = -1, cam_az = -1;
    float pb_t = -1, pb_dur = 4; int pane = 0, outcome = 0, nominal = 0, autozoom = 0, path = 0; float end_t = 0, pf = -1, pt = -1, fps = 30;
    const char* batch_file = NULL; int batch_n = 0, hero = 0; const char* label_policy = NULL; const char* label_source = NULL;
    float ov_t = -1, ov_speed = 3, ov_zoom = 8, moon_alt = -1;
    for (int i = 6; i < argc; i++) {
        if (!strcmp(argv[i], "--legacy")) legacy = 1;
        else if (!strcmp(argv[i], "--still") && i + 2 < argc) { still_t[nstill] = atof(argv[i+1]); still_f[nstill++] = argv[i+2]; i += 2; }
        else if (!strcmp(argv[i], "--cam") && i + 3 < argc) { cam_dist = atof(argv[i+1]); cam_el = atof(argv[i+2]); cam_az = atof(argv[i+3]); i += 3; }
        else if (!strcmp(argv[i], "--size") && i + 2 < argc) { setenv("PL_RENDER_W", argv[i+1], 1); setenv("PL_RENDER_H", argv[i+2], 1); i += 2; }
        else if (!strcmp(argv[i], "--pane")) pane = 1;
        else if (!strcmp(argv[i], "--nominal")) nominal = 1;
        else if (!strcmp(argv[i], "--autozoom")) autozoom = 1;
        else if (!strcmp(argv[i], "--path")) path = 1;
        else if (!strcmp(argv[i], "--pullback") && i + 2 < argc) { pb_t = atof(argv[i+1]); pb_dur = atof(argv[i+2]); i += 2; }
        else if (!strcmp(argv[i], "--outcome") && i + 2 < argc) { outcome = atoi(argv[i+1]); end_t = atof(argv[i+2]); i += 2; }
        else if (!strcmp(argv[i], "--fps") && i + 1 < argc) { fps = atof(argv[i+1]); i += 1; }
        else if (!strcmp(argv[i], "--style") && i + 1 < argc) { setenv("PL_RENDER_STYLE", argv[i+1], 1); i += 1; }
        else if (!strcmp(argv[i], "--batch") && i + 3 < argc) { batch_file = argv[i+1]; batch_n = atoi(argv[i+2]); hero = atoi(argv[i+3]); i += 3; }
        else if (!strcmp(argv[i], "--labels") && i + 2 < argc) { label_policy = argv[i+1]; label_source = argv[i+2]; i += 2; }
        else if (!strcmp(argv[i], "--overview") && i + 3 < argc) { ov_t = atof(argv[i+1]); ov_speed = atof(argv[i+2]); ov_zoom = atof(argv[i+3]); i += 3; }
        else if (!strcmp(argv[i], "--moon-below") && i + 1 < argc) { moon_alt = atof(argv[i+1]); i += 1; }
        else if (!strcmp(argv[i], "--pscale") && i + 2 < argc) { pf = atof(argv[i+1]); pt = atof(argv[i+2]); i += 2; }
    }
    PlanetaryLanding6DOF e = {0};
    e.side = 4; e.leg_length = 1.5f; e.leg_spread = 4; e.t_max = 27000; e.m0 = 10334; e.mass = 10334;
    e.nsteps = 1200; e.dt = 0.1f; e.success_xy_tol = 15; e.success_z_tol = 10; e.success_speed_tol = 1.5f;
    e.gimbal_angle_max_deg = 6; e.vref_v_max = 67; e.vref_v_min = 1; e.vref_d0 = 1000; e.vref_r0_xy = 150;
    e.vref_h_gate = 100; e.vref_r_switch = 400; e.g_moon = 1.625f;
    init_rcs_layout(&e); init_leg_layout(&e);
    if (legacy) setenv("PL_RENDER", "legacy", 1);
    row_to_env(&e, 0);
    e.client = make_client(&e);
    Client* c = e.client; PLHD* hd = (PLHD*)c->hd;
    if (cam_dist > 0) { c->cam_distance = cam_dist; c->cam_elevation = cam_el; c->cam_azimuth = cam_az; }
    if (hd) { hd->hide_help = 1; hd->show_path = path; if (nominal) hd->show_pert = 0; hd->pane_mode = pane; hd->outcome = outcome; hd->outcome_t = end_t; if (pf > 0) { hd->pert_m_per_N = pf; hd->pert_m_per_Nm = pt; } }
    int W = GetScreenWidth(), H = GetScreenHeight();
    FILE* out = NULL;
    if (strcmp(argv[2], "-")) {
        char cmd[1024];
        snprintf(cmd, sizeof cmd, "ffmpeg -v error -y -f rawvideo -pix_fmt rgba -s %dx%d -r %g -i - -c:v libx264 -preset slow -crf 17 -pix_fmt yuv420p -movflags +faststart %s", W, H, fps, argv[2]);
        out = popen(cmd, "w");
    }
    float* batch = NULL;
    if (hd) {
        hd->lab_sev = trace[27]; hd->label_policy = label_policy; hd->label_source = label_source;
        if (batch_file && batch_n > 0) {   // every flight of the batch, for the laboratory view
            FILE* bf = fopen(batch_file, "rb"); fseek(bf, 0, SEEK_END); long bn = ftell(bf) / sizeof(float); fseek(bf, 0, SEEK_SET);
            batch = malloc(bn * sizeof(float)); bn = fread(batch, sizeof(float), bn, bf); fclose(bf);
            hd->swarm = batch; hd->swarm_n = batch_n; hd->swarm_T = bn / (batch_n * 8); hd->swarm_hero = hero;
        }
    }
    float tend = t1 < 1e8f ? t1 : (T - 1) * e.dt + 3.0f;
    // The Moon replaces the laboratory once the lander is below moon_alt, after the overview.
    // From 30 m down it plays in real time.
    float t_moon = -1, t_slow = -1;
    for (int st = 0; moon_alt > 0 && st < T; st++) {
        if (t_moon < 0 && st * e.dt > ov_t + ov_zoom && trace[st * NF + 2] - 3.5f < moon_alt) t_moon = st * e.dt;
        if (t_moon >= 0 && t_slow < 0 && trace[st * NF + 2] - 3.5f < 30.0f) t_slow = st * e.dt;
    }
    int last_trail = -1, si = 0;
    if (hd && t0 > 0) {   // pre-fill the trail so a clip starting mid-flight still shows the path flown so far
        for (int st = 0; st < (int)(t0 / e.dt) && st < T; st++) { float* rr = trace + st * NF; plhd_push_trail(hd, rr); }
        last_trail = (int)(t0 / e.dt) - 1;
    }
    float az0 = c->cam_azimuth;
    for (float tsim = t0; tsim <= tend; ) {
        row_to_env(&e, tsim / e.dt);
        // Overview first: every flight at ov_speed until ov_t, then the camera closes in on this one.
        float u = 1, spd = speed;
        if (ov_t >= 0) {
            u = fminf(fmaxf((tsim - ov_t) / ov_zoom, 0.0f), 1.0f); u = u * u * (3 - 2 * u);
            spd = ov_speed + (speed - ov_speed) * u;
        }
        if (t_slow >= 0 && tsim > t_slow) spd += (1 - spd) * fminf((tsim - t_slow) / 3.0f, 1.0f);
        if (legacy) {
            c_render(&e);   // legacy path (also waits dt; fine offline)
        } else {
            PLDrawState s; plhd_capture(&e, &s); s.t = (outcome && tsim > end_t) ? end_t : tsim;   // clock stops at termination
            if (nominal) s.has_ext = 0;
            int row = (int)(tsim / e.dt); if (row > T - 1) row = T - 1;
            for (int j = 0; j < 16; j++) s.rcs_failed[j] = trace[row * NF + 28 + j] < -0.5f;
            hd->swarm_t = tsim / e.dt; hd->overview = 1 - u; hd->lab_speed = spd;
            if (t_moon >= 0) { hd->style_to = 0; hd->fade = (tsim - t_moon) / 1.5f; }
            if (autozoom) {   // wide while high (whole path in view), close for touchdown
                float alt = fmaxf(s.r[2] - 3.5f, 0.0f);
                c->cam_distance = 34.0f + 0.30f * alt; c->cam_elevation = 0.20f + 0.10f * fminf(alt / 900.0f, 1.0f);
                if (hd->hud_lab) c->cam_distance = 30.0f + 0.10f * alt;   // the laboratory shows the lander from close
            }
            if (s.step != last_trail) { plhd_push_trail(hd, s.r); last_trail = s.step; }
            Vector3 tgt = {s.r[0], s.r[1], s.r[2]};
            if (pb_t >= 0 && tsim > pb_t) {   // after touchdown: pull back until the whole flown path is in frame
                float u = fminf((tsim - pb_t) / pb_dur, 1.0f); u = u * u * (3 - 2 * u);
                float* r0 = trace;   // first trace row = spawn point
                Vector3 mid = {0.5f * (r0[0] + s.r[0]), 0.5f * (r0[1] + s.r[1]), 0.5f * (r0[2] + s.r[2])};
                float ext = sqrtf((r0[0]-s.r[0])*(r0[0]-s.r[0]) + (r0[1]-s.r[1])*(r0[1]-s.r[1]) + (r0[2]-s.r[2])*(r0[2]-s.r[2]));
                float dw = 0.70f * ext / tanf(22.5f * DEG2RAD);
                c->cam_distance = expf((1 - u) * logf(c->cam_distance) + u * logf(dw));
                float off = Vector3Distance(tgt, mid);   // move the aim point only as far as keeps the lander in frame
                float kk = off > 1e-3f ? fminf(u, 0.72f * c->cam_distance * tanf(22.5f * DEG2RAD) / off) : u;
                tgt = Vector3Lerp(tgt, mid, kk);
                c->cam_elevation = (1 - u) * c->cam_elevation + u * 0.06f;
            }
            if (ov_t >= 0) {   // from the whole cone, slowly turning, to this lander seen from close
                Vector3 mid = {0, 0, 0.44f * hd->cone_z};
                tgt = Vector3Lerp(mid, tgt, u);
                c->cam_distance = expf((1 - u) * logf(1.62f * hd->cone_z) + u * logf(c->cam_distance));
                c->cam_elevation = (1 - u) * 0.10f + u * c->cam_elevation;
                c->cam_azimuth = az0 - 0.016f * fmaxf(ov_t + ov_zoom - tsim, 0.0f);
            }
            pl_update_camera(c, tgt);
            float gz = plhd_height(c->camera.position.x, c->camera.position.y) + 1.5f;
            if (c->camera.position.z < gz) c->camera.position.z = gz;
            plhd_frame(hd, c->camera, &s, &e, spd / fps);
        }
        if (out) { unsigned char* px = rlReadScreenPixels(W, H); fwrite(px, 1, W * H * 4, out); RL_FREE(px); }
        while (si < nstill && tsim >= still_t[si]) {
            Image im = LoadImageFromScreen(); ExportImage(im, still_f[si]); UnloadImage(im); si++;
        }
        if (!out && si >= nstill) break;
        tsim += spd / fps;
    }
    if (out) pclose(out);
    close_client(c);
    return 0;
}
