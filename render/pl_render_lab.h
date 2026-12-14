// pl_render_lab.h — laboratory style of the HD renderer.
//
// The same lander and the same flight as the lunar scene, shown as a test in a laboratory: a flat
// floor with a range grid and the landing pad, the cone the flights start in, every other flight of
// the same batch as a small marker with its path, and a display. The colors are those of the paper's
// figures on a dark ground: blue for the landing policy, violet for the adversary, red for what has
// failed. Included from pl_render_hd.h, which selects it with hd->style.

#ifndef PL_RENDER_LAB_H
#define PL_RENDER_LAB_H

static const Color LAB_POLICY = {125, 180, 255, 255}, LAB_ADV = {178, 140, 255, 255}, LAB_ADV2 = {224, 210, 255, 255};
static const Color LAB_FAIL = {255, 77, 94, 255}, LAB_TEXT = {228, 234, 244, 255}, LAB_DIM = {150, 160, 178, 255};
static const Color LAB_PANEL = {12, 16, 23, 255};
static const Color LAB_BG = {2, 3, 5, 255};   // background, linear: the floor fades into it far away

// An sRGB color as the linear value the HDR scene target expects, times a gain.
static Color lab_lin(Color c, float gain, float alpha) {
    float v[3] = {c.r / 255.0f, c.g / 255.0f, c.b / 255.0f};
    for (int i = 0; i < 3; i++) v[i] = fminf(powf(v[i], 2.2f) * gain, 1.0f) * 255.0f;
    return (Color){(unsigned char)v[0], (unsigned char)v[1], (unsigned char)v[2], (unsigned char)(255 * plhd_clampf(alpha, 0, 1))};
}

// Floor: range grid (10 m and 100 m), range rings every 50 m, the pad with its success radius and
// a tick every 10 degrees around it.
static const char* PLHD_FLOOR_FS =
"#version 330\n"
"in vec3 fragPos; in vec3 fragNormal; in vec2 fragUV; in vec3 objPos; in vec4 fragColor;\n"
"out vec4 finalColor;\n"
"uniform vec3 sunDir; uniform vec3 viewPos; uniform vec4 marker; uniform vec3 engineLightPos; uniform vec3 engineLightColor;\n"
PLHD_GLSL_COMMON
"vec3 lin(vec3 c){ return pow(c, vec3(2.2)); }\n"
"float grid(vec2 p, float cell, float w){ vec2 c = p/cell; vec2 fw = max(fwidth(c), vec2(1e-6));\n"
"  vec2 g = abs(fract(c-0.5)-0.5)/fw; float l = 1.0 - clamp(min(g.x,g.y)/w, 0.0, 1.0);\n"
"  return l*(1.0 - smoothstep(0.10, 0.40, max(fw.x,fw.y))); }\n"
"float ring(float r, float R, float w){ return 1.0 - clamp(abs(r-R)/(max(fwidth(r),1e-6)*w), 0.0, 1.0); }\n"
"float ticks(float ang, float r, float step_, float fr){ float d = abs(fract(ang/step_ + 0.5) - 0.5)*step_*r;\n"
"  return 1.0 - smoothstep(0.07, 0.07 + fr, d); }\n"
"void main(){\n"
"  vec2 p = fragPos.xy; float r = length(p); float dist = length(viewPos - fragPos);\n"
"  vec3 bg = vec3(2.0, 3.0, 5.0)/255.0; vec3 base = lin(vec3(0.105,0.122,0.160));\n"
"  vec3 line = lin(vec3(0.49,0.71,1.0)); vec3 warm = lin(vec3(0.976,0.788,0.545));\n"
"  vec3 col = base;\n"
"  col = mix(col, line, grid(p, 10.0, 1.0)*0.045 + grid(p, 100.0, 1.4)*0.14);\n"
"  float rr = 0.0; for(int i=1;i<=8;i++) rr = max(rr, ring(r, 50.0*float(i), 1.3));\n"
"  col = mix(col, line, rr*0.24*(1.0 - smoothstep(0.5, 3.0, fwidth(r))));\n"
"  float R = marker.x; float fr = max(fwidth(r), 1e-6);\n"
"  float inside = 1.0 - smoothstep(R - fr, R, r);\n"
"  col = mix(col, lin(vec3(0.135,0.158,0.205)), inside);\n"
"  col = mix(col, line, inside*(grid(p, 5.0, 1.0)*0.10 + ring(r, 5.0, 1.2)*0.30));\n"
"  float ang = atan(p.y, p.x); float near = 1.0 - smoothstep(0.3, 1.2, fr);\n"
"  float tk = ticks(ang, r, 0.174533, fr)*step(R, r)*step(r, R + 1.4);\n"
"  tk = max(tk, ticks(ang, r, 1.570796, fr)*step(R, r)*step(r, R + 3.4));\n"
"  col = mix(col, line, max(tk*near, ring(r, R, 1.8)));\n"
"  float sh = shadowAt(fragPos, vec3(0,0,1), normalize(sunDir)); col *= mix(0.42, 1.0, sh);\n"
"  vec3 el = engineLightPos - fragPos; float ed = length(el);\n"
"  col += warm*engineLightColor.r*1.2/(1.0 + ed*ed*0.05);\n"
"  col = mix(col, bg, smoothstep(600.0, 5200.0, dist));\n"
"  finalColor = vec4(col, 1.0);\n"
"}\n";

// A font at about px pixels. raylib sizes the atlas itself and can leave the last glyphs out,
// so a smaller size is tried until all of them are in.
static Font lab_font(const char* path, const char* fallback, int px) {
    const char* paths[] = {path, fallback, NULL};
    int cps[100]; int n = 0;
    for (int c = 32; c < 127; c++) cps[n++] = c;
    cps[n++] = 0xB1; cps[n++] = 0xB0; cps[n++] = 0xD7;
    for (int i = 0; paths[i]; i++) if (FileExists(paths[i])) {
        for (int size = px; size >= 32; size = size * 7 / 8) {
            Font f = LoadFontEx(paths[i], size, cps, n);
            int ok = f.texture.id != 0;
            for (int g = 0; ok && g < f.glyphCount; g++)
                if ((f.glyphs[g].value != 32 && f.recs[g].width <= 0) || f.recs[g].y + f.recs[g].height > f.texture.height) ok = 0;
            if (ok) { GenTextureMipmaps(&f.texture); SetTextureFilter(f.texture, TEXTURE_FILTER_TRILINEAR); return f; }
            if (f.texture.id) UnloadFont(f);
        }
    }
    return (Font){0};
}

static void plhd_lab_create(PLHD* hd, const PlanetaryLanding6DOF* env) {
    hd->floor = plhd_shader(PLHD_VS, PLHD_FLOOR_FS);
    hd->floor.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(hd->floor, "matModel");
    hd->floor.locs[SHADER_LOC_MATRIX_NORMAL] = GetShaderLocation(hd->floor, "matNormal");
    hd->fl_sun = GetShaderLocation(hd->floor, "sunDir"); hd->fl_view = GetShaderLocation(hd->floor, "viewPos");
    hd->fl_lvp = GetShaderLocation(hd->floor, "lightVP"); hd->fl_smap = GetShaderLocation(hd->floor, "shadowMap");
    hd->fl_texel = GetShaderLocation(hd->floor, "shadowTexel"); hd->fl_marker = GetShaderLocation(hd->floor, "marker");
    hd->fl_elpos = GetShaderLocation(hd->floor, "engineLightPos"); hd->fl_elcol = GetShaderLocation(hd->floor, "engineLightColor");
    PLMB fl = {0}; float e = 9000.0f;
    plmb_quad(&fl, (Vector3){-e, -e, 0}, (Vector3){e, -e, 0}, (Vector3){e, e, 0}, (Vector3){-e, e, 0});
    hd->m_floor = plmb_upload(&fl);
    // The other flights of the batch are drawn with this small stand-in for the lander.
    float h = 0.5f * env->side; PLMB px = {0};
    plmb_octa(&px, &px, &px, 0.98f * h, 0.34f * h, -h, 0.25f * h);
    plmb_octa(&px, &px, NULL, 0.70f * h, 0.24f * h, 0.25f * h, 0.93f * h);
    for (int i = 0; i < PL_NUM_LEGS; i++) {
        Vector3 foot = plhd_v3(env->leg_foot[i]);
        float sx = foot.x >= 0 ? 1.f : -1.f, sy = foot.y >= 0 ? 1.f : -1.f;
        plmb_tube(&px, (Vector3){sx * 0.80f * h, sy * 0.80f * h, 0.1f * h}, (Vector3){foot.x, foot.y, foot.z + 0.1f}, 0.16f, 0.16f, 5, 0);
        plmb_tube(&px, (Vector3){foot.x, foot.y, foot.z + 0.2f}, foot, 0.55f, 0.55f, 8, 1);
    }
    hd->m_proxy = plmb_upload(&px);
    int fpx = hd->h > 720 ? 64 * hd->h / 720 : 64;   // the largest figures are drawn about half this tall
    hd->font_h = lab_font("resources/shared/JetBrainsMono-SemiBold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", fpx);
    hd->font_l = lab_font("resources/shared/JetBrainsMono-Medium.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", fpx);
    hd->lab_sun = Vector3Normalize((Vector3){0.42f, 0.30f, 0.86f});
    hd->cone_z = 1000.0f; hd->cone_r = 150.0f; hd->lab_bound = 2500.0f; hd->lab_speed = 1.0f;
    hd->mix_a = LoadRenderTexture(hd->w, hd->h); hd->mix_b = LoadRenderTexture(hd->w, hd->h);
}

// ── 3D pieces ───────────────────────────────────────────────────────────────

// A line of constant width on screen (px), as a quad that faces the camera. Call between rlBegin(RL_QUADS) and rlEnd().
static void lab_ribbon(const PLHD* hd, Camera3D cam, Vector3 a, Vector3 b, float px, Color ca, Color cb) {
    Vector3 d = Vector3Subtract(b, a); if (Vector3Length(d) < 1e-3f) return;
    Vector3 mid = Vector3Lerp(a, b, 0.5f);
    Vector3 side = Vector3Normalize(Vector3CrossProduct(d, Vector3Subtract(mid, cam.position)));
    float k = px * tanf(cam.fovy * 0.5f * DEG2RAD) / hd->h;
    float wa = k * Vector3Distance(a, cam.position), wb = k * Vector3Distance(b, cam.position);
    Vector3 a0 = Vector3Add(a, Vector3Scale(side, wa)), a1 = Vector3Subtract(a, Vector3Scale(side, wa));
    Vector3 b0 = Vector3Add(b, Vector3Scale(side, wb)), b1 = Vector3Subtract(b, Vector3Scale(side, wb));
    rlColor4ub(ca.r, ca.g, ca.b, ca.a); rlTexCoord2f(0, 0); rlVertex3f(a0.x, a0.y, a0.z); rlTexCoord2f(0, 1); rlVertex3f(a1.x, a1.y, a1.z);
    rlColor4ub(cb.r, cb.g, cb.b, cb.a); rlTexCoord2f(1, 1); rlVertex3f(b1.x, b1.y, b1.z); rlTexCoord2f(1, 0); rlVertex3f(b0.x, b0.y, b0.z);
}

// The cone the flights start in: apex on the pad, a ring every 100 m of altitude.
static void plhd_lab_cone(PLHD* hd, Camera3D cam, float alpha) {
    if (alpha <= 0.01f) return;
    Color c = lab_lin(LAB_POLICY, 1.0f, 0.40f * alpha), c2 = lab_lin(LAB_POLICY, 1.0f, 0.20f * alpha);
    rlDisableDepthMask(); BeginBlendMode(BLEND_ALPHA);
    rlSetTexture(rlGetTextureIdDefault()); rlBegin(RL_QUADS);
    for (int k = 1; k <= 10; k++) {
        float z = hd->cone_z * k / 10, R = hd->cone_r * k / 10;
        for (int i = 0; i < 72; i++) {
            float a0 = 2 * PI * i / 72, a1 = 2 * PI * (i + 1) / 72;
            lab_ribbon(hd, cam, (Vector3){R * cosf(a0), R * sinf(a0), z}, (Vector3){R * cosf(a1), R * sinf(a1), z},
                       k == 10 ? 1.6f : 1.0f, k == 10 ? c : c2, k == 10 ? c : c2);
        }
    }
    for (int i = 0; i < 12; i++) {
        float a = 2 * PI * i / 12;
        Vector3 top = {hd->cone_r * cosf(a), hd->cone_r * sinf(a), hd->cone_z};
        for (int j = 0; j < 50; j++)   // short pieces, so the width is right along the whole line
            lab_ribbon(hd, cam, Vector3Scale(top, j / 50.0f), Vector3Scale(top, (j + 1) / 50.0f), 1.0f, c2, c2);
    }
    rlEnd(); rlDrawRenderBatchActive(); rlSetTexture(0);
    EndBlendMode(); rlEnableDepthMask();
}

// Row of the batch file for flight i at step t: position (3), quaternion wxyz (4), state
// (1 flying, 2 landed, 3 failed).
static const float* lab_swarm_row(const PLHD* hd, int t, int i) {
    if (t < 0) t = 0; if (t > hd->swarm_T - 1) t = hd->swarm_T - 1;
    return hd->swarm + ((size_t)t * hd->swarm_n + i) * 8;
}

// Every other flight of the batch: its path so far, a small lander, a light for the engine.
static void plhd_lab_swarm(PLHD* hd, Camera3D cam) {
    hd->n_fly = hd->n_land = hd->n_fail = 0;
    if (!hd->swarm) return;
    float ft = hd->swarm_t; int t0 = (int)floorf(ft); float a = ft - t0;
    Color fly = lab_lin(LAB_POLICY, 1.0f, 1.0f), fail = lab_lin(LAB_FAIL, 1.0f, 1.0f);
    Vector3 z3 = {0, 0, 0};
    float ov = plhd_smooth(0.0f, 0.6f, hd->overview), faint = ov;   // one flight in view: the others fade out
    // Small landers (lit, with the shader state the caller left for the lander).
    for (int i = 0; i < hd->swarm_n; i++) {
        const float* p = lab_swarm_row(hd, t0, i); const float* q = lab_swarm_row(hd, t0 + 1, i);
        int st = (int)p[7];
        if (st == 1) hd->n_fly++; else if (st == 2) hd->n_land++; else if (st == 3) hd->n_fail++;
        if (i == hd->swarm_hero || st == 0) continue;
        float pose[4] = {p[3], p[4], p[5], p[6]};
        Vector3 r = {p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a, p[2] + (q[2] - p[2]) * a};
        Matrix B = MatrixMultiply(pl_quat_to_matrix(pose), MatrixTranslate(r.x, r.y, r.z));
        if (ov <= 0.01f) continue;
        plhd_set_lit(hd, Fade(st == 3 ? LAB_FAIL : LAB_POLICY, ov), 0.0f, 0.7f, 0.0f, 0, z3);
        DrawMesh(hd->m_proxy, hd->mat, B);
    }
    rlDrawRenderBatchActive();
    // Paths.
    rlDisableDepthMask(); BeginBlendMode(BLEND_ALPHA);
    rlSetTexture(rlGetTextureIdDefault()); rlBegin(RL_QUADS);
    for (int i = 0; i < hd->swarm_n; i++) {
        if (i == hd->swarm_hero) continue;
        int st = (int)lab_swarm_row(hd, t0, i)[7]; if (st == 0) continue;
        Color c = st == 3 ? fail : fly;
        Vector3 prev = plhd_v3(lab_swarm_row(hd, 0, i));
        for (int t = 10; ; t += 10) {
            int last = t >= t0; int tt = last ? t0 : t;
            Vector3 cur = plhd_v3(lab_swarm_row(hd, tt, i));
            float k0 = 0.10f + 0.34f * (float)(tt - 10 < 0 ? 0 : tt - 10) / (t0 + 1), k1 = 0.10f + 0.34f * (float)tt / (t0 + 1);
            lab_ribbon(hd, cam, prev, cur, 0.9f, (Color){c.r, c.g, c.b, (unsigned char)(255 * k0 * faint)}, (Color){c.r, c.g, c.b, (unsigned char)(255 * k1 * faint)});
            prev = cur; if (last) break;
        }
    }
    rlEnd(); rlDrawRenderBatchActive(); rlSetTexture(0);
    EndBlendMode();
    // From far away every flight is a point of light: blue, or red once it has failed.
    BeginShaderMode(hd->sprite);
    float g = 1.5f; SetShaderValue(hd->sprite, hd->sp_gain, &g, SHADER_UNIFORM_FLOAT);
    BeginBlendMode(BLEND_ADDITIVE);
    rlSetTexture(hd->dot.id); rlBegin(RL_QUADS);
    float px = 2.0f * tanf(cam.fovy * 0.5f * DEG2RAD) / hd->h;
    for (int i = 0; i < hd->swarm_n; i++) {
        const float* p = lab_swarm_row(hd, t0, i); const float* q = lab_swarm_row(hd, t0 + 1, i);
        int st = (int)p[7]; if (i == hd->swarm_hero || st == 0) continue;
        Vector3 r = {p[0] + (q[0] - p[0]) * a, p[1] + (q[1] - p[1]) * a, p[2] + (q[2] - p[2]) * a};
        float d = Vector3Distance(r, cam.position);
        float far = plhd_smooth(150.0f, 500.0f, d) * ov;     // only a point from far away
        if (far <= 0) continue;
        plhd_sprite(r, (st == 3 ? 11.0f : 8.5f) * px * d, lab_lin(st == 3 ? LAB_FAIL : LAB_POLICY, 1.0f, far));
    }
    rlEnd(); rlDrawRenderBatchActive(); rlSetTexture(0);
    EndBlendMode(); EndShaderMode(); rlEnableDepthMask();
}

// Failed thrusters of the lander in view: a red light on each.
static void plhd_lab_failed(PLHD* hd, const PLDrawState* s, const PlanetaryLanding6DOF* geom) {
    Matrix B = plhd_body_matrix(s);
    rlDisableDepthMask(); BeginShaderMode(hd->sprite);
    float g = 1.6f; SetShaderValue(hd->sprite, hd->sp_gain, &g, SHADER_UNIFORM_FLOAT);
    BeginBlendMode(BLEND_ADDITIVE);
    rlSetTexture(hd->dot.id); rlBegin(RL_QUADS);
    for (int i = 0; i < PL_NUM_RCS; i++) {
        if (!s->rcs_failed[i]) continue;
        Vector3 p = plhd_v3(geom->rcs_pos[i]), d = plhd_v3(geom->rcs_dir[i]);
        Vector3 w = Vector3Transform(Vector3Subtract((Vector3){p.x * 0.98f, p.y * 0.98f, p.z - 0.05f}, Vector3Scale(d, 0.30f)), B);
        plhd_sprite(w, 0.55f, lab_lin(LAB_FAIL, 1.0f, 1.0f));
    }
    rlEnd(); rlDrawRenderBatchActive(); rlSetTexture(0);
    EndBlendMode(); EndShaderMode(); rlEnableDepthMask();
}

// ── Display ─────────────────────────────────────────────────────────────────
// An altitude scale on the left, one panel for the landing policy (blue edge) and one for the
// adversary (violet edge), the success limits and a view from above on the right.

static float lab_k;   // scale of the display: 1 at 720 lines
static void lab_text(const PLHD* hd, int bold, const char* t, float x, float y, float size, Color c) {
    Font f = bold ? hd->font_h : hd->font_l;
    if (f.texture.id) DrawTextEx(f, t, (Vector2){x * lab_k, y * lab_k}, size * lab_k, 0, c);
    else DrawText(t, (int)(x * lab_k), (int)(y * lab_k), (int)(size * lab_k), c);
}
static float lab_text_w(const PLHD* hd, int bold, const char* t, float size) {
    Font f = bold ? hd->font_h : hd->font_l;
    if (f.texture.id) return MeasureTextEx(f, t, size * lab_k, 0).x / lab_k;
    return (float)MeasureText(t, (int)(size * lab_k)) / lab_k;
}
static void lab_text_r(const PLHD* hd, int bold, const char* t, float xr, float y, float size, Color c) {
    lab_text(hd, bold, t, xr - lab_text_w(hd, bold, t, size), y, size, c);
}
static void lab_rect(float x, float y, float w, float h, Color c) {
    DrawRectangleRec((Rectangle){x * lab_k, y * lab_k, w * lab_k, h * lab_k}, c);
}
static void lab_line(float x0, float y0, float x1, float y1, float t, Color c) {
    DrawLineEx((Vector2){x0 * lab_k, y0 * lab_k}, (Vector2){x1 * lab_k, y1 * lab_k}, t * lab_k, c);
}
// A dark panel with an edge in the color of whose data it holds.
static void lab_panel(float x, float y, float w, float h, Color edge, float a) {
    lab_rect(x, y, w, h, Fade(LAB_PANEL, 0.80f * a));
    lab_rect(x, y, 3, h, Fade(edge, a));
}
// Name on the left, value on the right.
static void lab_kv(const PLHD* hd, float x, float y, float w, const char* label, const char* val, Color vc, float a) {
    lab_text(hd, 0, label, x, y + 2, 10.5f, Fade(LAB_DIM, a));
    lab_text_r(hd, 1, val, x + w, y, 13.5f, Fade(vc, a));
}
// The same with a bar under it: the value as a share of its bound.
static void lab_meter(const PLHD* hd, float x, float y, float w, const char* label, const char* val, float frac, Color c, float a) {
    lab_kv(hd, x, y, w, label, val, LAB_TEXT, a);
    lab_rect(x, y + 19, w, 2.5f, Fade(LAB_DIM, 0.22f * a));
    lab_rect(x, y + 19, w * plhd_clampf(frac, 0, 1), 2.5f, Fade(c, a));
}

// The 16 thrusters seen from above, where they are on the vehicle. A stroke is a thruster that
// fires sideways, a dot one that fires up or down. Blue: firing. Red: switched off.
static void lab_thrusters(const PLDrawState* s, const PlanetaryLanding6DOF* geom, float cx, float cy, float half, float a) {
    float h = 0.5f * geom->side;
    DrawRectangleLinesEx((Rectangle){(cx - half) * lab_k, (cy - half) * lab_k, 2 * half * lab_k, 2 * half * lab_k}, 1.0f * lab_k, Fade(LAB_DIM, 0.45f * a));
    int up_down[4] = {0, 0, 0, 0};
    for (int i = 0; i < PL_NUM_RCS; i++) {
        int corner = i / 4;
        float sx = geom->rcs_pos[i][0] >= 0 ? 1.0f : -1.0f, sy = geom->rcs_pos[i][1] >= 0 ? 1.0f : -1.0f;
        float px = cx + geom->rcs_pos[i][0] / h * half, py = cy - geom->rcs_pos[i][1] / h * half;
        int on = s->rcs_on[i], off = s->rcs_failed[i];
        Color c = off ? Fade(LAB_FAIL, a) : on ? Fade(LAB_POLICY, a) : Fade(LAB_DIM, 0.55f * a);
        if (fabsf(geom->rcs_dir[i][2]) < 0.5f) {
            float dx = geom->rcs_dir[i][0], dy = -geom->rcs_dir[i][1];
            lab_line(px + dx * 4, py + dy * 4, px + dx * 14, py + dy * 14, (on || off) ? 3.0f : 1.5f, c);
        } else {
            // Next to the corner, away from the pair that fires sideways.
            int along_x = fabsf(geom->rcs_dir[corner * 4][0]) > 0.5f;
            float d = 6.0f + 8.0f * up_down[corner]++;
            Vector2 q = {(px + (along_x ? 0 : sx * d)) * lab_k, (py - (along_x ? sy * d : 0)) * lab_k};
            if (on || off) DrawCircleV(q, 3.0f * lab_k, c);
            else DrawRing(q, 1.8f * lab_k, 3.0f * lab_k, 0, 360, 20, c);
        }
    }
}

static void plhd_lab_hud(PLHD* hd, Camera3D cam, const PLDrawState* s, const PlanetaryLanding6DOF* geom) {
    if (!hd->show_hud) return;
    lab_k = hd->h / 720.0f;
    float W = hd->w / lab_k, H = 720.0f; char buf[96];
    // ov: display of all flights, a: of one flight. One goes out before the other comes in.
    float ov = plhd_smooth(0.55f, 1.0f, hd->overview), a = plhd_smooth(0.55f, 1.0f, 1.0f - hd->overview);

    // Name of the laboratory: the two players as two dots.
    DrawCircleV((Vector2){31 * lab_k, 32 * lab_k}, 4.2f * lab_k, LAB_POLICY);
    DrawCircleV((Vector2){40 * lab_k, 32 * lab_k}, 4.2f * lab_k, Fade(LAB_ADV, 0.92f));
    lab_text(hd, 1, "ADVERSARIAL LANDING LEAGUE", 52, 25, 13, LAB_TEXT);
    float tw = lab_text_w(hd, 1, "ADVERSARIAL LANDING LEAGUE", 13);
    lab_text(hd, 0, "LABORATORY", 52 + tw + 12, 27, 10.5f, LAB_DIM);
    if (hd->lab_speed > 1.05f) {
        snprintf(buf, sizeof buf, "×%.1f", hd->lab_speed);
        lab_text(hd, 0, buf, 52 + tw + 12 + lab_text_w(hd, 0, "LABORATORY", 10.5f) + 12, 27, 10.5f, LAB_POLICY);
    }

    // Altitude scale, from the pad to the top of the cone.
    float ty0 = 70, ty1 = H - 40, ax = 62;
    #define LAB_ALT_Y(z) (ty1 - plhd_clampf((z) / hd->cone_z, 0, 1) * (ty1 - ty0))
    lab_rect(20, ty0 - 12, 54, ty1 - ty0 + 24, Fade(LAB_PANEL, 0.62f));
    lab_line(ax, ty0, ax, ty1, 1.2f, Fade(LAB_DIM, 0.8f));
    for (int m = 0; m <= 10; m++) {
        float yy = LAB_ALT_Y(hd->cone_z * m / 10);
        lab_line(ax - (m % 2 ? 4 : 7), yy, ax, yy, 1.2f, Fade(LAB_DIM, 0.8f));
        if (m % 2 == 0) { snprintf(buf, sizeof buf, "%d", (int)(hd->cone_z * m / 10)); lab_text_r(hd, 0, buf, ax - 10, yy - 5, 9.5f, LAB_DIM); }
    }
    if (ov > 0.01f && hd->swarm) {   // every flight of the batch as a dash
        int t0 = (int)hd->swarm_t;
        for (int i = 0; i < hd->swarm_n; i++) {
            const float* p = lab_swarm_row(hd, t0, i); int st = (int)p[7];
            if (st == 0 || i == hd->swarm_hero) continue;
            float yy = LAB_ALT_Y(p[2]);
            lab_line(ax + 2, yy, ax + 8, yy, 1.2f, Fade(st == 3 ? LAB_FAIL : LAB_POLICY, (st == 3 ? 0.8f : 0.35f) * ov));
        }
    }
    float ay = LAB_ALT_Y(s->r[2]);
    DrawTriangle((Vector2){(ax + 2) * lab_k, ay * lab_k}, (Vector2){(ax + 10) * lab_k, (ay + 4.5f) * lab_k},
                 (Vector2){(ax + 10) * lab_k, (ay - 4.5f) * lab_k}, LAB_TEXT);
    #undef LAB_ALT_Y

    float x = 86, y = 58, w = 268, in = 14;
    if (ov > 0.01f && hd->swarm) {
        // All flights: how many, and how they are doing.
        lab_panel(x, y, w, hd->label_policy ? 216 : 164, LAB_POLICY, ov);
        lab_text(hd, 0, "BATCH", x + in, y + 12, 10.5f, Fade(LAB_DIM, ov));
        if (hd->lab_sev > 0) { snprintf(buf, sizeof buf, "SEVERITY %.2f", hd->lab_sev); lab_text_r(hd, 0, buf, x + w - in, y + 12, 10.5f, Fade(LAB_DIM, ov)); }
        snprintf(buf, sizeof buf, "%d", hd->swarm_n);
        lab_text(hd, 1, buf, x + in, y + 32, 36, Fade(LAB_TEXT, ov));
        lab_text(hd, 0, "FLIGHTS IN PARALLEL", x + in + lab_text_w(hd, 1, buf, 36) + 10, y + 52, 10.5f, Fade(LAB_DIM, ov));
        float bw = w - 2 * in, n = (float)(hd->swarm_n > 0 ? hd->swarm_n : 1);
        float wl = bw * hd->n_land / n, wf = bw * hd->n_fail / n;
        lab_rect(x + in, y + 80, bw, 5, Fade(LAB_POLICY, 0.28f * ov));
        lab_rect(x + in, y + 80, wl, 5, Fade(LAB_POLICY, ov));
        lab_rect(x + in + bw - wf, y + 80, wf, 5, Fade(LAB_FAIL, ov));
        snprintf(buf, sizeof buf, "%d", hd->n_fly);  lab_kv(hd, x + in, y + 96, bw, "FLYING", buf, LAB_TEXT, ov);
        snprintf(buf, sizeof buf, "%d", hd->n_land); lab_kv(hd, x + in, y + 116, bw, "LANDED", buf, LAB_POLICY, ov);
        snprintf(buf, sizeof buf, "%d", hd->n_fail); lab_kv(hd, x + in, y + 136, bw, "FAILED", buf, LAB_FAIL, ov);
        if (hd->label_policy) {
            lab_rect(x + in, y + 162, bw, 1, Fade(LAB_DIM, 0.35f * ov));
            lab_kv(hd, x + in, y + 172, bw, "LANDING POLICY", hd->label_policy, LAB_POLICY, ov);
            lab_kv(hd, x + in, y + 192, bw, "ADVERSARY", hd->label_source, LAB_ADV, ov);
        }
        // Size of the cone.
        Vector3 cr = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(cam.target, cam.position), cam.up));
        for (int i = 0; i < 2; i++) {
            float f = i ? 0.5f : 1.0f;
            Vector2 q = GetWorldToScreenEx((Vector3){cr.x * hd->cone_r * f, cr.y * hd->cone_r * f, hd->cone_z * f}, cam, hd->w, hd->h);
            snprintf(buf, sizeof buf, "%.0f m", hd->cone_z * f);
            lab_text(hd, 0, buf, q.x / lab_k + 10, q.y / lab_k - 5, 10.5f, Fade(LAB_DIM, ov));
        }
        // The flight the camera will follow.
        Vector2 sp = GetWorldToScreenEx(plhd_v3(s->r), cam, hd->w, hd->h);
        if (sp.x > 0 && sp.x < hd->w && sp.y > 0 && sp.y < hd->h) {
            float tx = sp.x / lab_k + 30, ty = sp.y / lab_k - 26;
            DrawRing(sp, 7.0f * lab_k, 8.4f * lab_k, 0, 360, 40, Fade(LAB_TEXT, ov));
            lab_line(sp.x / lab_k + 6.5f, sp.y / lab_k - 6.5f, tx - 4, ty + 9, 1.2f, Fade(LAB_TEXT, ov));
            snprintf(buf, sizeof buf, "FLIGHT %03d", hd->swarm_hero);
            lab_rect(tx - 6, ty - 3, lab_text_w(hd, 1, buf, 11.5f) + 12, 18, Fade(LAB_PANEL, 0.80f * ov));
            lab_text(hd, 1, buf, tx, ty, 11.5f, Fade(LAB_TEXT, ov));
        }
    }
    if (a <= 0.01f) return;

    float hspd = sqrtf(s->v[0]*s->v[0] + s->v[1]*s->v[1]);
    float spd = sqrtf(hspd*hspd + s->v[2]*s->v[2]);
    float dxy = sqrtf(s->r[0]*s->r[0] + s->r[1]*s->r[1]);
    float zw[3]; pl_quat_rotate(s->quat, (float[3]){0, 0, 1}, zw);
    float tilt = acosf(plhd_clampf(zw[2], -1, 1)) * RAD2DEG;
    float bw = w - 2 * in;

    // The landing policy and the state of its flight.
    lab_panel(x, y, w, 218, LAB_POLICY, a);
    lab_text(hd, 0, "LANDING POLICY", x + in, y + 12, 10.5f, Fade(LAB_DIM, a));
    if (hd->label_policy) lab_text_r(hd, 1, hd->label_policy, x + w - in, y + 10, 13.5f, Fade(LAB_POLICY, a));
    snprintf(buf, sizeof buf, "%.0f", fmaxf(s->r[2], 0));
    lab_text(hd, 1, buf, x + in, y + 32, 36, Fade(LAB_TEXT, a));
    lab_text(hd, 1, "m", x + in + lab_text_w(hd, 1, buf, 36) + 6, y + 48, 16, Fade(LAB_TEXT, a));
    lab_text_r(hd, 0, "ALTITUDE", x + w - in, y + 52, 10.5f, Fade(LAB_DIM, a));
    lab_rect(x + in, y + 76, bw, 1, Fade(LAB_DIM, 0.35f * a));
    snprintf(buf, sizeof buf, "%+.1f m/s", s->v[2]); lab_kv(hd, x + in, y + 86, bw, "VERTICAL SPEED", buf, LAB_TEXT, a);
    snprintf(buf, sizeof buf, "%.1f m/s", hspd);     lab_kv(hd, x + in, y + 106, bw, "HORIZONTAL SPEED", buf, LAB_TEXT, a);
    snprintf(buf, sizeof buf, "%.1f m", dxy);        lab_kv(hd, x + in, y + 126, bw, "RANGE TO THE PAD", buf, LAB_TEXT, a);
    snprintf(buf, sizeof buf, "%.1f°", tilt);        lab_kv(hd, x + in, y + 146, bw, "TILT", buf, tilt > 20 ? LAB_FAIL : LAB_TEXT, a);
    snprintf(buf, sizeof buf, "%.0f kg", s->m0 - s->mass); lab_kv(hd, x + in, y + 166, bw, "PROPELLANT USED", buf, LAB_TEXT, a);
    snprintf(buf, sizeof buf, "%.0f %%", 100 * s->throttle); lab_kv(hd, x + in, y + 186, bw, "MAIN ENGINE", buf, LAB_TEXT, a);
    lab_rect(x + in, y + 205, bw, 2.5f, Fade(LAB_DIM, 0.22f * a));
    lab_rect(x + in, y + 205, bw * plhd_clampf(s->throttle, 0, 1), 2.5f, Fade(LAB_POLICY, a));

    // The adversary and what it does: the five channels of the disturbance.
    if (s->has_ext) {
        float dy = y + 226, sev = hd->lab_sev > 0 ? hd->lab_sev : 1.0f;
        float fn = sqrtf(s->ext_force[0]*s->ext_force[0] + s->ext_force[1]*s->ext_force[1] + s->ext_force[2]*s->ext_force[2]);
        float tn = sqrtf(s->ext_torque[0]*s->ext_torque[0] + s->ext_torque[1]*s->ext_torque[1] + s->ext_torque[2]*s->ext_torque[2]);
        lab_panel(x, dy, w, 218, LAB_ADV, a);
        lab_text(hd, 0, "ADVERSARY", x + in, dy + 12, 10.5f, Fade(LAB_DIM, a));
        if (hd->label_source) lab_text_r(hd, 1, hd->label_source, x + w - in, dy + 10, 13.5f, Fade(LAB_ADV, a));
        snprintf(buf, sizeof buf, "%.0f N", fn);    lab_meter(hd, x + in, dy + 34, bw, "FORCE", buf, fn / (hd->lab_bound * sev), LAB_ADV, a);
        snprintf(buf, sizeof buf, "%.0f N m", tn);  lab_meter(hd, x + in, dy + 62, bw, "TORQUE", buf, tn / (hd->lab_bound * sev), LAB_ADV2, a);
        snprintf(buf, sizeof buf, "%.1f %%", 100 * (1 - s->main_health)); lab_meter(hd, x + in, dy + 90, bw, "THRUST LOSS", buf, (1 - s->main_health) / (0.2f * sev), LAB_ADV, a);
        snprintf(buf, sizeof buf, "%.1f°", s->misalign_deg); lab_meter(hd, x + in, dy + 118, bw, "MISALIGNMENT", buf, s->misalign_deg / (5.0f * sev), LAB_ADV, a);
        int nfail = 0; for (int i = 0; i < PL_NUM_RCS; i++) nfail += s->rcs_failed[i] != 0;
        lab_text(hd, 0, "THRUSTERS", x + in, dy + 156, 10.5f, Fade(LAB_DIM, a));
        snprintf(buf, sizeof buf, "%d OF %d OFF", nfail, PL_NUM_RCS);
        lab_text(hd, 1, buf, x + in, dy + 172, 13.5f, Fade(nfail ? LAB_FAIL : LAB_TEXT, a));
        if (hd->lab_sev > 0) { snprintf(buf, sizeof buf, "SEVERITY %.2f", hd->lab_sev); lab_text(hd, 0, buf, x + in, dy + 194, 10.5f, Fade(LAB_DIM, a)); }
        lab_thrusters(s, geom, x + w - in - 42, dy + 178, 15, a);
    }

    // Success limits (top right).
    float rw = 256, rx = W - 28 - rw, ry = 58;
    lab_panel(rx, ry, rw, 100, LAB_DIM, a);
    lab_text(hd, 0, "SUCCESS LIMITS", rx + in, ry + 12, 10.5f, Fade(LAB_DIM, a));
    struct { const char* n; float v, tol; const char* u; } crit[3] = {
        {"RANGE", dxy, s->success_xy_tol, "m"}, {"ALTITUDE", fabsf(s->r[2]), s->success_z_tol, "m"}, {"SPEED", spd, s->success_speed_tol, "m/s"}};
    for (int i = 0; i < 3; i++) {
        float yy = ry + 36 + i * 20; int ok = crit[i].v <= crit[i].tol;
        Vector2 dot = {(rx + in + 4) * lab_k, (yy + 7.5f) * lab_k};
        if (ok) DrawCircleV(dot, 3.8f * lab_k, Fade(LAB_POLICY, a)); else DrawRing(dot, 2.6f * lab_k, 3.8f * lab_k, 0, 360, 24, Fade(LAB_DIM, 0.7f * a));
        lab_text(hd, 0, crit[i].n, rx + in + 16, yy + 2, 10.5f, Fade(ok ? LAB_TEXT : LAB_DIM, a));
        snprintf(buf, sizeof buf, "%.1f / %.1f %s", crit[i].v, crit[i].tol, crit[i].u);
        lab_text_r(hd, 1, buf, rx + rw - in, yy, 13.5f, Fade(ok ? LAB_POLICY : LAB_TEXT, (ok ? 1.0f : 0.7f) * a));
    }

    // View from above (bottom right).
    float mr = 72, mcx = W - 28 - mr - 14, mcy = H - 40 - mr - 14;
    lab_panel(mcx - mr - 14, mcy - mr - 14, 2 * mr + 28, 2 * mr + 28, LAB_DIM, a);
    float extent = fmaxf(60.0f, dxy * 1.35f); extent = powf(10.0f, ceilf(log10f(extent) * 4) / 4);
    float k = mr / extent; Vector2 mc = {mcx * lab_k, mcy * lab_k};
    DrawRing(mc, (mr - 1) * lab_k, mr * lab_k, 0, 360, 96, Fade(LAB_DIM, 0.6f * a));
    lab_line(mcx - mr, mcy, mcx + mr, mcy, 1, Fade(LAB_DIM, 0.3f * a));
    lab_line(mcx, mcy - mr, mcx, mcy + mr, 1, Fade(LAB_DIM, 0.3f * a));
    float pr = fmaxf(2.5f, s->success_xy_tol * k);
    DrawRing(mc, (pr - 1.4f) * lab_k, pr * lab_k, 0, 360, 64, Fade(LAB_POLICY, a));
    if (hd->trail_len > 1) {
        int start = (hd->trail_len < PLHD_TRAIL) ? 0 : (hd->trail_idx % PLHD_TRAIL);
        for (int i = 1; i < hd->trail_len; i++) {
            Vector3 p0 = hd->trail[(start + i - 1) % PLHD_TRAIL], p1 = hd->trail[(start + i) % PLHD_TRAIL];
            Vector2 pa = {(mcx + p0.x * k) * lab_k, (mcy - p0.y * k) * lab_k}, pb = {(mcx + p1.x * k) * lab_k, (mcy - p1.y * k) * lab_k};
            if (Vector2Distance(pa, mc) < mr * lab_k && Vector2Distance(pb, mc) < mr * lab_k) DrawLineEx(pa, pb, 1.4f * lab_k, Fade(LAB_POLICY, 0.8f * a));
        }
    }
    Vector2 lp = {(mcx + s->r[0] * k) * lab_k, (mcy - s->r[1] * k) * lab_k};
    if (Vector2Distance(lp, mc) < mr * lab_k) DrawCircleV(lp, 3.4f * lab_k, Fade(LAB_TEXT, a));
    lab_text(hd, 0, "FROM ABOVE", mcx - mr - 4, mcy - mr - 9, 9.5f, Fade(LAB_DIM, a));
    snprintf(buf, sizeof buf, "± %.0f m", extent);
    lab_text_r(hd, 0, buf, mcx + mr + 4, mcy + mr - 1, 9.5f, Fade(LAB_DIM, a));

    // Outcome.
    if (hd->outcome && s->t >= hd->outcome_t) {
        const char* msg = hd->outcome > 0 ? "TOUCHDOWN" : "FAILED";
        Color oc = hd->outcome > 0 ? LAB_POLICY : LAB_FAIL;
        float mw = lab_text_w(hd, 1, msg, 24) + 48;
        lab_rect((W - mw) / 2, 54, mw, 44, Fade(LAB_PANEL, 0.80f * a));
        lab_rect((W - mw) / 2, 95, mw, 3, Fade(oc, a));
        lab_text(hd, 1, msg, (W - mw) / 2 + 24, 63, 24, Fade(oc, a));
    }
}

#endif // PL_RENDER_LAB_H
