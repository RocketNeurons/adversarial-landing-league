// pl_render_hd.h — realistic renderer for planetary_landing_6dof
//
// Render-only. Nothing here reads or writes simulation state other than
// copying the current pose for drawing, and it never touches env->rng, so
// training, evaluation and determinism are unaffected.
//
// Included from planetary_landing_6dof.h after the legacy renderer. Select at
// runtime: key H toggles HD/legacy; PL_RENDER=legacy starts in legacy mode.
// Optional env vars: PL_RENDER_SS (supersampling, default 1.5),
// PL_RENDER_W / PL_RENDER_H (window size, default 1280x720).
//
// What it draws
//   * Lunar terrain: curved, kilometre-scale relief with baked sun shadows,
//     plus per-pixel procedural craters (with analytic rim shadows), regolith
//     albedo and a Lommel-Seeliger regolith BRDF. Flat (z = 0) near the pad so
//     the visuals match the flat contact plane used by the physics.
//   * Lander: LM-style descent stage (gold MLI foil), equipment deck, RCS
//     quads at the four real thruster corners, gimballed bell nozzle and
//     tripod legs ending at the physical foot points. PBR shading, shadow map.
//   * Main-engine plume (faint, vacuum-like), RCS puffs pointing opposite the
//     thrust direction, engine light on the ground and regolith dust sheets.
//   * Star field, low sun, HDR + bloom + ACES tone mapping, telemetry HUD.
//   * Sub-step pose interpolation so the window runs at ~60 fps while the
//     simulation advances at 10 Hz.

#ifndef PL_RENDER_HD_H
#define PL_RENDER_HD_H

#include <stdint.h>

// ── Draw state (decoupled from the env so replays can feed it too) ──────────

typedef struct {
    float r[3], v[3], quat[4], omega[3];
    float mass, m0, throttle;          // throttle in [0,1]
    float gimbal_pitch_deg, gimbal_yaw_deg;
    int rcs_on[PL_NUM_RCS];
    int contact[PL_NUM_LEGS];
    int step, nsteps;
    float dt, t;
    float episode_return;
    float vref[3];
    float success_xy_tol, success_z_tol, success_speed_tol;
    float main_health, rcs_health;     // 1 = nominal (shown only if < 1)
    int has_health;
    // Applied external disturbance (adversary): world-frame force (N), body-frame torque (N m),
    // main-engine misalignment (deg). has_ext = 0 when the env has no adversary.
    float ext_force[3], ext_torque[3], misalign_deg;
    int has_ext;
    int rcs_failed[PL_NUM_RCS];        // thrusters switched off by an outage
} PLDrawState;

#define PLHD_MAX_DUST 6000
#define PLHD_STARS 2600
#define PLHD_TRAIL 4096

typedef struct { float p[3], v[3], life, max_life, size, shade; } PLDust;

typedef struct {
    int w, h, ss;                      // window size; ss = supersample *100
    int rt_w, rt_h;
    RenderTexture2D scene, bloom_a, bloom_b;
    unsigned int shadow_fbo, shadow_tex; int shadow_size;
    Shader lit, terrain, plume, sprite, depth, bright, blur, composite;
    // uniform locations
    int lit_sun, lit_suncol, lit_view, lit_mat, lit_emit, lit_lvp, lit_smap, lit_texel, lit_bounce, lit_elpos, lit_elcol;
    int ter_sun, ter_suncol, ter_view, ter_lvp, ter_smap, ter_texel, ter_elpos, ter_elcol, ter_marker, ter_time;
    int pl_view, pl_int, pl_time, pl_core, pl_tail;
    int sp_gain;
    int br_thresh, bl_dir, cp_bloom, cp_exposure, cp_time, cp_res;
    // geometry
    Mesh terrain_bands[3]; int n_terrain;
    Mesh m_gold, m_silver, m_white, m_dark, m_strut, m_pad, m_nozzle, m_rcs, m_plume, m_glass, m_kapton;
    Material mat;
    Texture2D dot;
    Font font, font_mono, font_bold; int has_fonts;
    float star_dir[PLHD_STARS][3], star_mag[PLHD_STARS], star_tint[PLHD_STARS][3];
    PLDust dust[PLHD_MAX_DUST]; int n_dust;
    unsigned int rng;
    Vector3 trail[PLHD_TRAIL]; int trail_len, trail_idx;
    // interpolation
    PLDrawState prev, cur; int have_prev;
    float time;                        // wall-ish render time for flicker
    int last_step;
    int show_hud, show_diag, show_marker, enabled, show_pert;
    // Disturbance glyph scales (m per N, m per N m) and the compact "pane" HUD used for films.
    float pert_m_per_N, pert_m_per_Nm;
    int pane_mode; int outcome; float outcome_t;   // outcome: 0 none, 1 landed, -1 failed
    int show_path;                                  // glowing flown-trajectory ribbon
    int hide_help;                                  // no key-help line (offline videos)
    int prev_contact[PL_NUM_LEGS];
    Vector3 cam_target_smooth; int cam_init;
    float sun_az, sun_el; Vector3 sun_dir;
    // Laboratory style (pl_render_lab.h). style: 0 Moon, 1 laboratory. A frame with 0 < fade < 1
    // shows style and style_to blended.
    int style, style_to, hud_lab; float fade;
    Shader floor; int fl_sun, fl_view, fl_lvp, fl_smap, fl_texel, fl_marker, fl_elpos, fl_elcol;
    int lit_sky, cp_flat;
    Mesh m_floor, m_proxy; Font font_h, font_l; Vector3 lab_sun;
    RenderTexture2D mix_a, mix_b;
    float cone_z, cone_r;                           // the cone the flights start in
    float lab_bound, lab_sev, lab_speed;            // disturbance bound (N, N m), severity, playback speed
    float overview;                                 // 1: display of all flights, 0: of one flight
    const float* swarm; int swarm_n, swarm_T, swarm_hero; float swarm_t;   // the other flights of the batch
    int n_fly, n_land, n_fail;
    const char* label_policy; const char* label_source;
} PLHD;

// ── Small helpers ───────────────────────────────────────────────────────────

static inline float plhd_frand(unsigned int* s) {
    *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5;
    return (float)(*s & 0xFFFFFF) / (float)0x1000000;
}
static inline float plhd_clampf(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
static inline float plhd_smooth(float a, float b, float x) {
    float t = plhd_clampf((x - a) / (b - a), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t);
}
static inline Vector3 plhd_v3(const float* p) { return (Vector3){p[0], p[1], p[2]}; }

// Hash / value noise used by the CPU terrain (heights + baked shadows).
static inline float plhd_hash2(int x, int y, int seed) {
    uint32_t h = (uint32_t)(x * 374761393 + y * 668265263 + seed * 2246822519u);
    h = (h ^ (h >> 13)) * 1274126177u; h ^= h >> 16;
    return (float)(h & 0xFFFFFF) / (float)0x1000000;
}
static float plhd_vnoise(float x, float y, int seed) {
    int xi = (int)floorf(x), yi = (int)floorf(y);
    float fx = x - xi, fy = y - yi;
    float ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy);
    float a = plhd_hash2(xi, yi, seed), b = plhd_hash2(xi + 1, yi, seed);
    float c = plhd_hash2(xi, yi + 1, seed), d = plhd_hash2(xi + 1, yi + 1, seed);
    return (a + (b - a) * ux) + (c - a) * uy * (1 - ux) + (d - b) * ux * uy;
}
static float plhd_fbm(float x, float y, int oct, int seed) {
    float s = 0, a = 0.5f, f = 1;
    for (int i = 0; i < oct; i++) { s += a * (plhd_vnoise(x * f, y * f, seed + i * 17) * 2 - 1); f *= 2.03f; a *= 0.5f; }
    return s;
}
// Large craters for the CPU heightfield (kilometre-scale landscape).
static float plhd_crater_field(float x, float y, float S, float prob, int seed) {
    int cx = (int)floorf(x / S), cy = (int)floorf(y / S);
    float h = 0;
    for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
        int gx = cx + i, gy = cy + j;
        if (plhd_hash2(gx, gy, seed) > prob) continue;
        float ox = (gx + 0.2f + 0.6f * plhd_hash2(gx, gy, seed + 1)) * S;
        float oy = (gy + 0.2f + 0.6f * plhd_hash2(gx, gy, seed + 2)) * S;
        float rr = S * (0.10f + 0.32f * powf(plhd_hash2(gx, gy, seed + 3), 2.0f));
        float depth = rr * (0.12f + 0.16f * plhd_hash2(gx, gy, seed + 4));
        float rim = depth * 0.22f;
        float d = sqrtf((x - ox) * (x - ox) + (y - oy) * (y - oy)) / rr;
        if (d < 1) h += depth * (d * d - 1) + rim;
        else h += rim * expf(-(d - 1) * 2.6f);
    }
    return h;
}
#define PLHD_MOON_R 1737400.0f
static float plhd_height(float x, float y) {
    float r = sqrtf(x * x + y * y);
    float m = plhd_smooth(230.0f, 750.0f, r);         // flat contact area around the pad
    float h = 0;
    if (m > 0) {
        h += 38.0f * plhd_fbm(x / 2600.0f, y / 2600.0f, 5, 11);
        h += 9.0f * plhd_fbm(x / 520.0f, y / 520.0f, 3, 23);
        h += plhd_crater_field(x, y, 1400.0f, 0.55f, 101);
        h += plhd_crater_field(x, y, 420.0f, 0.45f, 202);
        h += plhd_crater_field(x, y, 130.0f, 0.40f, 303);
        h *= m;
        float mm = plhd_smooth(2500.0f, 9000.0f, r);
        if (mm > 0) h += mm * (260.0f * fmaxf(plhd_fbm(x / 7000.0f, y / 7000.0f, 5, 41) + 0.15f, 0.0f) + 60.0f * plhd_fbm(x / 1800.0f, y / 1800.0f, 3, 57));
    }
    return h - r * r / (2.0f * PLHD_MOON_R);           // lunar curvature: close horizon
}

// ── Mesh builder (non-indexed triangles) ────────────────────────────────────

typedef struct { float* v; float* n; float* t; unsigned char* c; int count, cap; } PLMB;

static void plmb_push(PLMB* b, Vector3 p, Vector3 n, float u, float w) {
    if (b->count == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 1024;
        b->v = realloc(b->v, b->cap * 3 * sizeof(float));
        b->n = realloc(b->n, b->cap * 3 * sizeof(float));
        b->t = realloc(b->t, b->cap * 2 * sizeof(float));
    }
    int i = b->count++;
    b->v[3*i] = p.x; b->v[3*i+1] = p.y; b->v[3*i+2] = p.z;
    b->n[3*i] = n.x; b->n[3*i+1] = n.y; b->n[3*i+2] = n.z;
    b->t[2*i] = u; b->t[2*i+1] = w;
}
static void plmb_tri(PLMB* b, Vector3 a, Vector3 c, Vector3 d) {
    Vector3 n = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(c, a), Vector3Subtract(d, a)));
    plmb_push(b, a, n, 0, 0); plmb_push(b, c, n, 1, 0); plmb_push(b, d, n, 1, 1);
}
static void plmb_quad(PLMB* b, Vector3 a, Vector3 c, Vector3 d, Vector3 e) {  // CCW
    plmb_tri(b, a, c, d); plmb_tri(b, a, d, e);
}
static Mesh plmb_upload(PLMB* b) {
    Mesh m = {0};
    m.vertexCount = b->count; m.triangleCount = b->count / 3;
    m.vertices = b->v; m.normals = b->n; m.texcoords = b->t;
    if (b->c) m.colors = b->c;
    UploadMesh(&m, false);
    memset(b, 0, sizeof(*b));
    return m;
}
static void plmb_basis(Vector3 axis, Vector3* u, Vector3* w) {
    Vector3 ref = fabsf(axis.z) < 0.9f ? (Vector3){0, 0, 1} : (Vector3){1, 0, 0};
    *u = Vector3Normalize(Vector3CrossProduct(axis, ref));
    *w = Vector3CrossProduct(axis, *u);
}
// Frustum between a and b (smooth normals), optional caps.
static void plmb_tube(PLMB* b, Vector3 a, Vector3 c, float ra, float rc, int seg, int caps) {
    Vector3 ax = Vector3Subtract(c, a); float len = Vector3Length(ax);
    if (len < 1e-5f) return;
    ax = Vector3Scale(ax, 1.0f / len);
    Vector3 u, w; plmb_basis(ax, &u, &w);
    float slope = (ra - rc) / len;
    for (int i = 0; i < seg; i++) {
        float a0 = 2 * PI * i / seg, a1 = 2 * PI * (i + 1) / seg;
        Vector3 d0 = Vector3Add(Vector3Scale(u, cosf(a0)), Vector3Scale(w, sinf(a0)));
        Vector3 d1 = Vector3Add(Vector3Scale(u, cosf(a1)), Vector3Scale(w, sinf(a1)));
        Vector3 n0 = Vector3Normalize(Vector3Add(d0, Vector3Scale(ax, slope)));
        Vector3 n1 = Vector3Normalize(Vector3Add(d1, Vector3Scale(ax, slope)));
        Vector3 p00 = Vector3Add(a, Vector3Scale(d0, ra)), p01 = Vector3Add(a, Vector3Scale(d1, ra));
        Vector3 p10 = Vector3Add(c, Vector3Scale(d0, rc)), p11 = Vector3Add(c, Vector3Scale(d1, rc));
        float u0 = (float)i / seg, u1 = (float)(i + 1) / seg;
        plmb_push(b, p00, n0, u0, 0); plmb_push(b, p01, n1, u1, 0); plmb_push(b, p11, n1, u1, 1);
        plmb_push(b, p00, n0, u0, 0); plmb_push(b, p11, n1, u1, 1); plmb_push(b, p10, n0, u0, 1);
        if (caps) {
            Vector3 na = Vector3Negate(ax);
            plmb_push(b, a, na, .5f, .5f); plmb_push(b, p01, na, 0, 0); plmb_push(b, p00, na, 0, 0);
            plmb_push(b, c, ax, .5f, .5f); plmb_push(b, p10, ax, 0, 0); plmb_push(b, p11, ax, 0, 0);
        }
    }
}
// Surface of revolution about local z. prof: pairs (radius, z); uv.y = profile param.
static void plmb_lathe(PLMB* b, const float* prof, int np, int seg, int inner) {
    for (int i = 0; i < seg; i++) {
        float a0 = 2 * PI * i / seg, a1 = 2 * PI * (i + 1) / seg;
        for (int k = 0; k + 1 < np; k++) {
            float r0 = prof[2*k], z0 = prof[2*k+1], r1 = prof[2*k+2], z1 = prof[2*k+3];
            float dz = z1 - z0, dr = r1 - r0, L = sqrtf(dz*dz + dr*dr) + 1e-6f;
            float nr = dz / L, nz = -dr / L;           // outward normal in (r,z)
            if (inner) { nr = -nr; nz = -nz; }
            Vector3 p00 = {r0*cosf(a0), r0*sinf(a0), z0}, p01 = {r0*cosf(a1), r0*sinf(a1), z0};
            Vector3 p10 = {r1*cosf(a0), r1*sinf(a0), z1}, p11 = {r1*cosf(a1), r1*sinf(a1), z1};
            Vector3 n0 = {nr*cosf(a0), nr*sinf(a0), nz}, n1 = {nr*cosf(a1), nr*sinf(a1), nz};
            float v0 = (float)k / (np - 1), v1 = (float)(k + 1) / (np - 1);
            float u0 = (float)i / seg, u1 = (float)(i + 1) / seg;
            if (!inner) {
                plmb_push(b, p00, n0, u0, v0); plmb_push(b, p11, n1, u1, v1); plmb_push(b, p01, n1, u1, v0);
                plmb_push(b, p00, n0, u0, v0); plmb_push(b, p10, n0, u0, v1); plmb_push(b, p11, n1, u1, v1);
            } else {
                plmb_push(b, p00, n0, u0, v0); plmb_push(b, p01, n1, u1, v0); plmb_push(b, p11, n1, u1, v1);
                plmb_push(b, p00, n0, u0, v0); plmb_push(b, p11, n1, u1, v1); plmb_push(b, p10, n0, u0, v1);
            }
        }
    }
}
// Axis-aligned box.
static void plmb_box(PLMB* b, Vector3 c, Vector3 e) {
    float x0 = c.x - e.x, x1 = c.x + e.x, y0 = c.y - e.y, y1 = c.y + e.y, z0 = c.z - e.z, z1 = c.z + e.z;
    plmb_quad(b, (Vector3){x1,y0,z0}, (Vector3){x1,y1,z0}, (Vector3){x1,y1,z1}, (Vector3){x1,y0,z1});
    plmb_quad(b, (Vector3){x0,y1,z0}, (Vector3){x0,y0,z0}, (Vector3){x0,y0,z1}, (Vector3){x0,y1,z1});
    plmb_quad(b, (Vector3){x1,y1,z0}, (Vector3){x0,y1,z0}, (Vector3){x0,y1,z1}, (Vector3){x1,y1,z1});
    plmb_quad(b, (Vector3){x0,y0,z0}, (Vector3){x1,y0,z0}, (Vector3){x1,y0,z1}, (Vector3){x0,y0,z1});
    plmb_quad(b, (Vector3){x0,y0,z1}, (Vector3){x1,y0,z1}, (Vector3){x1,y1,z1}, (Vector3){x0,y1,z1});
    plmb_quad(b, (Vector3){x0,y1,z0}, (Vector3){x1,y1,z0}, (Vector3){x1,y0,z0}, (Vector3){x0,y0,z0});
}
// Octagonal prism (half-width hw, chamfer ch) between z0 and z1. Sides into b_side, caps into b_cap.
static void plmb_octa2(PLMB* bs, PLMB* bs_alt, PLMB* bc_top, PLMB* bc_bot, float hw, float ch, float z0, float z1) {
    Vector2 p[8] = {{hw, -hw+ch}, {hw, hw-ch}, {hw-ch, hw}, {-hw+ch, hw}, {-hw, hw-ch}, {-hw, -hw+ch}, {-hw+ch, -hw}, {hw-ch, -hw}};
    for (int i = 0; i < 8; i++) {
        Vector2 a = p[i], c = p[(i+1)%8];
        plmb_quad((bs_alt && (i % 2)) ? bs_alt : bs, (Vector3){a.x,a.y,z0}, (Vector3){c.x,c.y,z0}, (Vector3){c.x,c.y,z1}, (Vector3){a.x,a.y,z1});
        if (bc_top) plmb_tri(bc_top, (Vector3){0,0,z1}, (Vector3){a.x,a.y,z1}, (Vector3){c.x,c.y,z1});
        if (bc_bot) plmb_tri(bc_bot, (Vector3){0,0,z0}, (Vector3){c.x,c.y,z0}, (Vector3){a.x,a.y,z0});
    }
}
static void plmb_octa(PLMB* bs, PLMB* bc_top, PLMB* bc_bot, float hw, float ch, float z0, float z1) {
    plmb_octa2(bs, NULL, bc_top, bc_bot, hw, ch, z0, z1);
}

// ── Shaders ─────────────────────────────────────────────────────────────────

#define PLHD_GLSL(...) "#version 330\n" #__VA_ARGS__

static const char* PLHD_VS = PLHD_GLSL(
in vec3 vertexPosition; in vec2 vertexTexCoord; in vec3 vertexNormal; in vec4 vertexColor;
uniform mat4 mvp; uniform mat4 matModel; uniform mat4 matNormal;
out vec3 fragPos; out vec3 fragNormal; out vec2 fragUV; out vec3 objPos; out vec4 fragColor;
void main() {
    vec4 wp = matModel * vec4(vertexPosition, 1.0);
    fragPos = wp.xyz; fragNormal = normalize(mat3(matNormal) * vertexNormal);
    fragUV = vertexTexCoord; objPos = vertexPosition; fragColor = vertexColor;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
);

static const char* PLHD_DEPTH_FS = PLHD_GLSL(
out vec4 finalColor; void main() { finalColor = vec4(1.0); }
);

// Shared GLSL helpers (noise + shadow lookup), pasted into the lit shaders.
#define PLHD_GLSL_COMMON \
"float h12(vec2 p){ vec3 q=fract(vec3(p.xyx)*0.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }\n" \
"float h13(vec3 p){ p=fract(p*0.1031); p+=dot(p,p.zyx+31.32); return fract((p.x+p.y)*p.z); }\n" \
"float vn2(vec2 p){ vec2 i=floor(p), f=fract(p); vec2 u=f*f*(3.0-2.0*f);\n" \
"  return mix(mix(h12(i),h12(i+vec2(1,0)),u.x), mix(h12(i+vec2(0,1)),h12(i+vec2(1,1)),u.x), u.y); }\n" \
"float vn3(vec3 p){ vec3 i=floor(p), f=fract(p); vec3 u=f*f*(3.0-2.0*f);\n" \
"  float a=mix(mix(h13(i),h13(i+vec3(1,0,0)),u.x),mix(h13(i+vec3(0,1,0)),h13(i+vec3(1,1,0)),u.x),u.y);\n" \
"  float b=mix(mix(h13(i+vec3(0,0,1)),h13(i+vec3(1,0,1)),u.x),mix(h13(i+vec3(0,1,1)),h13(i+vec3(1,1,1)),u.x),u.y);\n" \
"  return mix(a,b,u.z); }\n" \
"uniform sampler2D shadowMap; uniform mat4 lightVP; uniform float shadowTexel;\n" \
"float shadowAt(vec3 wp, vec3 n, vec3 L){\n" \
"  vec4 lp = lightVP*vec4(wp + n*0.04, 1.0); vec3 pc = lp.xyz/lp.w*0.5+0.5;\n" \
"  if(pc.x<0.0||pc.x>1.0||pc.y<0.0||pc.y>1.0||pc.z>1.0) return 1.0;\n" \
"  float bias = 0.0006 + 0.0012*(1.0-clamp(dot(n,L),0.0,1.0)); float s=0.0;\n" \
"  for(int y=-2;y<=2;y++) for(int x=-2;x<=2;x++){ float d=texture(shadowMap, pc.xy+vec2(x,y)*shadowTexel).r; s += (pc.z-bias > d) ? 0.0 : 1.0; }\n" \
"  return s/25.0; }\n"

static const char* PLHD_LIT_FS =
"#version 330\n"
"in vec3 fragPos; in vec3 fragNormal; in vec2 fragUV; in vec3 objPos; in vec4 fragColor;\n"
"out vec4 finalColor;\n"
"uniform vec4 colDiffuse; uniform vec3 sunDir; uniform vec3 sunColor; uniform vec3 viewPos;\n"
"uniform vec4 matParams;   // metallic, roughness, crinkle, emissive\n"
"uniform vec3 emissiveColor; uniform vec3 groundBounce; uniform vec3 engineLightPos; uniform vec3 engineLightColor;\n"
"uniform vec3 skyAmbient;\n"
PLHD_GLSL_COMMON
"vec3 crinkle(vec3 p){ float e=0.02; float c=vn3(p);\n"
"  return vec3(vn3(p+vec3(e,0,0))-c, vn3(p+vec3(0,e,0))-c, vn3(p+vec3(0,0,e))-c)/e; }\n"
"void main(){\n"
"  vec3 base = pow(colDiffuse.rgb, vec3(2.2)); float metal = matParams.x, rough = clamp(matParams.y,0.05,1.0);\n"
"  vec3 N = normalize(fragNormal); if(!gl_FrontFacing) N = -N;\n"
"  if(matParams.z > 0.0){\n"
"    vec3 g = crinkle(objPos*3.3)*0.7 + crinkle(objPos*9.0)*0.3;\n"
"    g -= dot(g,N)*N; N = normalize(N + matParams.z*g*0.35);\n"
"    float blot = vn3(objPos*3.1); base *= 0.82 + 0.3*blot;\n"
"  }\n"
"  vec3 V = normalize(viewPos - fragPos); vec3 L = normalize(sunDir); vec3 H = normalize(L+V);\n"
"  float NdL = max(dot(N,L),0.0), NdV = max(dot(N,V),1e-3), NdH = max(dot(N,H),0.0);\n"
"  float a = rough*rough; float a2=a*a; float dd = NdH*NdH*(a2-1.0)+1.0; float D = a2/(3.14159*dd*dd);\n"
"  float k = (rough+1.0)*(rough+1.0)/8.0; float G = NdL/(NdL*(1.0-k)+k) * NdV/(NdV*(1.0-k)+k);\n"
"  vec3 F0 = mix(vec3(0.04), base, metal); vec3 F = F0 + (1.0-F0)*pow(1.0-max(dot(H,V),0.0),5.0);\n"
"  vec3 spec = D*G*F/(4.0*NdL*NdV+1e-4);\n"
"  vec3 kd = (1.0-F)*(1.0-metal);\n"
"  float sh = shadowAt(fragPos, N, L);\n"
"  vec3 col = (kd*base/3.14159 + spec) * sunColor * NdL * sh;\n"
"  float up = N.z*0.5+0.5; vec3 amb = mix(groundBounce, skyAmbient, up);\n"
"  col += kd*base*amb;\n"
"  vec3 R = reflect(-V,N); vec3 env = R.z < 0.0 ? groundBounce*2.2 : skyAmbient*0.67;\n"
"  vec3 Fa = F0 + (1.0-F0)*pow(1.0-NdV,5.0)*(1.0-rough);\n"
"  col += env*Fa*(1.0-0.6*rough);\n"
"  vec3 el = engineLightPos - fragPos; float ed = length(el);\n"
"  col += kd*base*engineLightColor*max(dot(N,el/ed),0.0)/(1.0+ed*ed*0.08);\n"
"  col += matParams.w*emissiveColor*exp(-fragUV.y*3.0);\n"
"  finalColor = vec4(col, colDiffuse.a);\n"
"}\n";

// Terrain: procedural craters (normal detail + analytic rim shadows), regolith BRDF.
static const char* PLHD_TERRAIN_FS =
"#version 330\n"
"in vec3 fragPos; in vec3 fragNormal; in vec2 fragUV; in vec3 objPos; in vec4 fragColor;\n"
"out vec4 finalColor;\n"
"uniform vec3 sunDir; uniform vec3 sunColor; uniform vec3 viewPos;\n"
"uniform vec3 engineLightPos; uniform vec3 engineLightColor; uniform vec4 marker; uniform float time;\n"
PLHD_GLSL_COMMON
"// Crater field at scale S: returns height gradient (xy), albedo factor (z) and sun visibility (w).\n"
"vec4 craters(vec2 p, float S, float prob, float seed, vec2 sunH, float tanE, float fade){\n"
"  vec2 cell = floor(p/S); vec2 grad = vec2(0.0); float alb = 1.0; float vis = 1.0;\n"
"  for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++){\n"
"    vec2 g = cell+vec2(i,j);\n"
"    if(h12(g+seed) > prob) continue;\n"
"    vec2 c = (g + 0.2 + 0.6*vec2(h12(g+seed+1.7), h12(g+seed+4.3)))*S;\n"
"    float rnd = h12(g+seed+7.1);\n"
"    float R = S*(0.07+0.33*rnd*rnd*rnd);\n"
"    float fresh = h12(g+seed+9.9);\n"
"    float depth = R*(0.035+0.26*fresh*fresh*fresh); float rim = depth*0.22;\n"
"    vec2 dv = p-c; float dist = length(dv); float x = dist/R;\n"
"    vec2 dir = dist > 1e-4 ? dv/dist : vec2(0.0);\n"
"    if(x < 1.0){\n"
"      grad += dir * (2.0*depth*x/R) * fade;\n"
"      float h = depth*(x*x-1.0)+rim;\n"
"      float b = dot(dv, sunH); float t = -b + sqrt(max(b*b - (dist*dist - R*R), 0.0));\n"
"      float lift = t*tanE + h - rim;\n"
"      vis *= mix(1.0, mix(0.08, 1.0, smoothstep(-0.04*R, 0.05*R, lift)), fade);\n"
"      alb *= mix(1.0, 0.92 + 0.12*fresh*x, fade);\n"
"    } else if(x < 4.0){\n"
"      float e = exp(-(x-1.0)*2.6);\n"
"      grad += dir * (-rim*2.6/R*e) * fade;\n"
"      float rays = 0.5+0.5*sin(atan(dv.y,dv.x)*float(9+int(rnd*9.0)) + rnd*20.0);\n"
"      alb *= 1.0 + fade*fresh*fresh*(0.45*exp(-(x-1.0)*1.4))*(0.6+0.4*rays);\n"
"    }\n"
"  }\n"
"  return vec4(grad, alb, vis);\n"
"}\n"
"void main(){\n"
"  vec2 p = fragPos.xy; vec3 L = normalize(sunDir);\n"
"  vec2 sunH = normalize(L.xy); float tanE = L.z/max(length(L.xy),1e-3);\n"
"  float fp = max(length(fwidth(p)), 1e-4);\n"
"  vec2 grad = vec2(0.0); float alb = 1.0; float vis = 1.0;\n"
"  float S[5] = float[5](61.0, 19.0, 5.7, 1.7, 0.6);\n"
"  float P[5] = float[5](0.22, 0.28, 0.34, 0.40, 0.45);\n"
"  for(int k=0;k<5;k++){\n"
"    float fade = 1.0 - smoothstep(S[k]*0.03, S[k]*0.18, fp);\n"
"    if(fade <= 0.0) continue;\n"
"    vec4 c = craters(p, S[k], P[k], float(k)*13.1, sunH, tanE, fade);\n"
"    grad += c.xy; alb *= c.z; vis *= c.w;\n"
"  }\n"
"  float fm = 1.0 - smoothstep(0.02, 0.25, fp);\n"
"  { float e2 = 0.5; float u0 = vn2(p*0.11); grad += 0.55*vec2(vn2(p*0.11+vec2(e2,0))-u0, vn2(p*0.11+vec2(0,e2))-u0)/e2*0.11*(1.0-smoothstep(1.0,8.0,fp)); }\n"
"  { float e3 = 0.2; float w0 = vn2(p*0.43); grad += 0.30*vec2(vn2(p*0.43+vec2(e3,0))-w0, vn2(p*0.43+vec2(0,e3))-w0)/e3*0.43*(1.0-smoothstep(0.3,2.5,fp)); }\n"
"  float e = 0.05; float n0 = vn2(p*2.3);\n"
"  grad += fm*0.35*vec2(vn2(p*2.3+vec2(e,0))-n0, vn2(p*2.3+vec2(0,e))-n0)/e*0.12;\n"
"  vec3 Ng = normalize(fragNormal);\n"
"  vec3 T = normalize(cross(vec3(0,1,0), Ng)); vec3 B = cross(Ng, T);\n"
"  vec3 N = normalize(Ng - T*grad.x - B*grad.y);\n"
"  float big = vn2(p/900.0)*0.6 + vn2(p/210.0)*0.3 + vn2(p/37.0)*0.1;\n"
"  float grain = mix(1.0, 0.86 + 0.28*vn2(p*6.0), 1.0 - smoothstep(0.01, 0.08, fp));\n"
"  float albedo = 0.105 * (0.72 + 0.6*big) * alb * (0.90 + 0.2*vn2(p*0.7)) * grain;\n"
"  vec3 V = normalize(viewPos - fragPos);\n"
"  float mu0 = max(dot(N,L),0.0), mu = max(dot(N,V),0.02);\n"
"  float phase = acos(clamp(dot(L,V),-1.0,1.0));\n"
"  float opp = 1.0 + 0.55*exp(-phase/0.08);\n"
"  float ls = 2.0*mu0/(mu0+mu);\n"
"  float brdf = albedo*(0.78*ls + 0.22*mu0)*opp;\n"
"  float sh = shadowAt(fragPos, Ng, L) * vis * fragColor.r;\n"
"  vec3 tint = vec3(1.0, 0.985, 0.96);\n"
"  vec3 col = tint*sunColor*brdf*sh;\n"
"  col += tint*albedo*vec3(0.0025, 0.0028, 0.0034);\n"
"  vec3 el = engineLightPos - fragPos; float ed2 = dot(el,el);\n"
"  col += albedo*engineLightColor*max(dot(N,normalize(el)),0.0)*2.2/(1.0+ed2*0.012);\n"
"  if(marker.w > 0.0){\n"
"    float r = length(p); float w = max(fp*1.2, 0.06);\n"
"    float ring = 1.0 - smoothstep(0.0, w, abs(r - marker.x));\n"
"    float ang = atan(p.y,p.x); float dash = step(0.5, fract(ang*24.0/6.28318));\n"
"    float inner = (1.0 - smoothstep(0.0, w, abs(r - marker.x*0.5)))*dash*0.6;\n"
"    float cross_ = (1.0-smoothstep(0.0,w,abs(p.x)))*step(r,2.2) + (1.0-smoothstep(0.0,w,abs(p.y)))*step(r,2.2);\n"
"    float fadeD = 1.0 - smoothstep(600.0, 2500.0, length(viewPos.xy - p) + viewPos.z*0.5);\n"
"    col += marker.w*fadeD*vec3(0.30,0.85,1.0)*0.06*(ring + inner + 0.8*cross_);\n"
"  }\n"
"  finalColor = vec4(col, 1.0);\n"
"}\n";

// Main/RCS plume: additive, soft, vacuum-faint.
static const char* PLHD_PLUME_FS =
"#version 330\n"
"in vec3 fragPos; in vec3 fragNormal; in vec2 fragUV; in vec3 objPos; in vec4 fragColor;\n"
"out vec4 finalColor;\n"
"uniform vec3 viewPos; uniform float intensity; uniform float time; uniform vec3 colCore; uniform vec3 colTail;\n"
"float h12(vec2 p){ vec3 q=fract(vec3(p.xyx)*0.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }\n"
"float vn2(vec2 p){ vec2 i=floor(p), f=fract(p); vec2 u=f*f*(3.0-2.0*f);\n"
"  return mix(mix(h12(i),h12(i+vec2(1,0)),u.x), mix(h12(i+vec2(0,1)),h12(i+vec2(1,1)),u.x), u.y); }\n"
"void main(){\n"
"  float ax = fragUV.y;\n"
"  float facing = abs(dot(normalize(fragNormal), normalize(viewPos-fragPos)));\n"
"  float body = pow(facing, 1.6);\n"
"  float flick = 0.80 + 0.35*vn2(vec2(fragUV.x*10.0, ax*7.0 - time*31.0));\n"
"  float d = body * exp(-ax*4.0) * flick * smoothstep(0.0, 0.04, ax);\n"
"  vec3 c = mix(colCore, colTail, smoothstep(0.0, 0.5, ax));\n"
"  finalColor = vec4(c*d*intensity, 1.0);\n"
"}\n";

static const char* PLHD_SPRITE_FS =
"#version 330\n"
"in vec2 fragTexCoord; in vec4 fragColor; out vec4 finalColor;\n"
"uniform sampler2D texture0; uniform vec4 colDiffuse; uniform float gain;\n"
"void main(){ vec4 t = texture(texture0, fragTexCoord)*colDiffuse*fragColor; finalColor = vec4(t.rgb*gain, t.a); }\n";

static const char* PLHD_BRIGHT_FS =
"#version 330\n"
"in vec2 fragTexCoord; out vec4 finalColor; uniform sampler2D texture0; uniform float threshold;\n"
"void main(){ vec3 c = texture(texture0, fragTexCoord).rgb; float l = max(max(c.r,c.g),c.b);\n"
"  finalColor = vec4(c*max(l-threshold,0.0)/max(l,1e-4), 1.0); }\n";

static const char* PLHD_BLUR_FS =
"#version 330\n"
"in vec2 fragTexCoord; out vec4 finalColor; uniform sampler2D texture0; uniform vec2 dir;\n"
"void main(){ float w[5] = float[5](0.2270270270, 0.1945945946, 0.1216216216, 0.0540540541, 0.0162162162);\n"
"  vec3 c = texture(texture0, fragTexCoord).rgb*w[0];\n"
"  for(int i=1;i<5;i++){ c += texture(texture0, fragTexCoord+dir*float(i)).rgb*w[i]; c += texture(texture0, fragTexCoord-dir*float(i)).rgb*w[i]; }\n"
"  finalColor = vec4(c, 1.0); }\n";

static const char* PLHD_COMPOSITE_FS =
"#version 330\n"
"in vec2 fragTexCoord; out vec4 finalColor;\n"
"uniform sampler2D texture0; uniform sampler2D bloomTex; uniform float exposure; uniform float time; uniform vec2 res;\n"
"uniform float flatTone;   // 1: keep the colors as drawn (laboratory style)\n"
"vec3 aces(vec3 x){ return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14), 0.0, 1.0); }\n"
"float h12(vec2 p){ vec3 q=fract(vec3(p.xyx)*0.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }\n"
"void main(){\n"
"  vec3 c = texture(texture0, fragTexCoord).rgb;\n"
"  vec3 b = texture(bloomTex, fragTexCoord).rgb;\n"
"  c = (c + b*0.55)*exposure;\n"
"  c = flatTone > 0.5 ? clamp(c, 0.0, 1.0) : aces(c);\n"
"  vec2 q = fragTexCoord - 0.5; c *= 1.0 - (flatTone > 0.5 ? 0.10 : 0.32)*dot(q,q)*1.6;\n"
"  c = pow(c, vec3(1.0/2.2));\n"
"  c += (h12(fragTexCoord*res + fract(time)*91.0) - 0.5)*0.012;\n"
"  finalColor = vec4(c, 1.0);\n"
"}\n";

// ── Render targets ──────────────────────────────────────────────────────────

static RenderTexture2D plhd_rt(int w, int h, int depth) {
    RenderTexture2D t = {0};
    t.id = rlLoadFramebuffer();
    rlEnableFramebuffer(t.id);
    t.texture.id = rlLoadTexture(NULL, w, h, PIXELFORMAT_UNCOMPRESSED_R16G16B16A16, 1);
    t.texture.width = w; t.texture.height = h; t.texture.mipmaps = 1;
    t.texture.format = PIXELFORMAT_UNCOMPRESSED_R16G16B16A16;
    rlFramebufferAttach(t.id, t.texture.id, RL_ATTACHMENT_COLOR_CHANNEL0, RL_ATTACHMENT_TEXTURE2D, 0);
    if (depth) {
        t.depth.id = rlLoadTextureDepth(w, h, true);
        t.depth.width = w; t.depth.height = h; t.depth.format = 19; t.depth.mipmaps = 1;
        rlFramebufferAttach(t.id, t.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_RENDERBUFFER, 0);
    }
    if (!rlFramebufferComplete(t.id)) TraceLog(LOG_WARNING, "PLHD: render target incomplete");
    rlDisableFramebuffer();
    SetTextureFilter(t.texture, TEXTURE_FILTER_BILINEAR);
    SetTextureWrap(t.texture, TEXTURE_WRAP_CLAMP);
    return t;
}
static void plhd_free_rt(RenderTexture2D* t) {
    if (!t->id) return;
    rlUnloadTexture(t->texture.id);
    if (t->depth.id) rlUnloadFramebuffer(t->id), rlUnloadTexture(t->depth.id); else rlUnloadFramebuffer(t->id);
    memset(t, 0, sizeof(*t));
}
static void plhd_make_targets(PLHD* hd) {
    plhd_free_rt(&hd->scene); plhd_free_rt(&hd->bloom_a); plhd_free_rt(&hd->bloom_b);
    hd->rt_w = hd->w * hd->ss / 100; hd->rt_h = hd->h * hd->ss / 100;
    hd->scene = plhd_rt(hd->rt_w, hd->rt_h, 1);
    hd->bloom_a = plhd_rt(hd->w / 4, hd->h / 4, 0);
    hd->bloom_b = plhd_rt(hd->w / 4, hd->h / 4, 0);
}

// ── Geometry ────────────────────────────────────────────────────────────────

static void plhd_build_terrain(PLHD* hd) {
    // Polar grid centred on the pad: fine near the landing area, coarse far away.
    const int SEG = 360;
    const float r0 = 0.0f, dr0 = 0.45f, growth = 1.038f, rmax = 34000.0f;
    float radii[400]; int nr = 0; float r = r0, dr = dr0;
    while (r < rmax && nr < 399) { radii[nr++] = r; r += dr; dr *= growth; }
    radii[nr++] = rmax;
    // Heights, normals and baked sun visibility on the grid.
    int nv = nr * SEG;
    float* H = malloc(nv * sizeof(float)); float* VIS = malloc(nv * sizeof(float));
    Vector3* NRM = malloc(nv * sizeof(Vector3));
    Vector3 L = hd->sun_dir; float lh = sqrtf(L.x*L.x + L.y*L.y); float tanE = L.z / lh;
    for (int i = 0; i < nr; i++) for (int s = 0; s < SEG; s++) {
        float a = 2 * PI * s / SEG; float x = radii[i] * cosf(a), y = radii[i] * sinf(a);
        int k = i * SEG + s;
        H[k] = plhd_height(x, y);
        float e = fmaxf(0.5f, (i + 1 < nr ? radii[i+1] - radii[i] : 50.0f));
        float hx = (plhd_height(x + e, y) - plhd_height(x - e, y)) / (2 * e);
        float hy = (plhd_height(x, y + e) - plhd_height(x, y - e)) / (2 * e);
        NRM[k] = Vector3Normalize((Vector3){-hx, -hy, 1});
        // March toward the sun over the heightfield (static sun -> bake once).
        float vis = 1.0f;
        if (radii[i] > 150.0f) {
            float t = e, h0 = H[k] + 0.3f;
            for (int st = 0; st < 90 && t < 9000.0f; st++) {
                float px = x + L.x / lh * t, py = y + L.y / lh * t;
                float d = plhd_height(px, py) - (h0 + t * tanE);
                if (d > 0) { vis = 0.0f; break; }
                vis = fminf(vis, 1.0f + d / (0.02f * t + 0.5f) * 0.0f);
                t *= 1.09f; t += 2.0f;
            }
        }
        VIS[k] = vis;
    }
    // Emit triangles in up to 3 bands (keeps per-mesh buffers reasonable).
    int bands = 3, per = (nr - 1 + bands - 1) / bands;
    hd->n_terrain = 0;
    for (int bnd = 0; bnd < bands; bnd++) {
        int i0 = bnd * per, i1 = (bnd + 1) * per; if (i1 > nr - 1) i1 = nr - 1;
        if (i0 >= i1) break;
        int tris = (i1 - i0) * SEG * 2; int nvtx = tris * 3;
        Mesh m = {0};
        m.vertexCount = nvtx; m.triangleCount = tris;
        m.vertices = MemAlloc(nvtx * 3 * sizeof(float));
        m.normals = MemAlloc(nvtx * 3 * sizeof(float));
        m.texcoords = MemAlloc(nvtx * 2 * sizeof(float));
        m.colors = MemAlloc(nvtx * 4);
        int o = 0;
        for (int i = i0; i < i1; i++) for (int s = 0; s < SEG; s++) {
            int s1 = (s + 1) % SEG;
            int q[6] = { i*SEG+s, (i+1)*SEG+s, (i+1)*SEG+s1, i*SEG+s, (i+1)*SEG+s1, i*SEG+s1 };
            int ring[6] = { i, i+1, i+1, i, i+1, i };
            int sg[6] = { s, s, s1, s, s1, s1 };
            for (int v = 0; v < 6; v++) {
                int k = q[v]; float a = 2 * PI * sg[v] / SEG; float rr = radii[ring[v]];
                m.vertices[3*o] = rr * cosf(a); m.vertices[3*o+1] = rr * sinf(a); m.vertices[3*o+2] = H[k];
                m.normals[3*o] = NRM[k].x; m.normals[3*o+1] = NRM[k].y; m.normals[3*o+2] = NRM[k].z;
                m.texcoords[2*o] = 0; m.texcoords[2*o+1] = 0;
                unsigned char vb = (unsigned char)(255.0f * VIS[k]);
                m.colors[4*o] = vb; m.colors[4*o+1] = vb; m.colors[4*o+2] = vb; m.colors[4*o+3] = 255;
                o++;
            }
        }
        UploadMesh(&m, false);
        hd->terrain_bands[hd->n_terrain++] = m;
    }
    free(H); free(VIS); free(NRM);
}

// Lander parts in the body frame. Physical references: cube [-h,h]^3 (h = side/2),
// RCS thrusters at rcs_pos (four top corners), feet at leg_foot.
static void plhd_build_lander(PLHD* hd, const PlanetaryLanding6DOF* env) {
    float h = 0.5f * env->side;
    PLMB gold = {0}, silver = {0}, white = {0}, dark = {0}, strut = {0}, pad = {0}, rcs = {0}, glass = {0}, kapton = {0};
    // Descent stage: octagonal prism, gold MLI on the sides, dark heat blanket underneath.
    float dz0 = -h, dz1 = -h + 0.62f * 2 * h;
    plmb_octa2(&gold, &kapton, &silver, &dark, 0.98f * h, 0.34f * h, dz0, dz1);
    // Equipment deck: smaller octagon, white/silver, with a dark band (radiator louvres).
    float uz0 = dz1, uz1 = h * 0.93f;
    plmb_octa(&white, &silver, NULL, 0.70f * h, 0.24f * h, uz0, uz1);
    plmb_octa(&dark, NULL, NULL, 0.705f * h, 0.24f * h, uz0 + 0.30f * h, uz0 + 0.42f * h);
    // Propellant tanks peeking out of two bays, star tracker, antenna mast + dish.
    for (int s = -1; s <= 1; s += 2) {
        plmb_tube(&silver, (Vector3){s * 0.55f * h, -0.98f * h, -0.45f * h}, (Vector3){s * 0.55f * h, -0.98f * h, 0.05f * h}, 0.32f * h, 0.32f * h, 20, 1);
    }
    plmb_box(&white, (Vector3){0.35f * h, 0.35f * h, uz1 + 0.06f}, (Vector3){0.18f, 0.12f, 0.06f});
    plmb_box(&glass, (Vector3){-0.40f * h, 0.69f * h, uz0 + 0.62f * h}, (Vector3){0.22f, 0.02f, 0.14f});
    plmb_tube(&strut, (Vector3){-0.25f * h, -0.25f * h, uz1}, (Vector3){-0.25f * h, -0.25f * h, uz1 + 0.55f}, 0.035f, 0.035f, 8, 0);
    {
        float dish[] = {0.02f, 0.0f, 0.18f, 0.05f, 0.34f, 0.16f, 0.42f, 0.27f};
        PLMB tmp = {0}; plmb_lathe(&tmp, dish, 4, 24, 0); plmb_lathe(&tmp, dish, 4, 24, 1);
        // tilt the dish and move it to the mast top
        Matrix M = MatrixMultiply(MatrixRotateX(0.9f), MatrixTranslate(-0.25f * h, -0.25f * h, uz1 + 0.55f));
        for (int i = 0; i < tmp.count; i++) {
            Vector3 p = Vector3Transform((Vector3){tmp.v[3*i], tmp.v[3*i+1], tmp.v[3*i+2]}, M);
            Vector3 n = Vector3Transform((Vector3){tmp.n[3*i], tmp.n[3*i+1], tmp.n[3*i+2]}, MatrixRotateX(0.9f));
            plmb_push(&white, p, n, tmp.t[2*i], tmp.t[2*i+1]);
        }
        free(tmp.v); free(tmp.n); free(tmp.t);
    }
    // RCS quads at the four physical thruster corners + outrigger struts.
    for (int c = 0; c < 4; c++) {
        Vector3 cp = plhd_v3(env->rcs_pos[c * 4]);
        Vector3 hub = {cp.x * 0.98f, cp.y * 0.98f, cp.z - 0.05f};
        plmb_box(&rcs, hub, (Vector3){0.17f, 0.17f, 0.17f});
        Vector3 anchor = {cp.x * 0.62f, cp.y * 0.62f, cp.z - 0.35f};
        plmb_tube(&strut, anchor, hub, 0.05f, 0.05f, 8, 0);
        plmb_tube(&strut, (Vector3){cp.x * 0.62f, cp.y * 0.62f, uz0 + 0.2f}, hub, 0.04f, 0.04f, 8, 0);
        for (int k = 0; k < 4; k++) {
            Vector3 d = plhd_v3(env->rcs_dir[c * 4 + k]);           // thrust direction
            Vector3 ex = Vector3Negate(d);                           // exhaust direction
            Vector3 b0 = Vector3Add(hub, Vector3Scale(ex, 0.16f));
            Vector3 b1 = Vector3Add(hub, Vector3Scale(ex, 0.36f));
            plmb_tube(&dark, b0, b1, 0.045f, 0.085f, 12, 0);
        }
    }
    // Legs: primary strut (with shock absorber), two secondaries, footpad at the physical foot.
    for (int i = 0; i < PL_NUM_LEGS; i++) {
        Vector3 foot = plhd_v3(env->leg_foot[i]);
        float sx = foot.x >= 0 ? 1.f : -1.f, sy = foot.y >= 0 ? 1.f : -1.f;
        Vector3 padc = {foot.x, foot.y, foot.z + 0.16f};
        Vector3 top = {sx * 0.80f * h, sy * 0.80f * h, dz1 - 0.15f};
        Vector3 mid = Vector3Lerp(top, padc, 0.58f);
        plmb_tube(&gold, top, mid, 0.13f, 0.13f, 14, 1);
        plmb_tube(&strut, mid, padc, 0.075f, 0.075f, 12, 0);
        Vector3 s1 = {sx * 0.98f * h, sy * 0.35f * h, dz0 + 0.1f};
        Vector3 s2 = {sx * 0.35f * h, sy * 0.98f * h, dz0 + 0.1f};
        Vector3 jn = Vector3Lerp(top, padc, 0.72f);
        plmb_tube(&strut, s1, jn, 0.06f, 0.06f, 10, 0);
        plmb_tube(&strut, s2, jn, 0.06f, 0.06f, 10, 0);
        plmb_tube(&strut, (Vector3){sx * 0.98f * h, sy * 0.0f, dz0 + 0.25f}, Vector3Lerp(top, padc, 0.35f), 0.03f, 0.03f, 6, 0);
        // Footpad dish (bottom touches the physical foot point).
        float prof[] = {0.0f, 0.0f, 0.36f, 0.0f, 0.52f, 0.06f, 0.58f, 0.17f, 0.56f, 0.20f, 0.10f, 0.22f};
        PLMB tmp = {0}; plmb_lathe(&tmp, prof, 6, 28, 0);
        for (int k = 0; k < tmp.count; k++)
            plmb_push(&pad, (Vector3){tmp.v[3*k] + foot.x, tmp.v[3*k+1] + foot.y, tmp.v[3*k+2] + foot.z},
                      (Vector3){tmp.n[3*k], tmp.n[3*k+1], tmp.n[3*k+2]}, tmp.t[2*k], tmp.t[2*k+1]);
        free(tmp.v); free(tmp.n); free(tmp.t);
    }
    // Main engine bell in the nozzle frame: throat at origin, exhaust along -z.
    PLMB noz = {0};
    {
        float prof[16]; int np = 8;
        for (int k = 0; k < np; k++) {
            float s = (float)k / (np - 1);
            prof[2*k] = 0.22f + 0.56f * powf(s, 0.65f);
            prof[2*k+1] = -1.25f * s;
        }
        plmb_lathe(&noz, prof, np, 32, 0);
        plmb_lathe(&noz, prof, np, 32, 1);
        plmb_tube(&noz, (Vector3){0, 0, 0.35f}, (Vector3){0, 0, 0.0f}, 0.30f, 0.22f, 20, 0);
    }
    // Plume template: unit cone, exit at origin, along -z, radius 1 at the end.
    PLMB pl = {0};
    {
        float prof[] = {0.30f, 0.0f, 0.55f, -0.25f, 0.78f, -0.55f, 1.0f, -1.0f};
        plmb_lathe(&pl, prof, 4, 32, 0);
    }
    hd->m_gold = plmb_upload(&gold); hd->m_silver = plmb_upload(&silver); hd->m_white = plmb_upload(&white);
    hd->m_dark = plmb_upload(&dark); hd->m_strut = plmb_upload(&strut); hd->m_pad = plmb_upload(&pad);
    hd->m_rcs = plmb_upload(&rcs); hd->m_glass = plmb_upload(&glass); hd->m_kapton = plmb_upload(&kapton);
    hd->m_nozzle = plmb_upload(&noz); hd->m_plume = plmb_upload(&pl);
}

static void plhd_build_stars(PLHD* hd) {
    unsigned int s = 0x9E3779B9u;
    for (int i = 0; i < PLHD_STARS; i++) {
        float z = plhd_frand(&s) * 2 - 1, a = plhd_frand(&s) * 2 * PI, q = sqrtf(1 - z * z);
        hd->star_dir[i][0] = q * cosf(a); hd->star_dir[i][1] = q * sinf(a); hd->star_dir[i][2] = z;
        float u = plhd_frand(&s); hd->star_mag[i] = 0.05f + 1.6f * powf(u, 9.0f);
        float t = plhd_frand(&s);
        hd->star_tint[i][0] = 0.85f + 0.15f * t; hd->star_tint[i][1] = 0.88f + 0.08f * (1 - fabsf(t - 0.5f)); hd->star_tint[i][2] = 1.0f - 0.18f * t;
    }
}

// ── Lifecycle ───────────────────────────────────────────────────────────────

static int plhd_getenv_int(const char* k, int def) {
    const char* v = getenv(k); return (v && *v) ? atoi(v) : def;
}
static Shader plhd_shader(const char* vs, const char* fs) {
    Shader s = LoadShaderFromMemory(vs, fs);
    if (!IsShaderValid(s) || s.id == rlGetShaderIdDefault()) TraceLog(LOG_WARNING, "PLHD: shader failed");
    return s;
}
static Font plhd_font(const char** paths, int size) {
    for (int i = 0; paths[i]; i++) if (FileExists(paths[i])) {
        int cps[100]; int n = 0;
        for (int c = 32; c < 127; c++) cps[n++] = c;
        cps[n++] = 0xB7; cps[n++] = 0xB1; cps[n++] = 0xB0; cps[n++] = 0x2212;
        Font f = LoadFontEx(paths[i], size, cps, n);
        if (f.texture.id) { SetTextureFilter(f.texture, TEXTURE_FILTER_BILINEAR); return f; }
    }
    return (Font){0};
}

static void plhd_lab_create(PLHD* hd, const PlanetaryLanding6DOF* env);   // pl_render_lab.h

static PLHD* plhd_create(const PlanetaryLanding6DOF* env, int w, int h) {
    PLHD* hd = calloc(1, sizeof(PLHD));
    hd->w = w; hd->h = h;
    hd->ss = plhd_getenv_int("PL_RENDER_SS", 150); if (hd->ss < 10) hd->ss *= 100;
    hd->ss = (int)plhd_clampf((float)hd->ss, 100, 250);
    hd->rng = 0x12345u; hd->show_hud = plhd_getenv_int("PL_RENDER_HUD", 1); hd->show_marker = 1; hd->enabled = 1; hd->show_pert = 1;
    hd->pert_m_per_N = 14.0f / 312.5f; hd->pert_m_per_Nm = 12.0f / 437.5f;
    hd->last_step = -1;
    hd->sun_az = 0.15f; hd->sun_el = 14.0f * DEG2RAD;
    hd->sun_dir = (Vector3){cosf(hd->sun_el) * cosf(hd->sun_az), cosf(hd->sun_el) * sinf(hd->sun_az), sinf(hd->sun_el)};

    hd->lit = plhd_shader(PLHD_VS, PLHD_LIT_FS);
    hd->terrain = plhd_shader(PLHD_VS, PLHD_TERRAIN_FS);
    hd->plume = plhd_shader(PLHD_VS, PLHD_PLUME_FS);
    hd->depth = plhd_shader(PLHD_VS, PLHD_DEPTH_FS);
    hd->sprite = plhd_shader(NULL, PLHD_SPRITE_FS);
    hd->bright = plhd_shader(NULL, PLHD_BRIGHT_FS);
    hd->blur = plhd_shader(NULL, PLHD_BLUR_FS);
    hd->composite = plhd_shader(NULL, PLHD_COMPOSITE_FS);
    Shader* lits[2] = {&hd->lit, &hd->terrain};
    for (int i = 0; i < 2; i++) {
        lits[i]->locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(*lits[i], "matModel");
        lits[i]->locs[SHADER_LOC_MATRIX_NORMAL] = GetShaderLocation(*lits[i], "matNormal");
    }
    hd->plume.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(hd->plume, "matModel");
    hd->plume.locs[SHADER_LOC_MATRIX_NORMAL] = GetShaderLocation(hd->plume, "matNormal");
    hd->depth.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(hd->depth, "matModel");
#define L_(s, n) GetShaderLocation(s, n)
    hd->lit_sun = L_(hd->lit, "sunDir"); hd->lit_suncol = L_(hd->lit, "sunColor"); hd->lit_view = L_(hd->lit, "viewPos");
    hd->lit_mat = L_(hd->lit, "matParams"); hd->lit_emit = L_(hd->lit, "emissiveColor"); hd->lit_lvp = L_(hd->lit, "lightVP");
    hd->lit_smap = L_(hd->lit, "shadowMap"); hd->lit_texel = L_(hd->lit, "shadowTexel"); hd->lit_bounce = L_(hd->lit, "groundBounce");
    hd->lit_elpos = L_(hd->lit, "engineLightPos"); hd->lit_elcol = L_(hd->lit, "engineLightColor");
    hd->lit_sky = L_(hd->lit, "skyAmbient"); hd->cp_flat = L_(hd->composite, "flatTone");
    hd->ter_sun = L_(hd->terrain, "sunDir"); hd->ter_suncol = L_(hd->terrain, "sunColor"); hd->ter_view = L_(hd->terrain, "viewPos");
    hd->ter_lvp = L_(hd->terrain, "lightVP"); hd->ter_smap = L_(hd->terrain, "shadowMap"); hd->ter_texel = L_(hd->terrain, "shadowTexel");
    hd->ter_elpos = L_(hd->terrain, "engineLightPos"); hd->ter_elcol = L_(hd->terrain, "engineLightColor");
    hd->ter_marker = L_(hd->terrain, "marker"); hd->ter_time = L_(hd->terrain, "time");
    hd->pl_view = L_(hd->plume, "viewPos"); hd->pl_int = L_(hd->plume, "intensity"); hd->pl_time = L_(hd->plume, "time");
    hd->pl_core = L_(hd->plume, "colCore"); hd->pl_tail = L_(hd->plume, "colTail");
    hd->sp_gain = L_(hd->sprite, "gain"); hd->br_thresh = L_(hd->bright, "threshold"); hd->bl_dir = L_(hd->blur, "dir");
    hd->cp_bloom = L_(hd->composite, "bloomTex"); hd->cp_exposure = L_(hd->composite, "exposure");
    hd->cp_time = L_(hd->composite, "time"); hd->cp_res = L_(hd->composite, "res");
#undef L_
    // Shadow map (depth texture, sampled manually with PCF).
    hd->shadow_size = 2048;
    hd->shadow_fbo = rlLoadFramebuffer();
    hd->shadow_tex = rlLoadTextureDepth(hd->shadow_size, hd->shadow_size, false);
    rlEnableFramebuffer(hd->shadow_fbo);
    rlFramebufferAttach(hd->shadow_fbo, hd->shadow_tex, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0);
    rlFramebufferComplete(hd->shadow_fbo);
    rlDisableFramebuffer();

    plhd_make_targets(hd);
    hd->mat = LoadMaterialDefault();
    Image dot = GenImageGradientRadial(64, 64, 0.0f, WHITE, BLANK);
    hd->dot = LoadTextureFromImage(dot); UnloadImage(dot);
    SetTextureFilter(hd->dot, TEXTURE_FILTER_BILINEAR);
    plhd_build_stars(hd);
    plhd_build_lander(hd, env);
    plhd_build_terrain(hd);
    const char* style = getenv("PL_RENDER_STYLE");
    hd->style = hd->style_to = hd->hud_lab = style && strcmp(style, "lab") == 0;
    plhd_lab_create(hd, env);
    const char* sans[] = {"resources/shared/Roboto-Regular.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", NULL};
    const char* mono[] = {"resources/shared/JetBrainsMono-Medium.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", NULL};
    const char* bold[] = {"resources/shared/JetBrainsMono-SemiBold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", NULL};
    hd->font = plhd_font(sans, 48); hd->font_mono = plhd_font(mono, 48); hd->font_bold = plhd_font(bold, 48);
    hd->has_fonts = hd->font.texture.id && hd->font_mono.texture.id;
    if (!hd->font_bold.texture.id) hd->font_bold = hd->font_mono;
    return hd;
}

static void plhd_destroy(PLHD* hd) {
    if (!hd) return;
    Mesh* ms[] = {&hd->m_gold, &hd->m_silver, &hd->m_white, &hd->m_dark, &hd->m_strut, &hd->m_pad, &hd->m_nozzle, &hd->m_rcs, &hd->m_plume, &hd->m_glass, &hd->m_kapton};
    for (unsigned i = 0; i < sizeof(ms) / sizeof(ms[0]); i++) UnloadMesh(*ms[i]);
    for (int i = 0; i < hd->n_terrain; i++) UnloadMesh(hd->terrain_bands[i]);
    Shader ss[] = {hd->lit, hd->terrain, hd->plume, hd->sprite, hd->depth, hd->bright, hd->blur, hd->composite};
    for (unsigned i = 0; i < sizeof(ss) / sizeof(ss[0]); i++) UnloadShader(ss[i]);
    plhd_free_rt(&hd->scene); plhd_free_rt(&hd->bloom_a); plhd_free_rt(&hd->bloom_b);
    rlUnloadFramebuffer(hd->shadow_fbo); rlUnloadTexture(hd->shadow_tex);
    UnloadTexture(hd->dot);
    if (hd->font.texture.id) UnloadFont(hd->font);
    if (hd->font_mono.texture.id) UnloadFont(hd->font_mono);
    if (hd->font_bold.texture.id && hd->font_bold.texture.id != hd->font_mono.texture.id) UnloadFont(hd->font_bold);
    free(hd);
}

// ── State capture / interpolation ───────────────────────────────────────────

static void plhd_capture(const PlanetaryLanding6DOF* env, PLDrawState* s) {
    memcpy(s->r, env->r, sizeof(s->r)); memcpy(s->v, env->v, sizeof(s->v));
    memcpy(s->quat, env->quat, sizeof(s->quat)); memcpy(s->omega, env->omega, sizeof(s->omega));
    s->mass = env->mass; s->m0 = env->m0;
    s->throttle = env->t_max > 0 ? env->Tnorm_main_last / env->t_max : 0;
    s->gimbal_pitch_deg = env->gimbal_pitch_deg; s->gimbal_yaw_deg = env->gimbal_yaw_deg;
    memcpy(s->rcs_on, env->rcs_on_last, sizeof(s->rcs_on));
    memcpy(s->contact, env->foot_contact_last, sizeof(s->contact));
    s->step = env->step; s->nsteps = env->nsteps; s->dt = env->dt; s->t = env->step * env->dt;
    s->episode_return = env->episode_return;
    compute_vref(env, env->r, s->vref);
    s->success_xy_tol = env->success_xy_tol; s->success_z_tol = env->success_z_tol; s->success_speed_tol = env->success_speed_tol;
    s->main_health = env->main_thrust_health_last; s->rcs_health = env->rcs_thrust_health_last;
    s->has_health = PL_HEALTH_OBS;
    memset(s->rcs_failed, 0, sizeof(s->rcs_failed));
#ifdef PL_ADVERSARIAL
    memcpy(s->ext_force, env->adv_force_world, sizeof(s->ext_force));
    memcpy(s->ext_torque, env->adv_torque_body, sizeof(s->ext_torque));
    s->misalign_deg = sqrtf(env->adv_misalign_pitch_deg * env->adv_misalign_pitch_deg + env->adv_misalign_yaw_deg * env->adv_misalign_yaw_deg);
    s->has_ext = 1;
#else
    memset(s->ext_force, 0, sizeof(s->ext_force)); memset(s->ext_torque, 0, sizeof(s->ext_torque));
    s->misalign_deg = 0; s->has_ext = 0;
#endif
}

static void plhd_lerp_state(const PLDrawState* a, const PLDrawState* b, float t, PLDrawState* o) {
    *o = *b;
    for (int i = 0; i < 3; i++) { o->r[i] = a->r[i] + (b->r[i] - a->r[i]) * t; o->v[i] = a->v[i] + (b->v[i] - a->v[i]) * t; }
    Quaternion qa = {a->quat[1], a->quat[2], a->quat[3], a->quat[0]}, qb = {b->quat[1], b->quat[2], b->quat[3], b->quat[0]};
    Quaternion q = QuaternionSlerp(qa, qb, t);
    o->quat[0] = q.w; o->quat[1] = q.x; o->quat[2] = q.y; o->quat[3] = q.z;
    o->throttle = a->throttle + (b->throttle - a->throttle) * t;
    o->gimbal_pitch_deg = a->gimbal_pitch_deg + (b->gimbal_pitch_deg - a->gimbal_pitch_deg) * t;
    o->gimbal_yaw_deg = a->gimbal_yaw_deg + (b->gimbal_yaw_deg - a->gimbal_yaw_deg) * t;
    o->mass = a->mass + (b->mass - a->mass) * t;
    o->t = a->t + (b->t - a->t) * t;
}

// ── Effects ─────────────────────────────────────────────────────────────────

static Matrix plhd_body_matrix(const PLDrawState* s) {
    return MatrixMultiply(pl_quat_to_matrix(s->quat), MatrixTranslate(s->r[0], s->r[1], s->r[2]));
}
// Nozzle frame (local -z = exhaust) inside the body frame, following the gimbal.
static Matrix plhd_nozzle_local(const PLDrawState* s, float side) {
    float tp = s->gimbal_pitch_deg * DEG2RAD, ty = s->gimbal_yaw_deg * DEG2RAD;
    Vector3 thrust = {cosf(tp) * sinf(ty), -sinf(tp), cosf(tp) * cosf(ty)};   // as in decode_action
    // Rotation taking local +z to the thrust direction.
    Vector3 z = {0, 0, 1};
    Vector3 ax = Vector3CrossProduct(z, thrust); float sn = Vector3Length(ax), cs = Vector3DotProduct(z, thrust);
    Matrix R = sn > 1e-6f ? MatrixRotate(Vector3Scale(ax, 1 / sn), atan2f(sn, cs)) : MatrixIdentity();
    return MatrixMultiply(R, MatrixTranslate(0, 0, -0.5f * side));
}

static void plhd_spawn_dust(PLHD* hd, Vector3 c, float radius, Vector3 away, float speed, float n_f, float life) {
    int n = (int)n_f;
    if (plhd_frand(&hd->rng) < n_f - n) n++;
    for (int i = 0; i < n && hd->n_dust < PLHD_MAX_DUST; i++) {
        PLDust* d = &hd->dust[hd->n_dust++];
        float a = plhd_frand(&hd->rng) * 2 * PI, rr = radius * sqrtf(plhd_frand(&hd->rng));
        Vector3 dir = {cosf(a), sinf(a), 0};
        if (Vector3Length(away) > 0.01f) dir = Vector3Normalize(Vector3Add(dir, Vector3Scale(away, 0.6f)));
        d->p[0] = c.x + dir.x * rr; d->p[1] = c.y + dir.y * rr; d->p[2] = 0.05f + 0.2f * plhd_frand(&hd->rng);
        float sp = speed * (0.45f + 0.9f * plhd_frand(&hd->rng));
        float el = (0.5f + 4.5f * plhd_frand(&hd->rng)) * DEG2RAD;
        d->v[0] = dir.x * sp * cosf(el); d->v[1] = dir.y * sp * cosf(el); d->v[2] = sp * sinf(el);
        d->life = 0; d->max_life = life * (0.6f + 0.8f * plhd_frand(&hd->rng));
        d->size = 0.35f + 1.3f * plhd_frand(&hd->rng); d->shade = 0.8f + 0.4f * plhd_frand(&hd->rng);
    }
}

static void plhd_update_dust(PLHD* hd, const PLDrawState* s, float fdt, float side) {
    // Integrate (ballistic, lunar gravity, no air drag) and cull.
    int w = 0;
    for (int i = 0; i < hd->n_dust; i++) {
        PLDust d = hd->dust[i];
        d.life += fdt; if (d.life >= d.max_life) continue;
        d.v[2] -= 1.625f * fdt;
        for (int k = 0; k < 3; k++) d.p[k] += d.v[k] * fdt;
        if (d.p[2] < 0) { d.p[2] = 0; d.v[0] *= 0.3f; d.v[1] *= 0.3f; d.v[2] = 0; }
        hd->dust[w++] = d;
    }
    hd->n_dust = w;
    if (fdt <= 0) return;
    // Plume impingement: where the thrust axis meets the ground.
    Matrix B = plhd_body_matrix(s), N = plhd_nozzle_local(s, side);
    Matrix NW = MatrixMultiply(N, B);
    Vector3 exitp = Vector3Transform((Vector3){0, 0, -1.25f}, NW);
    Vector3 ax = Vector3Normalize(Vector3Subtract(Vector3Transform((Vector3){0, 0, -2.25f}, NW), exitp));
    if (s->throttle > 0.03f && ax.z < -0.2f && exitp.z > 0) {
        float t = exitp.z / -ax.z;
        if (t < 32.0f) {
            Vector3 hit = Vector3Add(exitp, Vector3Scale(ax, t));
            float strength = s->throttle * plhd_clampf(1.0f - t / 32.0f, 0, 1);
            Vector3 away = {ax.x, ax.y, 0};
            plhd_spawn_dust(hd, hit, 0.6f + 0.35f * t, away, 18.0f + 55.0f * strength, 2600.0f * strength * strength * fdt + 40.0f * strength * fdt, 2.4f);
        }
    }
}

static void plhd_contact_puffs(PLHD* hd, const PLDrawState* s, const PlanetaryLanding6DOF* geom) {
    Matrix B = plhd_body_matrix(s);
    float spd = sqrtf(s->v[0]*s->v[0] + s->v[1]*s->v[1] + s->v[2]*s->v[2]);
    for (int i = 0; i < PL_NUM_LEGS; i++) {
        if (s->contact[i] && !hd->prev_contact[i]) {
            Vector3 f = Vector3Transform(plhd_v3(geom->leg_foot[i]), B);
            plhd_spawn_dust(hd, (Vector3){f.x, f.y, 0}, 0.4f, (Vector3){0}, 1.0f + 2.0f * spd, 45.0f, 0.9f);
        }
        hd->prev_contact[i] = s->contact[i];
    }
}

// Camera-facing quad (z-up world): uses the current camera basis.
static Vector3 plhd_cam_right, plhd_cam_up;
static void plhd_sprite(Vector3 p, float size, Color c) {
    Vector3 r = Vector3Scale(plhd_cam_right, size * 0.5f), u = Vector3Scale(plhd_cam_up, size * 0.5f);
    rlColor4ub(c.r, c.g, c.b, c.a);
    rlTexCoord2f(0, 0); rlVertex3f(p.x - r.x + u.x, p.y - r.y + u.y, p.z - r.z + u.z);
    rlTexCoord2f(0, 1); rlVertex3f(p.x - r.x - u.x, p.y - r.y - u.y, p.z - r.z - u.z);
    rlTexCoord2f(1, 1); rlVertex3f(p.x + r.x - u.x, p.y + r.y - u.y, p.z + r.z - u.z);
    rlTexCoord2f(1, 0); rlVertex3f(p.x + r.x + u.x, p.y + r.y + u.y, p.z + r.z + u.z);
}

// ── Scene ───────────────────────────────────────────────────────────────────

static void plhd_set_lit(PLHD* hd, Color base, float metal, float rough, float crinkle, float emissive, Vector3 ecol) {
    hd->mat.shader = hd->lit;
    hd->mat.maps[MATERIAL_MAP_DIFFUSE].color = base;
    float mp[4] = {metal, rough, crinkle, emissive};
    SetShaderValue(hd->lit, hd->lit_mat, mp, SHADER_UNIFORM_VEC4);
    SetShaderValue(hd->lit, hd->lit_emit, &ecol, SHADER_UNIFORM_VEC3);
}

static void plhd_draw_lander_meshes(PLHD* hd, const PLDrawState* s, float side, int depth_only) {
    Matrix B = plhd_body_matrix(s);
    Matrix NZ = MatrixMultiply(plhd_nozzle_local(s, side), B);
    if (depth_only) {
        hd->mat.shader = hd->depth;
        Mesh* ms[] = {&hd->m_gold, &hd->m_silver, &hd->m_white, &hd->m_dark, &hd->m_strut, &hd->m_pad, &hd->m_rcs, &hd->m_glass, &hd->m_kapton};
        for (unsigned i = 0; i < sizeof(ms) / sizeof(ms[0]); i++) DrawMesh(*ms[i], hd->mat, B);
        DrawMesh(hd->m_nozzle, hd->mat, NZ);
        return;
    }
    Vector3 z3 = {0, 0, 0};
    if (hd->style == 1) {   // laboratory: the plain metal of the paper's vehicle figure, blue feet
        Vector3 hot = {1.0f, 0.55f, 0.25f};
        plhd_set_lit(hd, (Color){226, 229, 234, 255}, 0.0f, 0.60f, 0.0f, 0, z3); DrawMesh(hd->m_gold, hd->mat, B);
        plhd_set_lit(hd, (Color){205, 210, 218, 255}, 0.0f, 0.60f, 0.0f, 0, z3); DrawMesh(hd->m_kapton, hd->mat, B);
        plhd_set_lit(hd, (Color){244, 245, 247, 255}, 0.0f, 0.55f, 0.0f, 0, z3); DrawMesh(hd->m_silver, hd->mat, B);
        plhd_set_lit(hd, (Color){236, 239, 243, 255}, 0.0f, 0.60f, 0.0f, 0, z3); DrawMesh(hd->m_white, hd->mat, B);
        plhd_set_lit(hd, (Color){38, 43, 52, 255}, 0.0f, 0.60f, 0.0f, 0, z3);    DrawMesh(hd->m_dark, hd->mat, B);
        plhd_set_lit(hd, (Color){89, 97, 112, 255}, 0.2f, 0.50f, 0.0f, 0, z3);   DrawMesh(hd->m_strut, hd->mat, B);
        plhd_set_lit(hd, (Color){125, 180, 255, 255}, 0.0f, 0.55f, 0.0f, 0, z3); DrawMesh(hd->m_pad, hd->mat, B);
        plhd_set_lit(hd, (Color){62, 69, 82, 255}, 0.0f, 0.55f, 0.0f, 0, z3);    DrawMesh(hd->m_rcs, hd->mat, B);
        plhd_set_lit(hd, (Color){24, 28, 36, 255}, 0.4f, 0.20f, 0.0f, 0, z3);    DrawMesh(hd->m_glass, hd->mat, B);
        plhd_set_lit(hd, (Color){52, 57, 68, 255}, 0.3f, 0.50f, 0.0f, 0.6f * s->throttle, hot);
        DrawMesh(hd->m_nozzle, hd->mat, NZ);
        return;
    }
    plhd_set_lit(hd, (Color){255, 196, 92, 255}, 0.85f, 0.30f, 1.0f, 0, z3); DrawMesh(hd->m_gold, hd->mat, B);
    plhd_set_lit(hd, (Color){48, 44, 40, 255}, 0.55f, 0.26f, 0.9f, 0, z3);    DrawMesh(hd->m_kapton, hd->mat, B);
    plhd_set_lit(hd, (Color){205, 208, 214, 255}, 0.85f, 0.32f, 0.2f, 0, z3); DrawMesh(hd->m_silver, hd->mat, B);
    plhd_set_lit(hd, (Color){214, 214, 210, 255}, 0.0f, 0.55f, 0.0f, 0, z3);  DrawMesh(hd->m_white, hd->mat, B);
    plhd_set_lit(hd, (Color){22, 22, 26, 255}, 0.2f, 0.55f, 0.25f, 0, z3);   DrawMesh(hd->m_dark, hd->mat, B);
    plhd_set_lit(hd, (Color){170, 172, 178, 255}, 1.0f, 0.32f, 0.0f, 0, z3);  DrawMesh(hd->m_strut, hd->mat, B);
    plhd_set_lit(hd, (Color){226, 160, 64, 255}, 1.0f, 0.42f, 0.8f, 0, z3);   DrawMesh(hd->m_pad, hd->mat, B);
    plhd_set_lit(hd, (Color){150, 152, 156, 255}, 0.7f, 0.45f, 0.0f, 0, z3);  DrawMesh(hd->m_rcs, hd->mat, B);
    plhd_set_lit(hd, (Color){20, 28, 40, 255}, 0.9f, 0.08f, 0.0f, 0, z3);     DrawMesh(hd->m_glass, hd->mat, B);
    Vector3 heat = {1.0f, 0.35f, 0.08f};
    plhd_set_lit(hd, (Color){70, 68, 72, 255}, 0.8f, 0.48f, 0.0f, 0.35f * s->throttle, heat);
    DrawMesh(hd->m_nozzle, hd->mat, NZ);
}

static void plhd_draw_plumes(PLHD* hd, const PLDrawState* s, const PlanetaryLanding6DOF* geom, Vector3 cam) {
    Matrix B = plhd_body_matrix(s);
    hd->mat.shader = hd->plume;
    SetShaderValue(hd->plume, hd->pl_view, &cam, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->plume, hd->pl_time, &hd->time, SHADER_UNIFORM_FLOAT);
    rlDisableDepthMask(); BeginBlendMode(BLEND_ADDITIVE);
    if (s->throttle > 0.01f) {
        float th = s->throttle;
        float len = 3.5f + 6.5f * th, rad = 0.8f + len * 0.85f;
        Matrix M = MatrixMultiply(MatrixMultiply(MatrixScale(rad, rad, len), MatrixTranslate(0, 0, -1.25f)),
                                  MatrixMultiply(plhd_nozzle_local(s, geom->side), B));
        float I = 0.10f + 0.30f * th;
        Vector3 core = {1.0f, 0.78f, 0.55f}, tail = {0.35f, 0.42f, 0.95f};
        if (hd->style == 1) { core = (Vector3){1.0f, 0.86f, 0.62f}; tail = (Vector3){1.0f, 0.50f, 0.20f}; I *= 1.4f; }
        SetShaderValue(hd->plume, hd->pl_int, &I, SHADER_UNIFORM_FLOAT);
        SetShaderValue(hd->plume, hd->pl_core, &core, SHADER_UNIFORM_VEC3);
        SetShaderValue(hd->plume, hd->pl_tail, &tail, SHADER_UNIFORM_VEC3);
        DrawMesh(hd->m_plume, hd->mat, M);
        // Hot core
        Matrix M2 = MatrixMultiply(MatrixMultiply(MatrixScale(0.5f, 0.5f, 2.0f + 2.5f * th), MatrixTranslate(0, 0, -1.25f)),
                                   MatrixMultiply(plhd_nozzle_local(s, geom->side), B));
        float I2 = 0.9f * th + 0.15f; Vector3 c2 = {1.0f, 0.86f, 0.70f};
        SetShaderValue(hd->plume, hd->pl_int, &I2, SHADER_UNIFORM_FLOAT);
        SetShaderValue(hd->plume, hd->pl_core, &c2, SHADER_UNIFORM_VEC3);
        DrawMesh(hd->m_plume, hd->mat, M2);
    }
    // RCS: exhaust opposite to the thrust direction (rcs_dir is the force direction).
    Vector3 core = {0.95f, 0.97f, 1.0f}, tail = {0.55f, 0.65f, 1.0f};
    if (hd->style == 1) { core = (Vector3){0.90f, 0.95f, 1.0f}; tail = (Vector3){0.49f, 0.71f, 1.0f}; }
    SetShaderValue(hd->plume, hd->pl_core, &core, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->plume, hd->pl_tail, &tail, SHADER_UNIFORM_VEC3);
    float I = 0.55f; SetShaderValue(hd->plume, hd->pl_int, &I, SHADER_UNIFORM_FLOAT);
    for (int i = 0; i < PL_NUM_RCS; i++) {
        if (!s->rcs_on[i]) continue;
        Vector3 p = plhd_v3(geom->rcs_pos[i]), d = plhd_v3(geom->rcs_dir[i]);
        Vector3 hub = {p.x * 0.98f, p.y * 0.98f, p.z - 0.05f};
        Vector3 ex = Vector3Negate(d);
        Vector3 start = Vector3Add(hub, Vector3Scale(ex, 0.36f));
        Vector3 z = {0, 0, -1};
        Vector3 ax = Vector3CrossProduct(z, ex); float sn = Vector3Length(ax), cs = Vector3DotProduct(z, ex);
        Matrix R = sn > 1e-6f ? MatrixRotate(Vector3Scale(ax, 1 / sn), atan2f(sn, cs)) : (cs > 0 ? MatrixIdentity() : MatrixRotateX(PI));
        Matrix M = MatrixMultiply(MatrixMultiply(MatrixMultiply(MatrixScale(0.22f, 0.22f, 0.75f), R), MatrixTranslate(start.x, start.y, start.z)), B);
        DrawMesh(hd->m_plume, hd->mat, M);
    }
    EndBlendMode(); rlEnableDepthMask();
}

#include "pl_render_lab.h"

// Disturbance glyphs (overlay, not occluded): cyan = applied force (world frame),
// purple = applied torque axis (body torque rotated to world) + right-hand arc cue.
static const Color PLHD_FORCE_C = {73, 221, 240, 255}, PLHD_TORQUE_C = {203, 161, 255, 255};
static void plhd_arrow(Vector3 a, Vector3 b, float r, float head, Color c) {
    Vector3 d = Vector3Subtract(b, a); float L = Vector3Length(d);
    if (L < 0.08f) return;
    Vector3 u = Vector3Scale(d, 1.0f / L); head = fminf(head, L * 0.4f);
    Vector3 sh = Vector3Subtract(b, Vector3Scale(u, head));
    DrawCylinderEx(a, sh, r, r, 12, c);
    DrawCylinderEx(sh, b, r * 3.4f, 0.0f, 16, c);
}
static void plhd_draw_pert(PLHD* hd, const PLDrawState* s) {
    if (!hd->show_pert || !s->has_ext) return;
    Vector3 o = plhd_v3(s->r);
    rlDrawRenderBatchActive(); rlDisableDepthTest();
    BeginShaderMode(hd->sprite);
    float g = 0.62f; Color fc = PLHD_FORCE_C, tc = PLHD_TORQUE_C;
    if (hd->hud_lab) { g = 1.0f; fc = lab_lin(LAB_ADV, 1.35f, 1.0f); tc = lab_lin(LAB_ADV2, 1.0f, 1.0f); }
    SetShaderValue(hd->sprite, hd->sp_gain, &g, SHADER_UNIFORM_FLOAT);
    Vector3 F = plhd_v3(s->ext_force);
    plhd_arrow(o, Vector3Add(o, Vector3Scale(F, hd->pert_m_per_N)), 0.17f, 1.6f, fc);
    float tw[3]; pl_quat_rotate(s->quat, s->ext_torque, tw);
    Vector3 T = plhd_v3(tw); float tm = Vector3Length(T);
    if (tm > 1.0f) {
        Vector3 ax = Vector3Scale(T, 1.0f / tm);
        plhd_arrow(o, Vector3Add(o, Vector3Scale(T, hd->pert_m_per_Nm)), 0.12f, 1.4f, tc);
        Vector3 ref = fabsf(ax.z) < 0.9f ? (Vector3){0, 0, 1} : (Vector3){0, 1, 0};
        Vector3 u = Vector3Normalize(Vector3CrossProduct(ax, ref)), v = Vector3CrossProduct(ax, u);
        float len = tm * hd->pert_m_per_Nm;
        Vector3 c = Vector3Add(o, Vector3Scale(ax, fminf(len * 0.75f, 4.0f)));
        float rad = 2.6f, span = 245.0f * DEG2RAD; Vector3 prev = {0}, last = {0};
        for (int j = 0; j <= 30; j++) {
            float a = span * j / 30;
            last = Vector3Add(c, Vector3Add(Vector3Scale(u, rad * cosf(a)), Vector3Scale(v, rad * sinf(a))));
            if (j) DrawCylinderEx(prev, last, 0.075f, 0.075f, 6, tc);
            prev = last;
        }
        Vector3 tan = Vector3Add(Vector3Scale(u, -sinf(span)), Vector3Scale(v, cosf(span)));
        plhd_arrow(last, Vector3Add(last, Vector3Scale(tan, 1.1f)), 0.08f, 0.8f, tc);
    }
    rlDrawRenderBatchActive();
    EndShaderMode(); rlEnableDepthTest();
}

static void plhd_draw_scene(PLHD* hd, Camera3D cam, const PLDrawState* s, const PlanetaryLanding6DOF* geom) {
    Vector3 camp = cam.position;
    // Camera basis for sprites.
    Vector3 fwd = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
    plhd_cam_right = Vector3Normalize(Vector3CrossProduct(fwd, cam.up));
    plhd_cam_up = Vector3CrossProduct(plhd_cam_right, fwd);
    int lab = hd->style == 1;
    Vector3 sun = lab ? hd->lab_sun : hd->sun_dir;
    float sun_irr = 1.55f; Vector3 sunc = {sun_irr, sun_irr * 0.985f, sun_irr * 0.955f};

    // ── 1. Shadow map: orthographic sun camera around the lander.
    Vector3 lp = plhd_v3(s->r);
    Camera3D lc = {0};
    lc.target = lp; lc.position = Vector3Add(lp, Vector3Scale(sun, 400.0f));
    lc.up = (Vector3){0, 0, 1}; lc.fovy = 36.0f; lc.projection = CAMERA_ORTHOGRAPHIC;
    Matrix lightVP;
    rlEnableFramebuffer(hd->shadow_fbo);
    rlViewport(0, 0, hd->shadow_size, hd->shadow_size);
    rlClearScreenBuffers();
    rlSetClipPlanes(1.0f, 900.0f);
    BeginMode3D(lc);
    lightVP = MatrixMultiply(rlGetMatrixModelview(), rlGetMatrixProjection());
    plhd_draw_lander_meshes(hd, s, geom->side, 1);
    EndMode3D();
    rlDisableFramebuffer();
    rlSetClipPlanes(0.5f, 60000.0f);

    float texel = 1.0f / hd->shadow_size;
    // Engine light where the plume meets the ground.
    Matrix NW = MatrixMultiply(plhd_nozzle_local(s, geom->side), plhd_body_matrix(s));
    Vector3 exitp = Vector3Transform((Vector3){0, 0, -1.25f}, NW);
    Vector3 ax = Vector3Normalize(Vector3Subtract(Vector3Transform((Vector3){0, 0, -2.25f}, NW), exitp));
    Vector3 elpos = {exitp.x + ax.x * 3.0f, exitp.y + ax.y * 3.0f, fmaxf(exitp.z + ax.z * 3.0f, 0.6f)};
    float ei = s->throttle * 0.55f;
    Vector3 elcol = {ei, ei * 0.72f, ei * 0.48f};
    Vector3 bounce = {0.045f * sun_irr, 0.044f * sun_irr, 0.042f * sun_irr};
    Vector3 sky = {0.0015f, 0.0015f, 0.0015f};
    if (lab) { bounce = (Vector3){0.17f, 0.19f, 0.24f}; sky = (Vector3){0.26f, 0.28f, 0.33f}; elcol = (Vector3){ei, ei * 0.72f, ei * 0.44f}; }
    float mk[4] = {PL_PAD_RADIUS, 0, 0, hd->show_marker ? 1.0f : 0.0f};
    if (s->success_xy_tol > 0) mk[0] = s->success_xy_tol;

    // ── 2. Scene into the HDR target.
    BeginTextureMode(hd->scene);
    ClearBackground(lab ? LAB_BG : (Color){0, 0, 0, 255});
    BeginMode3D(cam);
    int slot = 10;
    if (!lab) {
    // Stars and sun (behind everything; no depth writes).
    rlDisableDepthMask(); rlDisableDepthTest();
    BeginShaderMode(hd->sprite);
    BeginBlendMode(BLEND_ADDITIVE);
    float px_world = 2.0f * tanf(cam.fovy * 0.5f * DEG2RAD) * 15000.0f / hd->rt_h;
    float g = 1.0f; SetShaderValue(hd->sprite, hd->sp_gain, &g, SHADER_UNIFORM_FLOAT);
    rlSetTexture(hd->dot.id); rlBegin(RL_QUADS);
    for (int i = 0; i < PLHD_STARS; i++) {
        if (hd->star_dir[i][2] < -0.05f) continue;
        Vector3 p = {camp.x + hd->star_dir[i][0] * 15000, camp.y + hd->star_dir[i][1] * 15000, camp.z + hd->star_dir[i][2] * 15000};
        float m = hd->star_mag[i];
        Color c = {(unsigned char)fminf(255, 255 * m * hd->star_tint[i][0] * 0.55f), (unsigned char)fminf(255, 255 * m * hd->star_tint[i][1] * 0.55f),
                   (unsigned char)fminf(255, 255 * m * hd->star_tint[i][2] * 0.55f), 255};
        plhd_sprite(p, px_world * (2.6f + 2.0f * fminf(m, 1.0f)), c);
    }
    rlEnd(); rlDrawRenderBatchActive();
    g = 60.0f; SetShaderValue(hd->sprite, hd->sp_gain, &g, SHADER_UNIFORM_FLOAT);
    rlBegin(RL_QUADS);
    Vector3 sp = Vector3Add(camp, Vector3Scale(sun, 15000));
    plhd_sprite(sp, 15000 * 0.0093f * 1.6f, (Color){255, 250, 240, 255});
    rlEnd(); rlDrawRenderBatchActive();
    g = 1.2f; SetShaderValue(hd->sprite, hd->sp_gain, &g, SHADER_UNIFORM_FLOAT);
    rlBegin(RL_QUADS); plhd_sprite(sp, 15000 * 0.12f, (Color){255, 240, 220, 40}); rlEnd(); rlDrawRenderBatchActive();
    rlSetTexture(0);
    EndBlendMode(); EndShaderMode();
    rlEnableDepthTest(); rlEnableDepthMask();

    // Terrain.
    rlEnableShader(hd->terrain.id);
    SetShaderValue(hd->terrain, hd->ter_sun, &sun, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->terrain, hd->ter_suncol, &sunc, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->terrain, hd->ter_view, &camp, SHADER_UNIFORM_VEC3);
    SetShaderValueMatrix(hd->terrain, hd->ter_lvp, lightVP);
    SetShaderValue(hd->terrain, hd->ter_texel, &texel, SHADER_UNIFORM_FLOAT);
    SetShaderValue(hd->terrain, hd->ter_elpos, &elpos, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->terrain, hd->ter_elcol, &elcol, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->terrain, hd->ter_marker, mk, SHADER_UNIFORM_VEC4);
    SetShaderValue(hd->terrain, hd->ter_time, &hd->time, SHADER_UNIFORM_FLOAT);
    rlEnableShader(hd->terrain.id);
    rlActiveTextureSlot(slot); rlEnableTexture(hd->shadow_tex);
    rlSetUniform(hd->ter_smap, &slot, SHADER_UNIFORM_INT, 1);
    hd->mat.shader = hd->terrain; hd->mat.maps[MATERIAL_MAP_DIFFUSE].color = WHITE;
    for (int i = 0; i < hd->n_terrain; i++) DrawMesh(hd->terrain_bands[i], hd->mat, MatrixIdentity());
    } else {
    // Laboratory floor.
    rlEnableShader(hd->floor.id);
    SetShaderValue(hd->floor, hd->fl_sun, &sun, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->floor, hd->fl_view, &camp, SHADER_UNIFORM_VEC3);
    SetShaderValueMatrix(hd->floor, hd->fl_lvp, lightVP);
    SetShaderValue(hd->floor, hd->fl_texel, &texel, SHADER_UNIFORM_FLOAT);
    SetShaderValue(hd->floor, hd->fl_elpos, &elpos, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->floor, hd->fl_elcol, &elcol, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->floor, hd->fl_marker, mk, SHADER_UNIFORM_VEC4);
    rlEnableShader(hd->floor.id);
    rlActiveTextureSlot(slot); rlEnableTexture(hd->shadow_tex);
    rlSetUniform(hd->fl_smap, &slot, SHADER_UNIFORM_INT, 1);
    hd->mat.shader = hd->floor; hd->mat.maps[MATERIAL_MAP_DIFFUSE].color = WHITE;
    DrawMesh(hd->m_floor, hd->mat, MatrixIdentity());
    }

    // Lander.
    SetShaderValue(hd->lit, hd->lit_sun, &sun, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->lit, hd->lit_suncol, &sunc, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->lit, hd->lit_view, &camp, SHADER_UNIFORM_VEC3);
    SetShaderValueMatrix(hd->lit, hd->lit_lvp, lightVP);
    SetShaderValue(hd->lit, hd->lit_texel, &texel, SHADER_UNIFORM_FLOAT);
    SetShaderValue(hd->lit, hd->lit_bounce, &bounce, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->lit, hd->lit_elpos, &elpos, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->lit, hd->lit_elcol, &elcol, SHADER_UNIFORM_VEC3);
    SetShaderValue(hd->lit, hd->lit_sky, &sky, SHADER_UNIFORM_VEC3);
    rlEnableShader(hd->lit.id);
    rlActiveTextureSlot(slot); rlEnableTexture(hd->shadow_tex);
    rlSetUniform(hd->lit_smap, &slot, SHADER_UNIFORM_INT, 1);
    plhd_draw_lander_meshes(hd, s, geom->side, 0);
    if (lab) plhd_lab_swarm(hd, cam);
    rlActiveTextureSlot(slot); rlDisableTexture(); rlActiveTextureSlot(0);
    if (lab) plhd_lab_cone(hd, cam, 0.30f + 0.70f * hd->overview);

    // Diagnostics (legacy overlays), off by default.
    Vector3 pos = plhd_v3(s->r);
    if (hd->show_diag) {
        if (hd->trail_len > 1) {
            int start = (hd->trail_len < PLHD_TRAIL) ? 0 : (hd->trail_idx % PLHD_TRAIL);
            for (int i = 1; i < hd->trail_len; i++) {
                int i0 = (start + i - 1) % PLHD_TRAIL, i1 = (start + i) % PLHD_TRAIL;
                DrawLine3D(hd->trail[i0], hd->trail[i1], (Color){90, 170, 255, (unsigned char)(30 + 120 * i / hd->trail_len)});
            }
        }
        DrawLine3D(pos, Vector3Add(pos, Vector3Scale(plhd_v3(s->vref), 2.0f)), (Color){80, 255, 80, 200});
        DrawLine3D(pos, Vector3Add(pos, Vector3Scale(plhd_v3(s->v), 1.5f)), (Color){0, 200, 210, 255});
        DrawLine3D(pos, (Vector3){pos.x, pos.y, 0.3f}, (Color){255, 255, 255, 60});
    }

    // Dust: lit regolith, brighter when back-lit by the sun (forward scattering).
    if (hd->n_dust && !lab) {
        rlDisableDepthMask();
        BeginShaderMode(hd->sprite);
        float dg = 1.0f; SetShaderValue(hd->sprite, hd->sp_gain, &dg, SHADER_UNIFORM_FLOAT);
        BeginBlendMode(BLEND_ALPHA);
        rlSetTexture(hd->dot.id); rlBegin(RL_QUADS);
        for (int i = 0; i < hd->n_dust; i++) {
            PLDust* d = &hd->dust[i];
            Vector3 p = plhd_v3(d->p);
            Vector3 vdir = Vector3Normalize(Vector3Subtract(p, camp));
            float fwdsc = powf(fmaxf(Vector3DotProduct(vdir, sun), 0), 6.0f);
            float k = d->life / d->max_life;
            float a = (1.0f - k) * (1.0f - k) * 0.22f;
            float lum = 0.20f * d->shade * (1.0f + 3.5f * fwdsc);
            Color c = {(unsigned char)fminf(255, 255 * lum * 1.02f), (unsigned char)fminf(255, 255 * lum), (unsigned char)fminf(255, 255 * lum * 0.96f), (unsigned char)(255 * a)};
            plhd_sprite(p, d->size * (1.0f + 2.5f * k), c);
        }
        rlEnd(); rlDrawRenderBatchActive(); rlSetTexture(0);
        EndBlendMode(); EndShaderMode();
        rlEnableDepthMask();
    }
    plhd_draw_plumes(hd, s, geom, camp);
    if (lab) plhd_lab_failed(hd, s, geom);
    plhd_draw_pert(hd, s);
    if ((hd->show_path || lab) && hd->trail_len > 1) {
        // Flown trajectory as a camera-facing ribbon of constant on-screen width.
        rlDisableDepthMask(); BeginShaderMode(hd->sprite);
        float pg = 1.0f; SetShaderValue(hd->sprite, hd->sp_gain, &pg, SHADER_UNIFORM_FLOAT);
        BeginBlendMode(lab ? BLEND_ALPHA : BLEND_ADDITIVE);
        rlSetTexture(rlGetTextureIdDefault()); rlBegin(RL_QUADS);
        int start = (hd->trail_len < PLHD_TRAIL) ? 0 : (hd->trail_idx % PLHD_TRAIL);
        float px = 2.0f * tanf(cam.fovy * 0.5f * DEG2RAD) / hd->rt_h;
        Vector3 cur = plhd_v3(s->r);
        for (int i = 1; i <= hd->trail_len; i++) {
            Vector3 a = hd->trail[(start + i - 1) % PLHD_TRAIL];
            Vector3 b = i < hd->trail_len ? hd->trail[(start + i) % PLHD_TRAIL] : cur;
            Vector3 d = Vector3Subtract(b, a); if (Vector3Length(d) < 1e-3f) continue;
            Vector3 mid = Vector3Lerp(a, b, 0.5f);
            Vector3 side = Vector3Normalize(Vector3CrossProduct(d, Vector3Subtract(mid, camp)));
            float wa = 2.2f * px * Vector3Distance(a, camp), wb = 2.2f * px * Vector3Distance(b, camp);
            float k = (float)i / hd->trail_len;
            Color c = {(unsigned char)(150 + 90 * k), (unsigned char)(200 + 30 * k), 255, (unsigned char)(70 + 150 * k)};
            if (lab) c = lab_lin(LAB_POLICY, 1.0f, 0.25f + 0.55f * k);
            rlColor4ub(c.r, c.g, c.b, c.a);
            Vector3 a0 = Vector3Add(a, Vector3Scale(side, wa)), a1 = Vector3Subtract(a, Vector3Scale(side, wa));
            Vector3 b0 = Vector3Add(b, Vector3Scale(side, wb)), b1 = Vector3Subtract(b, Vector3Scale(side, wb));
            rlTexCoord2f(0, 0); rlVertex3f(a0.x, a0.y, a0.z); rlTexCoord2f(0, 1); rlVertex3f(a1.x, a1.y, a1.z);
            rlTexCoord2f(1, 1); rlVertex3f(b1.x, b1.y, b1.z); rlTexCoord2f(1, 0); rlVertex3f(b0.x, b0.y, b0.z);
        }
        rlEnd(); rlDrawRenderBatchActive(); rlSetTexture(0);
        EndBlendMode(); EndShaderMode(); rlEnableDepthMask();
    }
    EndMode3D();
    EndTextureMode();
}

static void plhd_post(PLHD* hd) {
    float thr = 1.0f;
    Rectangle src = {0, 0, (float)hd->rt_w, -(float)hd->rt_h};
    BeginTextureMode(hd->bloom_a);
    ClearBackground(BLACK);
    BeginShaderMode(hd->bright); SetShaderValue(hd->bright, hd->br_thresh, &thr, SHADER_UNIFORM_FLOAT);
    DrawTexturePro(hd->scene.texture, src, (Rectangle){0, 0, (float)hd->bloom_a.texture.width, (float)hd->bloom_a.texture.height}, (Vector2){0, 0}, 0, WHITE);
    EndShaderMode(); EndTextureMode();
    float bw = (float)hd->bloom_a.texture.width, bh = (float)hd->bloom_a.texture.height;
    for (int it = 0; it < 3; it++) {
        float dx[2] = {1.5f / bw, 0}, dy[2] = {0, 1.5f / bh};
        BeginTextureMode(hd->bloom_b); BeginShaderMode(hd->blur); SetShaderValue(hd->blur, hd->bl_dir, dx, SHADER_UNIFORM_VEC2);
        DrawTexturePro(hd->bloom_a.texture, (Rectangle){0, 0, bw, -bh}, (Rectangle){0, 0, bw, bh}, (Vector2){0, 0}, 0, WHITE);
        EndShaderMode(); EndTextureMode();
        BeginTextureMode(hd->bloom_a); BeginShaderMode(hd->blur); SetShaderValue(hd->blur, hd->bl_dir, dy, SHADER_UNIFORM_VEC2);
        DrawTexturePro(hd->bloom_b.texture, (Rectangle){0, 0, bw, -bh}, (Rectangle){0, 0, bw, bh}, (Vector2){0, 0}, 0, WHITE);
        EndShaderMode(); EndTextureMode();
    }
}

static void plhd_composite(PLHD* hd) {
    float flat = hd->style == 1 ? 1.0f : 0.0f;
    float exposure = flat > 0 ? 1.0f : 1.1f; float res[2] = {(float)hd->w, (float)hd->h};
    BeginShaderMode(hd->composite);
    SetShaderValue(hd->composite, hd->cp_flat, &flat, SHADER_UNIFORM_FLOAT);
    SetShaderValue(hd->composite, hd->cp_exposure, &exposure, SHADER_UNIFORM_FLOAT);
    SetShaderValue(hd->composite, hd->cp_time, &hd->time, SHADER_UNIFORM_FLOAT);
    SetShaderValue(hd->composite, hd->cp_res, res, SHADER_UNIFORM_VEC2);
    SetShaderValueTexture(hd->composite, hd->cp_bloom, hd->bloom_a.texture);
    DrawTexturePro(hd->scene.texture, (Rectangle){0, 0, (float)hd->rt_w, -(float)hd->rt_h},
                   (Rectangle){0, 0, (float)hd->w, (float)hd->h}, (Vector2){0, 0}, 0, WHITE);
    EndShaderMode();
}

// ── HUD ─────────────────────────────────────────────────────────────────────

static const Color PLHD_INK = {232, 238, 244, 255}, PLHD_MUTED = {140, 156, 172, 255}, PLHD_ACC = {120, 210, 236, 255};
static const Color PLHD_OK = {108, 214, 160, 255}, PLHD_BAD = {236, 120, 96, 255}, PLHD_WARN = {242, 186, 96, 255};
static const Color PLHD_PANEL = {8, 12, 18, 168}, PLHD_LINE = {255, 255, 255, 34};

static void plhd_text(PLHD* hd, const char* t, float x, float y, float size, Color c, int mono) {
    if (hd->has_fonts) DrawTextEx(mono == 2 ? hd->font_bold : (mono ? hd->font_mono : hd->font), t, (Vector2){x, y}, size, mono ? 0.0f : 0.4f, c);
    else DrawText(t, (int)x, (int)y, (int)size, c);
}
static float plhd_text_w(PLHD* hd, const char* t, float size, int mono) {
    if (hd->has_fonts) return MeasureTextEx(mono == 2 ? hd->font_bold : (mono ? hd->font_mono : hd->font), t, size, mono ? 0.0f : 0.4f).x;
    return (float)MeasureText(t, (int)size);
}
static void plhd_readout(PLHD* hd, float x, float y, float w, const char* label, const char* val, const char* unit, Color vc) {
    plhd_text(hd, label, x, y + 5, 12, PLHD_MUTED, 0);
    float uw = plhd_text_w(hd, unit, 12, 0);
    plhd_text(hd, unit, x + w - uw, y + 6, 12, PLHD_MUTED, 0);
    float vw = plhd_text_w(hd, val, 20, 1);
    plhd_text(hd, val, x + w - uw - 6 - vw, y, 20, vc, 1);
}
static void plhd_bar(float x, float y, float w, float frac, Color c) {
    DrawRectangleRounded((Rectangle){x, y, w, 4}, 1, 4, (Color){255, 255, 255, 28});
    if (frac > 0) DrawRectangleRounded((Rectangle){x, y, w * plhd_clampf(frac, 0, 1), 4}, 1, 4, c);
}

static void plhd_metric(PLHD* hd, float x, float y, const char* label, const char* val, Color vc) {
    plhd_text(hd, label, x, y, 11, PLHD_MUTED, 0);
    plhd_text(hd, val, x, y + 15, 19, vc, 1);
}
static void plhd_pane_hud(PLHD* hd, const PLDrawState* s, const PlanetaryLanding6DOF* geom) {
    int W = hd->w, H = hd->h; char buf[64];
    float hspd = sqrtf(s->v[0]*s->v[0] + s->v[1]*s->v[1]);
    float spd = sqrtf(hspd*hspd + s->v[2]*s->v[2]);
    float dxy = sqrtf(s->r[0]*s->r[0] + s->r[1]*s->r[1]);
    float zw[3]; pl_quat_rotate(s->quat, (float[3]){0, 0, 1}, zw);
    float tilt = acosf(plhd_clampf(zw[2], -1, 1)) * RAD2DEG;
    // Top-left: time + glyph legend
    snprintf(buf, sizeof buf, "T+ %05.1f s", s->t);
    DrawRectangleRounded((Rectangle){16, 16, 300, 60}, 0.15f, 8, PLHD_PANEL);
    plhd_text(hd, buf, 30, 24, 20, PLHD_INK, 1);
    DrawLineEx((Vector2){30, 60}, (Vector2){52, 60}, 3, PLHD_FORCE_C);
    DrawTriangle((Vector2){58, 60}, (Vector2){51, 56}, (Vector2){51, 64}, PLHD_FORCE_C);
    plhd_text(hd, "force (world)", 64, 53, 12, PLHD_INK, 0);
    DrawRing((Vector2){172, 60}, 5, 7.5f, 40, 330, 24, PLHD_TORQUE_C);
    plhd_text(hd, "torque (right-hand)", 184, 53, 12, PLHD_INK, 0);
    // Top-right: top view
    float mr = 58, mcx = W - 16 - mr - 10, mcy = 16 + mr + 10;
    DrawRectangleRounded((Rectangle){mcx - mr - 10, mcy - mr - 10, 2 * mr + 20, 2 * mr + 20}, 0.1f, 8, PLHD_PANEL);
    float extent = 68.0f, k = mr / extent;
    DrawCircleLines((int)mcx, (int)mcy, mr, PLHD_LINE);
    DrawCircleV((Vector2){mcx, mcy}, s->success_xy_tol * k, (Color){120, 210, 236, 40});
    DrawCircleLines((int)mcx, (int)mcy, s->success_xy_tol * k, (Color){120, 210, 236, 170});
    if (hd->trail_len > 1) {
        int start = (hd->trail_len < PLHD_TRAIL) ? 0 : (hd->trail_idx % PLHD_TRAIL);
        for (int i = 1; i < hd->trail_len; i++) {
            Vector3 a = hd->trail[(start + i - 1) % PLHD_TRAIL], b = hd->trail[(start + i) % PLHD_TRAIL];
            Vector2 pa = {mcx + a.x * k, mcy - a.y * k}, pb = {mcx + b.x * k, mcy - b.y * k};
            if (Vector2Distance(pa, (Vector2){mcx, mcy}) < mr && Vector2Distance(pb, (Vector2){mcx, mcy}) < mr)
                DrawLineEx(pa, pb, 1.3f, (Color){255, 196, 120, 150});
        }
    }
    Vector2 lp = {mcx + s->r[0] * k, mcy - s->r[1] * k};
    if (Vector2Distance(lp, (Vector2){mcx, mcy}) < mr) DrawCircleV(lp, 3.5f, (Color){255, 225, 170, 255});
    plhd_text(hd, "TOP VIEW  \u00b1 68 m", mcx - mr, mcy + mr - 6, 10, PLHD_MUTED, 0);
    // Bottom: state + disturbance readouts
    float by = H - 112, bx = 16, bw = W - 32;
    DrawRectangleRounded((Rectangle){bx, by, bw, 96}, 0.08f, 8, PLHD_PANEL);
    float cw = bw / 4.0f, x0 = bx + 16;
    snprintf(buf, sizeof buf, "%.1f m", s->r[2]); plhd_metric(hd, x0, by + 10, "ALTITUDE", buf, PLHD_INK);
    snprintf(buf, sizeof buf, "%.2f m/s", spd); plhd_metric(hd, x0 + cw, by + 10, "SPEED", buf, PLHD_INK);
    snprintf(buf, sizeof buf, "%.1f m", dxy); plhd_metric(hd, x0 + 2 * cw, by + 10, "TARGET ERROR", buf, dxy <= s->success_xy_tol ? PLHD_OK : PLHD_WARN);
    snprintf(buf, sizeof buf, "%.1f deg", tilt); plhd_metric(hd, x0 + 3 * cw, by + 10, "TILT", buf, tilt > 20 ? PLHD_BAD : PLHD_INK);
    float fn = sqrtf(s->ext_force[0]*s->ext_force[0] + s->ext_force[1]*s->ext_force[1] + s->ext_force[2]*s->ext_force[2]);
    float tn = sqrtf(s->ext_torque[0]*s->ext_torque[0] + s->ext_torque[1]*s->ext_torque[1] + s->ext_torque[2]*s->ext_torque[2]);
    snprintf(buf, sizeof buf, "%.0f N", fn); plhd_metric(hd, x0, by + 52, "EXTERNAL FORCE", buf, PLHD_FORCE_C);
    snprintf(buf, sizeof buf, "%.0f N m", tn); plhd_metric(hd, x0 + cw, by + 52, "EXTERNAL TORQUE", buf, PLHD_TORQUE_C);
    snprintf(buf, sizeof buf, "%.1f %%", 100 * s->main_health); plhd_metric(hd, x0 + 2 * cw, by + 52, "THRUST AVAILABLE", buf, s->main_health < 0.999f ? PLHD_WARN : PLHD_INK);
    snprintf(buf, sizeof buf, "%.1f deg", s->misalign_deg); plhd_metric(hd, x0 + 3 * cw, by + 52, "MISALIGNMENT", buf, s->misalign_deg > 0.05f ? PLHD_WARN : PLHD_INK);
    // Outcome banner
    if (hd->outcome && s->t >= hd->outcome_t) {
        Color bc = hd->outcome > 0 ? (Color){15, 126, 117, 230} : (Color){185, 82, 52, 230};
        const char* msg = hd->outcome > 0 ? "LANDED SAFELY" : "MISSION FAILED";
        float tw = plhd_text_w(hd, msg, 22, 2) + 40;
        DrawRectangleRounded((Rectangle){(W - tw) / 2, by - 58, tw, 40}, 0.25f, 8, bc);
        plhd_text(hd, msg, (W - tw) / 2 + 20, by - 50, 22, WHITE, 2);
        snprintf(buf, sizeof buf, "flight ended at %.1f s", hd->outcome_t);
        float t2 = plhd_text_w(hd, buf, 12, 0);
        plhd_text(hd, buf, (W - t2) / 2, by - 14, 12, PLHD_INK, 0);
    }
}

static void plhd_hud(PLHD* hd, const PLDrawState* s, const PlanetaryLanding6DOF* geom) {
    if (!hd->show_hud) return;
    if (hd->pane_mode) { plhd_pane_hud(hd, s, geom); return; }
    int W = hd->w, H = hd->h;
    float sc = fminf(W / 1280.0f, H / 720.0f); (void)sc;
    // Title
    plhd_text(hd, "PLANETARY LANDING  \u00b7  6DOF", 24, 20, 13, PLHD_MUTED, 2);
    char buf[64];
    snprintf(buf, sizeof buf, "T+ %06.1f s", s->t);
    plhd_text(hd, buf, 24, 38, 26, PLHD_INK, 1);
    snprintf(buf, sizeof buf, "STEP %d / %d    RETURN %.2f", s->step, s->nsteps, s->episode_return);
    plhd_text(hd, buf, 24, 70, 12, PLHD_MUTED, 0);

    // Left telemetry panel
    float px = 24, py = 98, pw = 252, ph = 312;
    DrawRectangleRounded((Rectangle){px, py, pw, ph}, 0.05f, 8, PLHD_PANEL);
    float x = px + 16, w = pw - 32, y = py + 14;
    float hspd = sqrtf(s->v[0]*s->v[0] + s->v[1]*s->v[1]);
    float spd = sqrtf(hspd*hspd + s->v[2]*s->v[2]);
    float dxy = sqrtf(s->r[0]*s->r[0] + s->r[1]*s->r[1]);
    float zw[3]; pl_quat_rotate(s->quat, (float[3]){0, 0, 1}, zw);
    float tilt = acosf(plhd_clampf(zw[2], -1, 1)) * RAD2DEG;
    float wn = sqrtf(s->omega[0]*s->omega[0] + s->omega[1]*s->omega[1] + s->omega[2]*s->omega[2]);
    snprintf(buf, sizeof buf, "%.1f", s->r[2]); plhd_readout(hd, x, y, w, "ALTITUDE", buf, "m", PLHD_INK); y += 30;
    snprintf(buf, sizeof buf, "%+.2f", s->v[2]); plhd_readout(hd, x, y, w, "VERTICAL SPEED", buf, "m/s", s->v[2] < -8 ? PLHD_WARN : PLHD_INK); y += 30;
    snprintf(buf, sizeof buf, "%.2f", hspd); plhd_readout(hd, x, y, w, "HORIZONTAL SPEED", buf, "m/s", PLHD_INK); y += 30;
    snprintf(buf, sizeof buf, "%.1f", dxy); plhd_readout(hd, x, y, w, "RANGE TO TARGET", buf, "m", dxy <= s->success_xy_tol ? PLHD_OK : PLHD_INK); y += 30;
    snprintf(buf, sizeof buf, "%.1f", tilt); plhd_readout(hd, x, y, w, "TILT", buf, "deg", tilt > 20 ? PLHD_BAD : PLHD_INK); y += 30;
    snprintf(buf, sizeof buf, "%.3f", wn); plhd_readout(hd, x, y, w, "ANGULAR RATE", buf, "rad/s", wn > 0.4f ? PLHD_WARN : PLHD_INK); y += 36;
    DrawLine((int)x, (int)y - 6, (int)(x + w), (int)y - 6, PLHD_LINE);
    float prop0 = s->m0 * 0.22f; // display scale: share of initial mass usable as propellant
    float used = s->m0 - s->mass;
    snprintf(buf, sizeof buf, "%.0f", used); plhd_readout(hd, x, y, w, "PROPELLANT USED", buf, "kg", PLHD_INK); y += 26;
    plhd_bar(x, y, w, used / fmaxf(prop0, 1), PLHD_ACC); y += 14;
    snprintf(buf, sizeof buf, "%.0f", 100 * s->throttle); plhd_readout(hd, x, y, w, "MAIN ENGINE", buf, "%", PLHD_INK); y += 26;
    plhd_bar(x, y, w, s->throttle, (Color){255, 196, 120, 255}); y += 14;
    if (s->has_health && (s->main_health < 0.999f || s->rcs_health < 0.999f)) {
        snprintf(buf, sizeof buf, "%.0f / %.0f", 100 * s->main_health, 100 * s->rcs_health);
        plhd_readout(hd, x, y, w, "HEALTH  MAIN / RCS", buf, "%", PLHD_WARN);
    }
    if (s->has_ext) {
        float fn = sqrtf(s->ext_force[0]*s->ext_force[0] + s->ext_force[1]*s->ext_force[1] + s->ext_force[2]*s->ext_force[2]);
        float tn = sqrtf(s->ext_torque[0]*s->ext_torque[0] + s->ext_torque[1]*s->ext_torque[1] + s->ext_torque[2]*s->ext_torque[2]);
        float ex = px + pw + 12, ey = py, ew = 220;
        DrawRectangleRounded((Rectangle){ex, ey, ew, 104}, 0.08f, 8, PLHD_PANEL);
        plhd_text(hd, "DISTURBANCE", ex + 14, ey + 10, 11, PLHD_MUTED, 0);
        snprintf(buf, sizeof buf, "%.0f", fn); plhd_readout(hd, ex + 14, ey + 26, ew - 28, "FORCE", buf, "N", PLHD_FORCE_C);
        snprintf(buf, sizeof buf, "%.0f", tn); plhd_readout(hd, ex + 14, ey + 50, ew - 28, "TORQUE", buf, "N m", PLHD_TORQUE_C);
        snprintf(buf, sizeof buf, "%.1f", s->misalign_deg); plhd_readout(hd, ex + 14, ey + 74, ew - 28, "MISALIGNMENT", buf, "deg", PLHD_INK);
    }

    // RCS + gimbal (bottom left)
    float bx = 24, by = H - 128, bw2 = 252, bh2 = 84;
    DrawRectangleRounded((Rectangle){bx, by, bw2, bh2}, 0.08f, 8, PLHD_PANEL);
    plhd_text(hd, "RCS", bx + 16, by + 12, 12, PLHD_MUTED, 0);
    const char* corner = "ABCD";
    for (int c = 0; c < 4; c++) {
        float cx = bx + 16 + c * 38;
        char lab[2] = {corner[c], 0}; plhd_text(hd, lab, cx + 9, by + 58, 11, PLHD_MUTED, 0);
        for (int k = 0; k < 4; k++) {
            int on = s->rcs_on[c * 4 + k];
            DrawRectangleRounded((Rectangle){cx + (k % 2) * 13, by + 30 + (k / 2) * 13, 10, 10}, 0.3f, 4, on ? PLHD_ACC : (Color){255, 255, 255, 30});
        }
    }
    float gx = bx + 196, gy = by + 42, gr = 26;
    plhd_text(hd, "GIMBAL", gx - 24, by + 12, 12, PLHD_MUTED, 0);
    DrawRectangleLines((int)(gx - gr), (int)(gy + 4 - gr), (int)(2 * gr), (int)(2 * gr), PLHD_LINE);
    DrawLine((int)(gx - gr), (int)gy + 4, (int)(gx + gr), (int)gy + 4, PLHD_LINE);
    DrawLine((int)gx, (int)(gy + 4 - gr), (int)gx, (int)(gy + 4 + gr), PLHD_LINE);
    float gm = fmaxf(geom->gimbal_angle_max_deg, 1.0f);
    DrawCircle((int)(gx + gr * s->gimbal_yaw_deg / gm), (int)(gy + 4 - gr * s->gimbal_pitch_deg / gm), 4, (Color){255, 196, 120, 255});

    // Landing criteria (top right)
    float rx = W - 252, ry = 20, rw = 228, rh = 112;
    DrawRectangleRounded((Rectangle){rx, ry, rw, rh}, 0.08f, 8, PLHD_PANEL);
    plhd_text(hd, "LANDING CRITERIA", rx + 16, ry + 12, 12, PLHD_MUTED, 0);
    struct { const char* n; float v, tol; } crit[3] = {
        {"XY ERROR", dxy, s->success_xy_tol}, {"ALTITUDE", fabsf(s->r[2]), s->success_z_tol}, {"SPEED", spd, s->success_speed_tol}};
    for (int i = 0; i < 3; i++) {
        float yy = ry + 36 + i * 24; int ok = crit[i].v <= crit[i].tol;
        DrawCircle((int)rx + 21, (int)yy + 7, 4, ok ? PLHD_OK : (Color){255, 255, 255, 50});
        plhd_text(hd, crit[i].n, rx + 32, yy, 12, PLHD_INK, 0);
        snprintf(buf, sizeof buf, "%.1f < %.0f", crit[i].v, crit[i].tol);
        float tw = plhd_text_w(hd, buf, 14, 1);
        plhd_text(hd, buf, rx + rw - 16 - tw, yy - 1, 14, ok ? PLHD_OK : PLHD_MUTED, 1);
    }

    // Top-down map (bottom right)
    float mr = 76, mcx = W - 24 - mr - 12, mcy = H - 24 - mr - 12;
    DrawRectangleRounded((Rectangle){mcx - mr - 12, mcy - mr - 12, 2 * mr + 24, 2 * mr + 24}, 0.08f, 8, PLHD_PANEL);
    float extent = fmaxf(60.0f, dxy * 1.35f);
    extent = powf(10.0f, ceilf(log10f(extent) * 4) / 4);
    float k = mr / extent;
    DrawCircleLines((int)mcx, (int)mcy, mr, PLHD_LINE);
    DrawCircleLines((int)mcx, (int)mcy, fmaxf(2, s->success_xy_tol * k), (Color){120, 210, 236, 160});
    DrawLine((int)(mcx - mr), (int)mcy, (int)(mcx + mr), (int)mcy, PLHD_LINE);
    DrawLine((int)mcx, (int)(mcy - mr), (int)mcx, (int)(mcy + mr), PLHD_LINE);
    if (hd->trail_len > 1) {
        int start = (hd->trail_len < PLHD_TRAIL) ? 0 : (hd->trail_idx % PLHD_TRAIL);
        for (int i = 1; i < hd->trail_len; i++) {
            Vector3 a = hd->trail[(start + i - 1) % PLHD_TRAIL], b = hd->trail[(start + i) % PLHD_TRAIL];
            Vector2 pa = {mcx + a.x * k, mcy - a.y * k}, pb = {mcx + b.x * k, mcy - b.y * k};
            if (Vector2Distance(pa, (Vector2){mcx, mcy}) < mr && Vector2Distance(pb, (Vector2){mcx, mcy}) < mr)
                DrawLineEx(pa, pb, 1.2f, (Color){255, 196, 120, 120});
        }
    }
    Vector2 lp = {mcx + s->r[0] * k, mcy - s->r[1] * k};
    if (Vector2Distance(lp, (Vector2){mcx, mcy}) < mr) DrawCircleV(lp, 3.5f, (Color){255, 220, 160, 255});
    snprintf(buf, sizeof buf, "± %.0f m", extent);
    plhd_text(hd, "TOP VIEW", mcx - mr, mcy - mr - 4, 11, PLHD_MUTED, 0);
    plhd_text(hd, buf, mcx + mr - plhd_text_w(hd, buf, 11, 0), mcy + mr - 8, 11, PLHD_MUTED, 0);

    // Outcome banner (offline replays)
    if (hd->outcome && s->t >= hd->outcome_t) {
        Color bc = hd->outcome > 0 ? (Color){15, 126, 117, 230} : (Color){185, 82, 52, 230};
        const char* msg = hd->outcome > 0 ? "TOUCHDOWN" : "MISSION FAILED";
        float tw = plhd_text_w(hd, msg, 24, 3) + 48;
        DrawRectangleRounded((Rectangle){(W - tw) / 2, 34, tw, 44}, 0.25f, 8, bc);
        plhd_text(hd, msg, (W - tw) / 2 + 24, 43, 24, WHITE, 3);
    }
    if (hd->hide_help) return;
    // Help
    plhd_text(hd, "drag: orbit   wheel: zoom   F: follow   H: legacy view   U: HUD   V: diagnostics   D: disturbances   P: target marker",
              290, H - 22, 11, (Color){150, 160, 172, 150}, 0);
}

// ── Frame ───────────────────────────────────────────────────────────────────

// Draw one frame of state s with camera cam; fdt is the frame time for effects.
static void plhd_frame(PLHD* hd, Camera3D cam, const PLDrawState* s, const PlanetaryLanding6DOF* geom, float fdt) {
    hd->time += fdt;
    plhd_update_dust(hd, s, fdt, geom->side);
    plhd_contact_puffs(hd, s, geom);
    int from = hd->style, to = hd->style_to; float f = plhd_clampf(hd->fade, 0, 1);
    if (f <= 0 || f >= 1 || from == to) {
        hd->style = f >= 1 ? to : from;
        plhd_draw_scene(hd, cam, s, geom);
        plhd_post(hd);
        BeginDrawing();
        ClearBackground(BLACK);
        plhd_composite(hd);
    } else {   // both styles, blended
        Rectangle src = {0, 0, (float)hd->w, -(float)hd->h};
        hd->style = from; plhd_draw_scene(hd, cam, s, geom); plhd_post(hd);
        BeginTextureMode(hd->mix_a); plhd_composite(hd); EndTextureMode();
        hd->style = to; plhd_draw_scene(hd, cam, s, geom); plhd_post(hd);
        BeginTextureMode(hd->mix_b); plhd_composite(hd); EndTextureMode();
        BeginDrawing();
        ClearBackground(BLACK);
        DrawTextureRec(hd->mix_a.texture, src, (Vector2){0, 0}, WHITE);
        DrawTextureRec(hd->mix_b.texture, src, (Vector2){0, 0}, Fade(WHITE, f * f * (3 - 2 * f)));
    }
    hd->style = from;
    if (hd->hud_lab) plhd_lab_hud(hd, cam, s, geom); else plhd_hud(hd, s, geom);
    EndDrawing();
}

static void plhd_reset_episode(PLHD* hd) {
    hd->n_dust = 0; hd->trail_len = 0; hd->trail_idx = 0; hd->have_prev = 0;
    memset(hd->prev_contact, 0, sizeof(hd->prev_contact));
}
static void plhd_push_trail(PLHD* hd, const float* r) {
    hd->trail[hd->trail_idx % PLHD_TRAIL] = plhd_v3(r);
    hd->trail_idx++; if (hd->trail_len < PLHD_TRAIL) hd->trail_len++;
}

// ── Glue for c_render (interactive window) ─────────────────────────────────

static int plhd_wanted(void) {
    const char* m = getenv("PL_RENDER");
    return !(m && (strcmp(m, "legacy") == 0 || strcmp(m, "0") == 0));
}

static void plhd_attach(Client* c, const PlanetaryLanding6DOF* env) {
    PLHD* hd = plhd_create(env, GetScreenWidth(), GetScreenHeight());
    unsigned int def = rlGetShaderIdDefault();
    if (hd->lit.id == def || hd->terrain.id == def || hd->composite.id == def || !hd->scene.id) {
        TraceLog(LOG_WARNING, "PLHD: GPU/driver lacks the needed GLSL 330 features; using the legacy renderer");
        plhd_destroy(hd); c->hd = NULL; return;
    }
    c->hd = hd;
    // A closer, lower default view than the legacy 80 m (mouse wheel still zooms).
    c->cam_distance = 42.0f; c->cam_elevation = 0.20f;
}

// Returns 1 if the HD renderer drew this step, 0 to fall through to legacy.
static int plhd_c_render(PlanetaryLanding6DOF* env, Client* c) {
    PLHD* hd = (PLHD*)c->hd;
    if (!hd) return 0;
    if (IsKeyPressed(KEY_H)) hd->enabled = !hd->enabled;
    if (!hd->enabled) { hd->have_prev = 0; return 0; }
    if (IsKeyPressed(KEY_F)) c->follow_mode = !c->follow_mode;
    if (IsKeyPressed(KEY_U)) hd->show_hud = !hd->show_hud;
    if (IsKeyPressed(KEY_V)) hd->show_diag = !hd->show_diag;
    if (IsKeyPressed(KEY_P)) hd->show_marker = !hd->show_marker;
    if (IsKeyPressed(KEY_D)) hd->show_pert = !hd->show_pert;
    if (GetScreenWidth() != hd->w || GetScreenHeight() != hd->h) {
        hd->w = GetScreenWidth(); hd->h = GetScreenHeight(); plhd_make_targets(hd);
    }

    PLDrawState cur; plhd_capture(env, &cur);
    float jump = sqrtf((cur.r[0]-hd->prev.r[0])*(cur.r[0]-hd->prev.r[0]) + (cur.r[1]-hd->prev.r[1])*(cur.r[1]-hd->prev.r[1]) + (cur.r[2]-hd->prev.r[2])*(cur.r[2]-hd->prev.r[2]));
    if (!hd->have_prev || cur.step < hd->last_step || jump > 200.0f) {
        if (cur.step < hd->last_step || jump > 200.0f) plhd_reset_episode(hd);
        hd->prev = cur; hd->have_prev = 1;
    }
    if (cur.step > 0 && cur.step % PL_TRAIL_INTERVAL == 0) plhd_push_trail(hd, cur.r);

    int nsub = (int)plhd_clampf(roundf(env->dt * 60.0f), 1, 8);
    for (int k = 1; k <= nsub; k++) {
        double t0 = GetTime();
        Vector2 mouse = GetMousePosition();
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) { c->is_dragging = true; c->last_mouse = mouse; }
        if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) c->is_dragging = false;
        if (c->is_dragging && IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
            c->cam_azimuth -= (mouse.x - c->last_mouse.x) * 0.005f;
            c->cam_elevation = pl_clip(c->cam_elevation + (mouse.y - c->last_mouse.y) * 0.005f, -0.05f, 1.45f);
            c->last_mouse = mouse;
        }
        float wheel = GetMouseWheelMove();
        if (wheel != 0.0f) c->cam_distance = pl_clip(c->cam_distance - wheel * c->cam_distance * 0.1f, 6.0f, 10000.0f);

        PLDrawState s; plhd_lerp_state(&hd->prev, &cur, (float)k / nsub, &s);
        pl_update_camera(c, (Vector3){s.r[0], s.r[1], s.r[2]});
        // Keep the camera above the (curved) ground.
        float gz = plhd_height(c->camera.position.x, c->camera.position.y) + 1.5f;
        if (c->camera.position.z < gz) c->camera.position.z = gz;
        plhd_frame(hd, c->camera, &s, env, env->dt / nsub);
        double wait = env->dt / nsub - (GetTime() - t0);
        if (wait > 0.0) WaitTime(wait);
        if (WindowShouldClose()) break;
    }
    hd->prev = cur; hd->last_step = cur.step;
    return 1;
}

#endif // PL_RENDER_HD_H
