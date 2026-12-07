r"""Blender (Cycles) studio render of the lander for Fig. 1.

Writes vehicle.png and vehicle_proj.json:

    blender -b --factory-startup --python vehicle_scene.py -- vehicle.png \
        --res 1400x1250 --transparent 1 --view -55,15 --ortho 16.5 \
        --proj vehicle_proj.json

Blender 5.0 with an NVIDIA GPU (OptiX). Options: --res WxH, --samples N (128),
--transparent 1 (no background, figures/scripts/fig_vehicle.py puts the image
on white), --view azimuth,elevation (deg), --ortho scale (m) and --key light
power (W). --proj writes the image coordinates of the points that
fig_vehicle.py annotates. RCS nozzles are drawn as small bells pointing along
their exhaust.
"""
import json
import math
import sys

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
OUT = argv[0]


def arg(name, default):
    return argv[argv.index(name) + 1] if name in argv else default


RES = tuple(int(v) for v in arg("--res", "1600x1200").split("x"))
SAMPLES = int(arg("--samples", "128"))
PROJ = arg("--proj", None)
S = 1.0
scene = bpy.context.scene
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)

COLORS = {"random": (0.08, 0.63, 0.51), "attack": (0.42, 0.28, 0.66), "league": (0.79, 0.25, 0.18)}


def srgb_to_lin(c):
    return tuple(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c)


def material(name, base, metallic=0.0, rough=0.5, emit=None, strength=0.0, alpha=1.0, coat=0.0):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    p = nt.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*base, 1.0)
    p.inputs["Metallic"].default_value = metallic
    p.inputs["Roughness"].default_value = rough
    p.inputs["Coat Weight"].default_value = coat
    if emit is not None:
        p.inputs["Emission Color"].default_value = (*emit, 1.0)
        p.inputs["Emission Strength"].default_value = strength
    if alpha < 1.0:
        p.inputs["Alpha"].default_value = alpha
    return m


def emission(name, color, strength):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def new_obj(name, bm, mats, smooth=False):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    if smooth:
        for poly in me.polygons:
            poly.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def bm_box(bm, x0, x1, y0, y1, z0, z1, mi=0):
    vs = [bm.verts.new((x, y, z)) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        face = bm.faces.new([vs[i] for i in f])
        face.material_index = mi


def bm_cyl(bm, p0, p1, r0, r1, n=14, mi=0, cap=True):
    p0, p1 = Vector(p0), Vector(p1)
    d = (p1 - p0).normalized()
    u = d.orthogonal().normalized()
    w = d.cross(u)
    ring0, ring1 = [], []
    for k in range(n):
        t = 2 * math.pi * k / n
        o = u * math.cos(t) + w * math.sin(t)
        ring0.append(bm.verts.new(p0 + o * r0))
        ring1.append(bm.verts.new(p1 + o * r1))
    for k in range(n):
        f = bm.faces.new((ring0[k], ring0[(k + 1) % n], ring1[(k + 1) % n], ring1[k]))
        f.material_index = mi
    if cap:
        f = bm.faces.new(ring0[::-1])
        f.material_index = mi
        f = bm.faces.new(ring1)
        f.material_index = mi


# Lander in body axes (m), the 16 RCS units in simulator order.
H, LEG, SPREAD = 2.0, 1.5, 4.0
CORNERS = {"A": (H, H, H), "B": (-H, -H, H), "C": (H, -H, H), "D": (-H, H, H)}
LATERAL = {"A": 0, "B": 1, "C": 1, "D": 0}
UNIT_POS, UNIT_DIR = [], []
for c in "ABCD":
    for s in (1, -1):
        v = [0, 0, 0]
        v[LATERAL[c]] = s
        UNIT_POS.append(CORNERS[c])
        UNIT_DIR.append(v)
    for s in (1, -1):
        UNIT_POS.append(CORNERS[c])
        UNIT_DIR.append([0, 0, s])

M_BODY = material("body", (0.78, 0.79, 0.81), 0.35, 0.38, coat=0.4)
M_FOIL = material("foil", (0.80, 0.56, 0.20), 1.0, 0.33)
M_DARK = material("dark", (0.05, 0.055, 0.06), 0.6, 0.45)
M_LEG = material("leg", (0.55, 0.57, 0.60), 0.8, 0.35)
M_FAIL = emission("failed", srgb_to_lin((1.0, 0.13, 0.12)), 18.0)


def plume_material():
    m = bpy.data.materials.new("plume")
    nt = m.node_tree
    nt.nodes.remove(nt.nodes["Principled BSDF"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 2.2
    nt.links.new(sep.outputs["Z"], pw.inputs[0])
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*srgb_to_lin((1.0, 0.72, 0.42)), 1)
    em.inputs["Strength"].default_value = 4.0
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(pw.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


M_PLUME = plume_material()


def body_material(key, alpha):
    c = srgb_to_lin(COLORS[key])
    base = tuple(0.55 * 0.62 + 0.45 * x for x in c)
    m = material(f"body_{key}_{alpha:.2f}", base, 0.35, 0.36, alpha=alpha, coat=0.4)
    return m


def lander_mesh(name, failed=(), key=None, alpha=1.0):
    """Lander in body axes (m): 4 m cube, foil skirt, engine bell, four legs,
    RCS pods (failed ones glow red)."""
    bm = bmesh.new()
    # Upper body, foil skirt and engine bell.
    bm_box(bm, -H, H, -H, H, -H + 0.9, H, mi=0)
    bm_box(bm, -H * 1.01, H * 1.01, -H * 1.01, H * 1.01, -H, -H + 0.9, mi=1)
    bm_cyl(bm, (0, 0, -H), (0, 0, -H - 1.1), 0.55, 1.05, mi=2)
    for sx in (-1, 1):
        for sy in (-1, 1):
            hip = (sx * H * 0.92, sy * H * 0.92, -H + 0.6)
            foot = (sx * SPREAD, sy * SPREAD, -H - LEG)
            bm_cyl(bm, hip, foot, 0.12, 0.10, n=8, mi=3)
            bm_cyl(bm, (sx * H * 0.92, sy * H * 0.92, -H - 0.1), foot, 0.08, 0.08, n=8, mi=3)
            bm_cyl(bm, (foot[0], foot[1], foot[2] + 0.12), (foot[0], foot[1], foot[2]), 0.55, 0.55,
                   n=12, mi=3)
    for c, p in CORNERS.items():
        bm_box(bm, p[0] - 0.35, p[0] + 0.35, p[1] - 0.35, p[1] + 0.35, p[2] - 0.35, p[2] + 0.35,
               mi=2)
    for i in failed:
        p, d = Vector(UNIT_POS[i]), Vector(UNIT_DIR[i])
        # Failed nozzle, glowing.
        bm_cyl(bm, p + d * 0.35, p + d * 0.95, 0.30, 0.42, n=10, mi=4)
    body = body_material(key, alpha) if key else M_BODY
    if alpha < 1.0:
        mats = ([body]
                + [m if m in (M_FAIL,) else _faded(m, alpha) for m in (M_FOIL, M_DARK, M_LEG)]
                + [M_FAIL])
        return bm, [mats[0], mats[1], mats[2], mats[3], M_FAIL]
    return bm, [body, M_FOIL, M_DARK, M_LEG, M_FAIL]


_FADED = {}


def _faded(m, alpha):
    k = (m.name, round(alpha, 2))
    if k not in _FADED:
        c = m.copy()
        c.name = f"{m.name}_{alpha:.2f}"
        c.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = alpha
        _FADED[k] = c
    return _FADED[k]


def place(name, r, q, failed, throttle, ghost, key=None, alpha=1.0):
    bm, mats = lander_mesh(name, failed, key, alpha)
    ob = new_obj(name, bm, mats)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Quaternion(q)
    ob.location = Vector(r)
    ob.scale = (S, S, S)
    if throttle > 0.05:
        pb = bmesh.new()
        bm_cyl(pb, (0, 0, -H - 1.1), (0, 0, -H - 1.1 - 4.0 * throttle), 0.95, 0.35, n=16, mi=0,
               cap=False)
        pl = new_obj(name + "_plume", pb, [M_PLUME])
        pl.parent = ob
        pl.visible_shadow = False
    ob["ghost"] = ghost
    return ob


# The scene: the lander with all 16 nozzles and its plume, a floor, three area
# lights and an orthographic camera.
M_NOZ = material("nozzle", (0.12, 0.13, 0.15), 0.7, 0.35)
M_NOZ_V = material("nozzle_v", (0.42, 0.44, 0.48), 0.7, 0.35)
bm, mats = lander_mesh("lander")
ob = new_obj("lander", bm, mats)
nb = bmesh.new()
for i, (p, d) in enumerate(zip(UNIT_POS, UNIT_DIR)):
    p, d = Vector(p), Vector(d)
    # The exhaust leaves opposite to the force on the vehicle.
    ex = -d
    bm_cyl(nb, p + ex * 0.33, p + ex * 0.85, 0.13, 0.27, n=14, mi=0 if d.z == 0 else 1)
nozzles = new_obj("nozzles", nb, [M_NOZ, M_NOZ_V])
pb = bmesh.new()
bm_cyl(pb, (0, 0, -H - 1.1), (0, 0, -H - 1.1 - 2.4), 0.95, 0.3, n=20, mi=0, cap=False)
plume = new_obj("plume", pb, [M_PLUME])
# Floor: seamless white with a soft contact shadow.
fb = bmesh.new()
bm_box(fb, -60, 60, -60, 60, -H - LEG - 0.12, -H - LEG - 0.02)
floor = new_obj("floor", fb, [material("floor", (0.92, 0.925, 0.93), 0.0, 0.85)])
floor.is_shadow_catcher = True
w = bpy.data.worlds.new("world")
scene.world = w
w.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35


def area(name, loc, size, power, color=(1, 1, 1)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.size = size
    ld.energy = power
    ld.color = color
    o = bpy.data.objects.new(name, ld)
    scene.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()


area("key", (-13, -6, 13), 7, float(arg("--key", "1100")), (1.0, 0.97, 0.93))
area("rim", (12, 9, 8), 6, 650, (0.85, 0.92, 1.0))
area("fill", (14, -10, 3), 10, 60, (1.0, 1.0, 1.0))
cam = bpy.data.cameras.new("cam")
cam.type = "ORTHO"
cam.ortho_scale = float(arg("--ortho", "15.5"))
co = bpy.data.objects.new("cam", cam)
scene.collection.objects.link(co)
scene.camera = co
az, el = (float(v) for v in arg("--view", "-55,24").split(","))
dv = Vector((math.cos(math.radians(el)) * math.cos(math.radians(az)),
             math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))))
tgt = Vector((0, 0, -0.9))
co.location = tgt + dv * 40
co.rotation_euler = (-dv).to_track_quat("-Z", "Y").to_euler()
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()
for dev in prefs.devices:
    dev.use = dev.type == "OPTIX"
scene.cycles.device = "GPU"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPTIX"
scene.render.resolution_x, scene.render.resolution_y = RES
scene.render.film_transparent = bool(int(arg("--transparent", "0")))
try:
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    pass
scene.render.filepath = OUT
bpy.ops.render.render(write_still=True)
if PROJ:
    pts = {"corner_" + c: list(p) for c, p in CORNERS.items()}
    pts.update({f"unit_{i}": list(Vector(p) - Vector(d) * 0.9)
                for i, (p, d) in enumerate(zip(UNIT_POS, UNIT_DIR))})
    pts["engine"] = [0, 0, -H - 1.1]
    pts["foot"] = [SPREAD, -SPREAD, -H - LEG]
    pts["body"] = [H, 0, 0.6]
    pts["foot2"] = [-SPREAD, -SPREAD, -H - LEG]
    pts["com"] = [0, 0, 0]
    for i, (pp, dd) in enumerate(zip(UNIT_POS, UNIT_DIR)):
        pts[f"u{i}_p"] = list(Vector(pp) + Vector(dd) * 0.45)
        pts[f"u{i}_q"] = list(Vector(pp) + Vector(dd) * 1.9)
    k = 1 / math.sqrt(3)
    pts["diag_a"] = [-6.2 * k] * 3
    pts["diag_b"] = [6.2 * k] * 3
    for j, nm in enumerate("xyz"):
        e = [0.0, 0.0, 0.0]
        e[j] = 1.8
        pts[f"axis_{nm}"] = [-6.5 + e[0], -6.5 + e[1], -H - LEG + e[2]]
    pts["axis_o"] = [-6.5, -6.5, -H - LEG]
    pts["plume"] = [0, 0, -H - 2.6]
    json.dump({k: list(world_to_camera_view(scene, co, Vector(v)))[:2] for k, v in pts.items()},
              open(PROJ, "w"))
print("DONE", OUT)
