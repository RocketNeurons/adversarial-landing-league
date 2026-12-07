#!/usr/bin/env python3
"""Hook the video renderer (pl_render_hd.h) into a copy of planetary_landing_6dof.h.

Render-only change: five small insertions in the header, no physics edits. render/build.sh
runs it on the copy in render/build/ (idempotent, keeps a .bak copy):

    python apply_render_hd.py build/planetary_landing_6dof.h
"""
import re
import shutil
import sys

path = sys.argv[1]
src = open(path, encoding="utf-8").read()
if "pl_render_hd.h" in src:
    print("already patched:", path)
    sys.exit(0)

def must(cond, what):
    if not cond:
        sys.exit(f"anchor not found ({what}): the header changed, update this script")

# 1. Client struct: one opaque pointer for the renderer state.
m = re.search(r"struct Client \{.*?\n\};", src, re.S)
must(m, "struct Client")
block = m.group(0)
hd = "\n    void* hd;             // realistic renderer state (pl_render_hd.h)\n};"
src = src.replace(block, block[:-3] + hd, 1)

# 2. Include the renderer just before make_client (needs Client, pl_update_camera, compute_vref).
anchor = "static Client* make_client(PlanetaryLanding6DOF* env) {"
must(anchor in src, "make_client")
src = src.replace(anchor, '#include "pl_render_hd.h"\n\n' + anchor, 1)

# 3. Window size / resizable when HD is on.
init = 'InitWindow(PL_WIDTH, PL_HEIGHT, "Planetary Landing 6DOF");'
must(init in src, "InitWindow")
src = src.replace(init,
    'int use_hd = plhd_wanted();\n'
    '    int win_w = use_hd ? plhd_getenv_int("PL_RENDER_W", 1280) : PL_WIDTH;\n'
    '    int win_h = use_hd ? plhd_getenv_int("PL_RENDER_H", 720) : PL_HEIGHT;\n'
    '    if (use_hd) SetConfigFlags(FLAG_WINDOW_RESIZABLE);\n'
    '    InitWindow(win_w, win_h, "Planetary Landing 6DOF");', 1)

# 4. Attach at the end of make_client. close_client, which hd_replay.c calls, detaches it.
start = src.index(anchor)
ret = src.index("    return client;\n}\n", start)
src = src[:ret] + "    if (use_hd) plhd_attach(client, env);\n" + src[ret:]
end = src.index("    return client;\n}\n", start) + len("    return client;\n}\n")
close = ("\nstatic void close_client(Client* client) {\n"
         "    if (client->hd) plhd_destroy((PLHD*)client->hd);\n"
         "    CloseWindow();\n"
         "    free(client);\n"
         "}\n")
src = src[:end] + close + src[end:]

# 5. c_render: hand over to the HD renderer when it is active.
cr = src.index("static void c_render(PlanetaryLanding6DOF* env) {")
hook = "    Client* c = env->client;\n"
pos = src.index(hook, cr) + len(hook)
handover = ("    if (plhd_c_render(env, c))   // realistic renderer active (H toggles legacy)\n"
            "        return;\n")
src = src[:pos] + handover + src[pos:]

shutil.copy(path, path + ".bak")
open(path, "w", encoding="utf-8").write(src)
print("patched:", path, "(backup: .bak)")
