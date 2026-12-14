#!/usr/bin/env bash
# Build hd_replay, the offline video renderer: the simulator header with five
# render hooks (apply_render_hd.py) + pl_render_hd.h + raylib 5.5 (linked statically).
# Needs `make setup` and one PufferLib build first (build.sh downloads raylib).
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
RAYLIB=${RAYLIB:-../.deps/pufferlib/raylib-5.5_linux_amd64}
mkdir -p build
cp ../ocean/planetary_landing_6dof/planetary_landing_6dof.h pl_render_hd.h pl_render_lab.h build/
python3 apply_render_hd.py build/planetary_landing_6dof.h > /dev/null
gcc -O2 -std=gnu11 hd_replay.c -I build -I "$RAYLIB/include" "$RAYLIB/lib/libraylib.a" \
    -lGL -lX11 -lm -lpthread -ldl -lrt -o build/hd_replay
echo "built render/build/hd_replay"
