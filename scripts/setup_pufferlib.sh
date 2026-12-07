#!/usr/bin/env bash
# Prepare a PufferLib checkout for this project:
#   1. get PufferLib at the commit pinned in deps.lock: a shallow fetch from GitHub
#      (about 110 MB) or, if that fails or PUFFERLIB_SOURCE=release, the copy kept
#      in this repository's release (with raylib 5.5, so the build downloads nothing),
#   2. apply patches/pufferlib.patch (seeded cohorts, per-lane logs, recurrent
#      resets in the native trainer, allocator and build fixes),
#   3. link our environment folders into its ocean/ and our env configs into
#      its config/, so PufferLib's build.sh and native trainer find them.
#
# Usage: scripts/setup_pufferlib.sh DIR      (run from the repository root)
# Running it again on a prepared DIR only refreshes the links.
set -euo pipefail
ROOT=$(pwd)
DIR=$1
source "$ROOT/deps.lock"

from_github() {
    rm -rf "$DIR"
    git init -q "$DIR"
    git -C "$DIR" remote add origin "$PUFFERLIB_REPO"
    # A fetch that stalls below 1 kB/s for a minute counts as failed.
    GIT_HTTP_LOW_SPEED_LIMIT=1000 GIT_HTTP_LOW_SPEED_TIME=60 \
        git -C "$DIR" fetch -q --depth 1 origin "$PUFFERLIB_COMMIT" &&
        git -C "$DIR" checkout -q --detach FETCH_HEAD
}

from_release() {
    echo "Using the PufferLib copy in release $RELEASE_TAG of $RELEASE_REPO"
    local name="pufferlib-${PUFFERLIB_COMMIT:0:8}.tar.gz"
    "$ROOT/scripts/fetch_asset.sh" "$name" "$PUFFERLIB_SNAPSHOT_SHA256" "$DIR.tar.gz"
    rm -rf "$DIR"
    mkdir -p "$DIR"
    tar xzf "$DIR.tar.gz" -C "$DIR" --strip-components 1
    rm -f "$DIR.tar.gz"
    git init -q "$DIR"     # its own repository, so that git apply patches paths inside it
}

if [ ! -f "$DIR/.patched" ]; then
    if [ "${PUFFERLIB_SOURCE:-github}" = release ] || ! from_github; then
        from_release
    fi
    git -C "$DIR" apply "$ROOT/patches/pufferlib.patch"
    echo "$PUFFERLIB_COMMIT + patches/pufferlib.patch" > "$DIR/.patched"
fi

for env in "$ROOT"/ocean/*; do
    ln -sfn "$env" "$DIR/ocean/$(basename "$env")"
done
for ini in "$ROOT"/configs/env_*.ini; do
    ln -sfn "$ini" "$DIR/config/$(basename "$ini")"
done
echo "PufferLib ready in $DIR"
