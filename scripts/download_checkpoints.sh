#!/usr/bin/env bash
# Download the released policies into checkpoints/ (264 MB) and verify every file against
# SHA256SUMS: pi_0, pi_S, alpha_0, the ten league landers, the 80 adversaries of the league,
# 8 fresh ones, the 8 of Fig. 10, and the landers and adversaries trained for longer.
#
# Usage: scripts/download_checkpoints.sh [repeats]
# With `repeats`, also the policies of the four repeated leagues into checkpoints/repeats/ (629 MB).
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source deps.lock

get() {  # asset, sha256, folder
    mkdir -p "$3"
    # .release names the archive the folder came from, so that a newer release replaces it.
    if [ "$(cat "$3/.release" 2>/dev/null)" != "$2" ] ||
        ! (cd "$3" && sha256sum --quiet -c SHA256SUMS >/dev/null 2>&1); then
        scripts/fetch_asset.sh "$1" "$2" "$3/release.tar.gz"
        tar xzf "$3/release.tar.gz" -C "$3"
        rm -f "$3/release.tar.gz"
        echo "$2" > "$3/.release"
    fi
    (cd "$3" && sha256sum --quiet -c SHA256SUMS)
    echo "$3/ verified ($(wc -l < "$3/SHA256SUMS") files)"
}

get checkpoints.tar.gz "$CHECKPOINTS_SHA256" checkpoints
if [ "${1:-}" = repeats ]; then
    get checkpoints-repeats.tar.gz "$CHECKPOINTS_REPEATS_SHA256" checkpoints/repeats
fi
