#!/usr/bin/env bash
# Download the released policies into checkpoints/ (190 MB) and verify every file against
# SHA256SUMS: pi_0, pi_S, alpha_0, the ten league landers, the 84 adversaries of the league
# and its audits, and the 8 long-trained adversaries of Fig. 10.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source deps.lock
mkdir -p checkpoints
if ! (cd checkpoints && sha256sum --quiet -c SHA256SUMS >/dev/null 2>&1); then
    scripts/fetch_asset.sh checkpoints.tar.gz "$CHECKPOINTS_SHA256" checkpoints/release.tar.gz
    tar xzf checkpoints/release.tar.gz -C checkpoints
    rm -f checkpoints/release.tar.gz
fi
(cd checkpoints && sha256sum --quiet -c SHA256SUMS)
echo "checkpoints/ verified ($(ls checkpoints/adversaries | wc -l) adversaries)"
