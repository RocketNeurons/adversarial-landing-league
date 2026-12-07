#!/usr/bin/env bash
# Download one file of this repository's release (RELEASE_REPO and RELEASE_TAG in deps.lock)
# and check its sha256. Large downloads sometimes break off, so it tries three times.
#
# Usage: scripts/fetch_asset.sh NAME SHA256 OUT
set -euo pipefail
source "$(dirname "$(realpath "$0")")/../deps.lock"
NAME=$1
SHA=$2
OUT=$3
URL="https://github.com/$RELEASE_REPO/releases/download/$RELEASE_TAG/$NAME"
for attempt in 1 2 3; do
    rm -f "$OUT"
    # curl for the public release, the GitHub CLI for a private copy of the repository
    curl -fsSL -o "$OUT" "$URL" ||
        gh release download "$RELEASE_TAG" -R "$RELEASE_REPO" -p "$NAME" -O "$OUT" --clobber ||
        true
    if [ -f "$OUT" ] && echo "$SHA  $OUT" | sha256sum --quiet -c >/dev/null 2>&1; then
        exit 0
    fi
    echo "$NAME: download incomplete (attempt $attempt of 3)"
done
rm -f "$OUT"
exit 1
