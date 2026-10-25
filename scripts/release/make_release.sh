#!/bin/bash
# Builds release/influence-{linux,windows}-x64 archives in Docker. Usage: scripts/release/make_release.sh <model.bin.gz>
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <model.bin.gz>" >&2; exit 2; }
MODEL_PATH=$(realpath "$1")
[ -f "$MODEL_PATH" ] || { echo "$1: no such file" >&2; exit 1; }
cd "$(dirname "$0")/../.."
MODEL=$(basename "$MODEL_PATH")
WORK=${WORK:-$PWD/release/work}
mkdir -p release "$WORK"
docker build -q -t influence-release scripts/release >/dev/null
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/work -e CARGO_HOME=/work/cargo-home -e MODEL="$MODEL" \
  -v "$PWD":/src:ro -v "$MODEL_PATH":/model.bin.gz:ro -v "$WORK":/work -v "$PWD/release":/out influence-release bash /src/scripts/release/build.sh
