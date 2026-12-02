#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for reproducible ML data supply
# chains - every source pinned by revision or checksum - for its clients. If
# your team needs expertise in training data provenance then you can procure
# our services by sending an email to info@swedishembedded.com.
#
# Fetch every external source the recipes read into DATA_DIR (default: data),
# each at a pinned revision or checksum, as plain exports with no .git:
#   openalpr-benchmarks/   openalpr/benchmarks endtoend/ + REVISION (the benchmark: never trained on)
#   train-detector-br/     openalpr/train-detector br/ (labelled Brazilian plate crops)
#   backgrounds/           openalpr/train-detector raw-neg/ (photographs without plates)
#   openimages-plates/     keremberke/license-plate-object-detection (Open Images, CC BY 4.0) train/ valid/ test/
# Usage: scripts/fetch-data.sh [DATA_DIR]
set -euo pipefail

DATA=${1:-data}
BENCH_REV=9790ed20d475be1e940a7e2a3f492a97c2ebed9b
DETECTOR_REV=1bd54b452c5fad1d7b5717a339664c85fefc4481
HF_REPO=keremberke/license-plate-object-detection
HF_REV=a51194c739991abb50ac8afe14704aa99a66cf51
declare -A HF_SHA256=(
  [train]=d44bf42f2a46e3df0d88f98311d6bca0eaadbaa0958aa41b629e1c101baddb14
  [valid]=2ec44d2f6d418a5ad30783bccd2d1883b45aca3baa02843ae5d2421796fe0c01
  [test]=8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026
)

mkdir -p "$DATA/.src"

# A pinned revision of a GitHub repository, cloned once into the cache.
checkout() { # url rev dir
  if [ ! -d "$3/.git" ]; then git clone -q "$1" "$3"; fi
  git -C "$3" fetch -q origin "$2" 2>/dev/null || true
  git -C "$3" -c advice.detachedHead=false checkout -q "$2"
  test "$(git -C "$3" rev-parse HEAD)" = "$2"
}

# Export `path` of the checkout at `rev` into `dest` (replaced).
export_tree() { # checkout rev path dest
  rm -rf "$4.tmp" && mkdir -p "$4.tmp"
  git -C "$1" archive "$2" "$3" | tar -x -C "$4.tmp"
  rm -rf "$4" && mv "$4.tmp/$3" "$4" && rm -rf "$4.tmp"
}

checkout https://github.com/openalpr/benchmarks "$BENCH_REV" "$DATA/.src/benchmarks"
rm -rf "$DATA/openalpr-benchmarks" && mkdir -p "$DATA/openalpr-benchmarks"
export_tree "$DATA/.src/benchmarks" "$BENCH_REV" endtoend "$DATA/openalpr-benchmarks/endtoend"
echo "$BENCH_REV" > "$DATA/openalpr-benchmarks/REVISION"

checkout https://github.com/openalpr/train-detector "$DETECTOR_REV" "$DATA/.src/train-detector"
export_tree "$DATA/.src/train-detector" "$DETECTOR_REV" br "$DATA/train-detector-br"
export_tree "$DATA/.src/train-detector" "$DETECTOR_REV" raw-neg "$DATA/backgrounds"

for split in train valid test; do
  zip="$DATA/.src/openimages-$split.zip"
  if [ ! -f "$zip" ] || ! echo "${HF_SHA256[$split]}  $zip" | sha256sum -c --quiet; then
    curl -fsSL -o "$zip" "https://huggingface.co/datasets/$HF_REPO/resolve/$HF_REV/data/$split.zip"
  fi
  echo "${HF_SHA256[$split]}  $zip" | sha256sum -c --quiet
  rm -rf "$DATA/openimages-plates/$split" && mkdir -p "$DATA/openimages-plates/$split"
  (cd "$DATA/openimages-plates/$split" && unzip -q "$OLDPWD/$zip")
done
echo "fetched into $DATA"
