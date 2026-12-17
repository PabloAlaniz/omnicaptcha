#!/usr/bin/env bash
# Generates a labelled CAPTCHA dataset in parallel shards.
#
# Usage: ./generate.sh FAMILY OUT_DIR COUNT [SEED] [WORKERS]
#
# Each worker writes COUNT / WORKERS images to OUT_DIR/shard-NN with its own
# labels.csv and the seed SEED + NN, so a dataset is fully described by
# (FAMILY, COUNT, SEED, WORKERS). Library versions are pinned in each
# generator's Dockerfile.
set -euo pipefail

usage="usage: generate.sh FAMILY OUT_DIR COUNT [SEED] [WORKERS]"
family=${1:?$usage}
out_dir=${2:?$usage}
count=${3:?$usage}
seed=${4:-0}
workers=${5:-4}
here=$(cd "$(dirname "$0")" && pwd)

# Family name -> generator directory and build arguments.
build_args=()
case "$family" in
    securimage) context=securimage; build_args=(--build-arg SECURIMAGE_VERSION=3.6.6) ;;
    securimage-3.6.8) context=securimage; build_args=(--build-arg SECURIMAGE_VERSION=3.6.8) ;;
    gregwar | dchest | lepture | kaptcha | svgcaptcha | chinese) context=$family ;;
    *)
        echo "Unknown family: $family" >&2
        echo "Known families: securimage securimage-3.6.8 gregwar dchest lepture kaptcha svgcaptcha chinese" >&2
        exit 2
        ;;
esac

image="omnicaptcha-generator:${family}"
if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker build ${build_args[@]+"${build_args[@]}"} -t "$image" "$here/$context"
fi

mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)
per_shard=$((count / workers))

pids=()
for ((i = 0; i < workers; i++)); do
    shard=$(printf 'shard-%02d' "$i")
    mkdir -p "$out_dir/$shard"
    docker run --rm --user "$(id -u):$(id -g)" -v "$out_dir/$shard:/data" "$image" \
        --count="$per_shard" --out=/data --seed="$((seed + i))" 2>/dev/null &
    pids+=("$!")
done

for pid in "${pids[@]}"; do
    wait "$pid"
done

echo "Wrote $((per_shard * workers)) $family images to $out_dir"
