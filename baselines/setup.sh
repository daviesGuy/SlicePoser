#!/usr/bin/env bash
# Fetch the Needles & Haystacks code that baselines/ runs, at the commits it was written against.
#
#   bash baselines/setup.sh             the two repositories
#   bash baselines/setup.sh --weights   also the released LoFTR-S2V checkpoint, 116 MB
#   bash baselines/setup.sh --env       also a virtual environment with their dependencies,
#                                       on top of the Python that runs SlicePoser ($PYTHON, or python)
#
# Everything lands in baselines/third_party/, which git ignores.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HERE/third_party"

DATASET_COMMIT=4a5d8055cfce57705fc90760af633ef2427ae552
BASELINES_COMMIT=3f33ffa13c7372532e8cf48f5a9085c7d8aa8a58
WEIGHTS_URL=https://media.githubusercontent.com/media/xaf-cv/NH-RS2V-baselines/$BASELINES_COMMIT/weights/wacv_2025.ckpt
WEIGHTS_SHA256=21d66c9bbb20dd1c41757a5c71d0db63b0439fc8e5fd16edc4a76e2ed20bcd58

clone_at() {
    # Clone xaf-cv/<name> once, then pin its working tree to <commit>.
    local name="$1" commit="$2" dir="$DEST/$1"
    if [ ! -d "$dir/.git" ]; then
        GIT_LFS_SKIP_SMUDGE=1 git clone --quiet "https://github.com/xaf-cv/$name.git" "$dir"
    fi
    GIT_LFS_SKIP_SMUDGE=1 git -C "$dir" checkout --quiet --detach "$commit"
    echo "$name at $(git -C "$dir" rev-parse HEAD)"
}

fetch_weights() {
    # Download the released checkpoint once, then check it against the hash their repository records.
    local ckpt="$DEST/weights/wacv_2025.ckpt"
    mkdir -p "$DEST/weights"
    if [ ! -f "$ckpt" ]; then
        curl --fail --location --silent --show-error --output "$ckpt" "$WEIGHTS_URL"
    fi
    echo "$WEIGHTS_SHA256  $ckpt" | sha256sum --check --quiet
    echo "weights at $ckpt"
}

build_env() {
    # A venv on top of SlicePoser's Python: it reads those packages in place and holds only the extra ones.
    local py="${PYTHON:-python}"
    if [ ! -x "$DEST/venv/bin/python" ]; then
        "$py" -m venv --system-site-packages "$DEST/venv"
    fi
    # Hold every installed package at its version, so pip fails rather than shadow one.
    "$py" -m pip list --format=freeze > "$DEST/constraints.txt"
    mkdir -p "$DEST/tmp"
    TMPDIR="$DEST/tmp" "$DEST/venv/bin/python" -m pip install --quiet --no-cache-dir \
        --disable-pip-version-check -c "$DEST/constraints.txt" -r "$HERE/requirements.txt"
    rm -rf "$DEST/tmp"
    echo "environment at $DEST/venv"
}

mkdir -p "$DEST"
clone_at NH-RS2V-dataset "$DATASET_COMMIT"
clone_at NH-RS2V-baselines "$BASELINES_COMMIT"

for option in "$@"; do
    case "$option" in
        --weights) fetch_weights ;;
        --env) build_env ;;
        *) echo "unknown option: $option" >&2; exit 1 ;;
    esac
done
