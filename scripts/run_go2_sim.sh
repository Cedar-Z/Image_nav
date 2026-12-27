#!/usr/bin/env bash
set -euo pipefail
GS_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
module=go2_gs_image_nav.gsnav.live_sim
args=()
for arg in "$@"; do
    if [[ "$arg" == --checked-start ]]; then
        module=go2_gs_image_nav.experiments.start_ready
    elif [[ "$arg" == --confirm-start ]]; then
        module=go2_gs_image_nav.experiments.start_confirm
    else
        args+=("$arg")
    fi
done
exec bash "$GS_ROOT/scripts/python.sh" -m "$module" "${args[@]}"
