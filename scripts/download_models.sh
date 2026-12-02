#!/usr/bin/env bash
# Download all generator weights to $LTAVG_MODELS (default ./models) and link the Wan base model to ./wan_models,
# the relative path the upstream code reads. Usage: bash scripts/download_models.sh [hf executable]
set -uo pipefail
cd "$(dirname "$0")/.."
HF=${1:-hf}
M=${LTAVG_MODELS:-models}
mkdir -p "$M"
dl() { echo "== $*"; for i in 1 2 3; do "$HF" download "$@" && return 0; sleep 30; done; echo "FAILED $*"; }
dl Wan-AI/Wan2.1-T2V-1.3B --local-dir "$M/wan_models/Wan2.1-T2V-1.3B"
dl gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt --local-dir "$M"
dl zhuhz22/Causal-Forcing chunkwise/causal_forcing.pt --local-dir "$M/checkpoints/causal_forcing"
dl Efficient-Large-Model/LongLive-1.3B --local-dir "$M/checkpoints/longlive"
# optional: Krea Realtime 14B (generator weights only; configs/krea_14b.yaml)
# dl krea/krea-realtime-video krea-realtime-video-14b.safetensors --local-dir "$M/krea"
[[ -e wan_models ]] || ln -s "$M/wan_models" wan_models
echo DOWNLOAD-DONE
