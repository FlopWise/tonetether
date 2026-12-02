#!/usr/bin/env bash
# Prepare Deep Forcing's official code for scripts/df_launch.py: clone it, use this repository's attention module
# (SDPA fallback without flash-attn), link the same Wan base and Self-Forcing weights, and replace the removed
# torchvision.io.write_video. Usage: bash scripts/setup_deepforcing.sh <directory for Deep Forcing>
set -euo pipefail
cd "$(dirname "$0")/.."
D=${1:?target directory}
M=$(cd "${LTAVG_MODELS:-models}" && pwd)
[[ -d $D ]] || git clone -q https://github.com/cvlab-kaist/DeepForcing.git "$D"
git -C "$D" log --oneline -1
cp wan/modules/attention.py "$D/wan/modules/attention.py"
ln -sfn "$M/wan_models" "$D/wan_models"
mkdir -p "$D/checkpoints"
ln -sfn "$M/checkpoints/self_forcing_dmd.pt" "$D/checkpoints/self_forcing_dmd.pt"
sed -i 's/^\(\s*\)print(f"current_timestep/\1pass  # print(f"current_timestep/' "$D/pipeline/causal_inference.py" || true
cp scripts/df_write_video.py "$D/df_write_video.py"
sed -i 's/^from torchvision.io import write_video$/from df_write_video import write_video/' "$D/inference.py"
echo DF-READY
