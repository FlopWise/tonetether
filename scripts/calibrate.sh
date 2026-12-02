#!/usr/bin/env bash
# One-time calibration of ToneTether for a backbone (Sec. 4, "Calibration"):
#   1. 64 untethered sink rollouts of 60 s on calibration prompts 500-563, with K/V statistics recorded;
#   2. Sigma_d, Sigma_c (analysis.calibrate) and the per-layer content rate kappa (analysis.content_rate);
#   3. development rollouts of 240 s on prompts 600-727 (TetherCache and the Kalman tether at tau=0.5), recorded;
#   4. the tone readout and its basis Q (analysis.color_subspace).
# Usage: bash scripts/calibrate.sh self_forcing sf      (or: causal_forcing cf)
# Every generation step can be sharded across GPUs with --shard i/n; existing videos are skipped, so the script can be rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
BB=$1; T=$2; RUNS=${RUNS:-runs}; C=$RUNS/calib
gen() { python -m ltavg.generate --backbone "$BB" "$@"; }
# 1
gen --method sink --num_latents 240 --idx 500-563 --record --out "$C/${T}_sink_60s"
# 2
python -m analysis.calibrate --stats "$C/${T}_sink_60s" --out "$C/${T}_60s.anchor.b0.calib.pt" --ref anchor --across_beta 0
python -m analysis.content_rate --stats "$C/${T}_sink_60s" --calib "$C/${T}_60s.anchor.b0.calib.pt" \
  --out "$RUNS/analysis/content_rate_${T}.json" --write_calib "$C/${T}_60s.anchor.b0.kap.calib.pt"
CAL=$C/${T}_60s.anchor.b0.kap.calib.pt
# 3
gen --method tethercache --num_latents 960 --idx 600-727 --record --set grab_fast=true --out "$RUNS/dev/$T/tc06_240s"
gen --method tc_ours --num_latents 960 --idx 600-727 --record \
  --set calib_path=$CAL kalman_qc=-1 tau=0.5 grab_pre_kal=True --out "$RUNS/dev/$T/tc_kalcal_t05_pk_240s"
# 4
python -m analysis.color_subspace --calib "$CAL" --root "$RUNS/dev/$T" --methods tc06_240s tc_kalcal_t05_pk_240s \
  --out "$RUNS/analysis/color_subspace_${T}.json" --out_basis "$C/${T}_dev.color.pt"
echo "calibration: $CAL   tone basis: $C/${T}_dev.color.pt"
