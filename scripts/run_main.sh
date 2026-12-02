#!/usr/bin/env bash
# Main comparison (Tab. 1) on the 128 evaluation prompts for one backbone and horizon, then evaluation and aggregation.
# Needs the calibration of scripts/calibrate.sh. Usage: bash scripts/run_main.sh self_forcing sf 960   (960 latents ~ 240 s, 240 ~ 60 s)
# Generation of one method at 240 s takes about 8 GPU-hours on an H100; shard across GPUs with SHARD=i/n.
set -euo pipefail
cd "$(dirname "$0")/.."
BB=$1; T=$2; NL=${3:-960}; RUNS=${RUNS:-runs}; SHARD=${SHARD:-0/1}
H=$([[ $NL == 960 ]] && echo 240s || echo 60s)
CAL=$RUNS/calib/${T}_60s.anchor.b0.kap.calib.pt; COL=$RUNS/calib/${T}_dev.color.pt
O=$RUNS/eval/$T
run() {   # $1 = directory name, $2 = preset, rest = --set overrides
  local d=$1 m=$2 sets=(); shift 2
  (( $# )) && sets=(--set "$@")
  python -m ltavg.generate --backbone "$BB" --method "$m" --num_latents "$NL" --idx 0-127 --shard "$SHARD" \
    --out "$O/${d}_$H" "${sets[@]}"
}
run sink sink
run grab grab
run tethercache tethercache grab_fast=true
run freqforcing freqforcing
run tc_kalcal tc_ours calib_path=$CAL kalman_qc=-1                                                      # Kalman tether, all directions
run tc_kalcal_col_t1 tc_ours calib_path=$CAL kalman_qc=-1 grab_pre_kal=True kal_kv=v color_basis=$COL tau=1.0   # ToneTether
[[ $SHARD == 0/1 ]] || { echo "shard $SHARD done; evaluate after all shards finish"; exit 0; }
M="sink grab tethercache freqforcing tc_kalcal tc_kalcal_col_t1"
for m in $M; do
  python -m eval.metrics --videos "$O/${m}_$H" --out "$O/${m}_$H/metrics.jsonl"
  python -m eval.color_drift --videos "$O/${m}_$H"
  python -m eval.color_drift --videos "$O/${m}_$H" --de2000
done
python -m eval.novelty --root "$RUNS" --dirs $(for m in $M; do echo "eval/$T/${m}_$H"; done)
python -m eval.aggregate --root "$O" --methods $(for m in $M; do echo "${m}_$H"; done) --base "tethercache_$H" \
  --keys color_drift de2000 img_drop dynamic flow novelty imaging subject anchoring --out "$O/main_$H.md"
cat "$O/main_$H.md"
