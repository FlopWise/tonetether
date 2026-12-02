# Reproduction matrix

Each row of the paper's main table maps to a results file in `results/`, which is the output of `eval.aggregate` (the `.json` next to its `.md`). The expected values below are the means in those files (128 prompts unless noted). A rerun matches them up to sampling noise; the paired intervals in the `*_vs_tc.json` files give the comparison that matters.

| Paper | Backbone, horizon | Command | Result file | Expected (mean ΔE, lower is better) |
|---|---|---|---|---|
| Tab. 1, Self-Forcing 240 s | `self_forcing`, 240 s | `bash scripts/run_main.sh self_forcing sf 960` | `results/main_sf_240s.json`, `results/main_sf_240s_vs_tc.json` | TetherCache 4.67; ToneTether 3.10 (paired −1.58, 95% CI −2.10 to −1.06) |
| Tab. 1, Self-Forcing 60 s | `self_forcing`, 60 s | `bash scripts/run_main.sh self_forcing sf 240` | `results/main_sf_60s.json`, `results/main_sf_60s_vs_tc.json` | TetherCache 4.14; ToneTether 2.96 |
| Tab. 1, Causal Forcing 240 s | `causal_forcing`, 240 s | `bash scripts/run_main.sh causal_forcing cf 960` | `results/main_cf_240s.json`, `results/main_cf_240s_vs_tc.json` | TetherCache 7.46; ToneTether 5.16 (paired −2.30) |
| Tab. 1, Causal Forcing 60 s | `causal_forcing`, 60 s | `bash scripts/run_main.sh causal_forcing cf 240` | `results/main_cf_60s.json`, `results/main_cf_60s_vs_tc.json` | paired −1.74 against TetherCache |
| LongLive (32 prompts) | `longlive`, 240 s | presets `ll_native`, `ll_grab`, `ll_tc`, `ll_ours` with `--backbone longlive` | `results/main_ll.json`, `results/main_ll_vs2.json` | TetherCache 2.04; ToneTether 1.63 |

## Steps

1. Download the weights: `bash scripts/download_models.sh` and `python scripts/download_eval_models.py`.
2. Calibrate once per backbone: `bash scripts/calibrate.sh self_forcing sf`, then `bash scripts/calibrate.sh causal_forcing cf`. About one H100-hour each.
3. Run the main comparison, sharded with `SHARD=i/n` if you have several GPUs. The script generates every method, runs the metrics, and aggregates against TetherCache.
4. Compare the new `main_*.json` with the files above. Paired comparisons are only meaningful on the same GPU model, because PyTorch's CUDA random numbers depend on the card.

## Known gaps

- **LongLive calibration is not scripted.** `scripts/calibrate.sh` covers Self-Forcing and Causal Forcing only. The LongLive tone readout and colour basis (`ll_dev.color.pt`, `ll_60s.anchor.b0.kap.calib.pt`) have to be produced by hand with the same steps. The calibration files themselves are not in the repository.
- **Hardware.** The paper's H100 and RTX 4090 runs are the ones in `results/`. The RTX 3090 sensitivity runs (appendix) are not wrapped in a script.
- **Videos are not included.** Generation writes the videos under `runs/`; they are needed to recompute the metrics but are too large for the repository.
