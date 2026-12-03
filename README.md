# ToneTether: Lowering Drift Without Freezing in Long Autoregressive Video Generation

Code for the paper *ToneTether: Lowering Drift Without Freezing in Long Autoregressive Video Generation* (Runguo Li, Yusen Wang, Haotong Luan, Aizierjiang Aiersilan, Dezhen Lu, Hechuan Shen). The paper is not yet public; the arXiv link will be added here when it is. It contains:

- a unified KV-cache engine for few-step autoregressive video diffusion models. It covers the rolling cache, attention sinks, block-relative RoPE, GRAB / TetherCache, FreqForcing, the Kalman tether and ToneTether, and reproduces Self-Forcing and TetherCache bit-exactly;
- the calibration of ToneTether: drift and content statistics, the content rate and the tone readout;
- the evaluation on the drift axis (image-quality drop, colour drift) and the progression axis (dynamic degree, flow, novelty, VLM prompt following, scripted tone changes);
- the analyses behind Sec. 3 and the appendix of the paper.

## Layout

| Path | Content |
| --- | --- |
| `ltavg/engine.py` | cache engine (sink / memory / recent, fifo / grab, absolute / relative RoPE, FreqForcing, statistics recording, shadow reference) |
| `ltavg/editors.py` | TAME, linear tethers, the Kalman tether (Eq. 7) and ToneTether (Eq. 8) |
| `ltavg/presets.py`, `ltavg/config.py` | method presets and all options (`--set key=value`) |
| `ltavg/generate.py` | generation entry point |
| `ltavg/df_plugin.py`, `scripts/df_launch.py` | ToneTether as a plug-in on Deep Forcing's official code |
| `analysis/` | calibration and the analyses of the paper (see below) |
| `eval/` | metrics, VLM judgements and paired aggregation |
| `tests/` | equivalence and consistency checks |
| `prompts/` | MovieGen prompts, 48 prompt-switch scripts, 96 tone scripts with expected directions, shadow-clip prompts |
| `wan/`, `pipeline/`, `utils/`, `tethercache/`, `configs/`, `demo_utils/` | upstream code (see `NOTICE`) |

## Installation

Python 3.12, CUDA 13.0 and [uv](https://docs.astral.sh/uv/) (tested on RTX 3090 / 4090, A6000, H100 and B200; flash-attn is not needed).

```bash
uv sync
source .venv/bin/activate
bash scripts/download_models.sh              # generator weights -> ./models, links ./wan_models
python scripts/download_eval_models.py       # DINO, CLIP, LAION aesthetic head, RAFT, MUSIQ
```

All commands run from the repository root. Weights are read from `$LTAVG_MODELS` (default `./models`) and outputs go to `runs/` by convention.

## Calibration (once per backbone)

```bash
bash scripts/calibrate.sh self_forcing sf
bash scripts/calibrate.sh causal_forcing cf
```

This writes `runs/calib/<bb>_60s.anchor.b0.kap.calib.pt`, which holds Sigma_d, Sigma_c and kappa, and `runs/calib/<bb>_dev.color.pt`, the tone readout and basis Q. Calibration uses 64 untethered 60 s rollouts on prompts 500–563, about one H100-hour. The readout uses two sets of 240 s development rollouts on prompts 600–727. No evaluation prompt is used. The readout predicts nearly as well from 32 development prompts (`--idx 600-631` in step 3 of the script).

## Generation

```bash
# ToneTether on TetherCache (the method of Tab. 1), 240 s, evaluation prompts 0-127
python -m ltavg.generate --backbone self_forcing --method tc_ours --num_latents 960 --idx 0-127 \
  --out runs/eval/sf/tc_kalcal_col_t1_240s \
  --set calib_path=runs/calib/sf_60s.anchor.b0.kap.calib.pt kalman_qc=-1 grab_pre_kal=True kal_kv=v \
        color_basis=runs/calib/sf_dev.color.pt tau=1.0
```

`--num_latents 240` gives 60 s. `--shard i/n` splits the prompts across GPUs. `--record` stores the K/V statistics. Every run writes `run.<shard>.json` with its full configuration, and existing videos are skipped.

| Paper | `--method` | `--set` |
| --- | --- | --- |
| Self Forcing (rolling) | `vanilla` | |
| Sink (abs. / rel. RoPE) | `sink_abs` / `sink` | |
| Deep sink | `deep_sink` | |
| Deep Forcing | official code, `scripts/df_launch.py` | |
| FIFO + TAME, GRAB | `fifo_tame`, `grab` | |
| TetherCache | `tethercache` | `grab_fast=true` (exact statistics-space GRAB, identical videos) |
| FreqForcing (re-implementation) | `freqforcing` | `freq_lambda=0.6` (default) |
| Kalman tether, all directions | `tc_ours` | `calib_path=... kalman_qc=-1` |
| ToneTether | `tc_ours` | `calib_path=... kalman_qc=-1 grab_pre_kal=True kal_kv=v color_basis=... tau=1.0` |
| ToneTether on sink / GRAB | `tc_ours` | ToneTether options with `pre_tame=0.0`, plus `memory_policy=fifo grab_pre_kal=False` for the sink |
| LongLive (native / TetherCache / ours) | `ll_native` / `ll_tc` / `ll_ours` | `--backbone longlive` |
| Tab. 2 controls | `tc_ours` | `color_basis=` from `analysis.color_controls` (random / top-5 / L\*a\*b\*), `kal_filter=ema`, `kalman_q=0.05`, `static_gate=True`, ... |

## Main results (Tab. 1)

```bash
bash scripts/run_main.sh self_forcing sf 960     # 240 s; 240 for 60 s
bash scripts/run_main.sh causal_forcing cf 960
```

The script generates the main methods, runs `eval.metrics` (image quality, aesthetics, subject consistency, dynamic degree, flow, anchoring), `eval.color_drift` (ΔE, ΔE00) and `eval.novelty`, and aggregates them with paired bootstrap intervals against TetherCache (`eval.aggregate`). `analysis.holm` applies the Holm correction of the main comparison.

The commands, the result files and the expected values for every row are listed in `docs/reproduce.md`. The aggregated results used on the project page are in `results/`.

## Prompt switches and scripted tone changes (Sec. 2, 5)

```bash
# prompt switches: 48 three-segment scripts, 60 s
python -m ltavg.generate --method <preset> --num_latents 243 --switch_file prompts/switch48.jsonl --idx 0-47 --out runs/switch/sf/<name>
python -m eval.vlm_follow --videos runs/switch/sf/<name> --switch_file prompts/switch48.jsonl
python -m eval.metrics --videos runs/switch/sf/<name> --switch_file prompts/switch48.jsonl --out runs/switch/sf/<name>/metrics.jsonl
# tone scripts: 96 scripts with 248 expected directions
python -m ltavg.generate --method <preset> --num_latents 243 --switch_file prompts/tone_switch96.jsonl --idx 0-95 --out runs/tone/sf/<name>
python -m analysis.tone_retention --videos runs/tone/sf/<name> --script prompts/tone_switch96.jsonl --out runs/analysis/tone_ret96/<name>.jsonl
python -m analysis.tone_summary --dir runs/analysis/tone_ret96 --methods tc06 tc_kalcal_col_t1 ... --ref tc06
# shadow reference: 5 s shadow clips with the same noise and an empty cache, then ToneTether tethered to their tone
python -m ltavg.generate --method sink --num_latents 21 --record --switch_file prompts/tone_switch96_shadow.jsonl --idx 0-287 --out runs/tone_shadow/sf
python -m ltavg.generate --method tc_ours --num_latents 243 --switch_file prompts/tone_switch96.jsonl --idx 0-95 \
  --ref_delta_dir runs/tone_shadow/sf --set <ToneTether options> --out runs/tone/sf/tc_kalcal_col_t1_tgt
python -m analysis.shadow_target --shadow runs/tone_shadow/sf --open runs/tone/sf/tc06 --ret runs/analysis/tone_ret96 ...
```

## Analyses

| Paper | Command |
| --- | --- |
| F1–F3, Fig. 2 | `python -m analysis.drift_structure --stats runs/calib/sf_sink_60s --out runs/analysis/drift_sf` |
| F4 (spectral radius, bootstrap) | `python -m analysis.slow_modes --stats runs/calib/sf_sink_60s --out runs/analysis/slow_modes_sf.json --boot 200` |
| F5, tone readout | `python -m analysis.color_subspace ...` (in `scripts/calibrate.sh`); sample size and transfer: `analysis.readout_stability` |
| Injection under a fixed memory | `analysis.correction_dynamics` |
| Post-hoc colour correction | `python -m analysis.posthoc_color --src <dir> --out <dir> --mode full\|ema [--gamma ...]` |
| Trade-off against the post-hoc shift | `analysis.tone_tradeoff` |
| Calibration sensitivity | `analysis.calibrate --first/--max_files`, `analysis.content_rate`, `analysis.carry_basis` |
| Still-frame / loop controls, novelty checks | `analysis.degenerate`, `analysis.perturb`, `analysis.switch_novelty` |
| VLM match vs anchoring | `analysis.vlm_anchor`, `eval.late_fidelity`, `eval.vlm_pairwise` |
| Structural drift | `eval.vlm_artifacts`, `analysis.tone_curves`, `analysis.structural_drift` |
| Late image-quality statistics | `analysis.tone_stats` |
| FreqForcing strength curve | `analysis.freq_front` |
| Latency | `python -m tests.test_fast_grab --latency 240` |

## Tests

```bash
python -m tests.test_content_walk     # content-walk Kalman filter = scalar filter on the level (CPU)
python -m tests.test_engine_equiv     # engine vs upstream Self-Forcing and TetherCache, bit-exact (GPU)
python -m tests.test_fast_grab        # exact statistics-space GRAB vs the original
python -m tests.test_pre_tame         # ToneTether with tau=0 equals TetherCache bit-exactly
python -m tests.test_color_basis      # tone basis Q = I equals the untruncated Kalman tether
```

## License

Apache-2.0 (see `LICENSE`); upstream code keeps its notices (see `NOTICE`).
