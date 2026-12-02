"""Two changes to Deep Forcing (official code, deep sink 10 + participative compression), installed into its inference.py by scripts/df_launch.py:

  * fresh_cache: rebuild the KV cache before every video. When the official script generates several videos in one process it only resets global/local_end_index,
    so the RoPE base frames of the sink and top-C (sink_base_abs_start_frame / topc_base_abs_start_frame), win_q etc. carry over from the previous video,
    and from the second video on the sink is shifted in time by about one video length. Rebuilding consumes no random numbers; the first video is bit-identical.
  * tone: ToneTether as a plug-in. Before every compression (_mkv_prune_cache), frames appearing for the first time in the candidate region [sink, T - R) (just left the recent window,
    clean context-pass V, true frame indices) pass frame by frame through KalmanEditor (V only; V carries no RoPE), and tokens later selected into top-C keep the correction;
    sink and recent are untouched, the same semantics as 'correct on admission to memory' in our engine. Anchor = frames anchor_lo..anchor_hi of the cache at the first compression
    (before the sink frame indices are rewritten by RoPE compensation); these frames are not corrected. Calibration and tone basis are Self-Forcing's (same weights).
"""
from __future__ import annotations

import torch

from .config import EngineConfig
from .editors import build_editor
from .presets import PRESETS, parse_value

FS = 1560      # tokens per frame (480x832)


def tone_cfg(sets):
    """ToneTether config: the tc_ours preset without TAME (Deep Forcing does not use TetherCache), then key=value overrides."""
    kw = dict(PRESETS["tc_ours"], pre_tame=0.0)
    for kv in sets:
        k, _, v = kv.partition("=")
        kw[k] = parse_value(v)
    known = EngineConfig.__dataclass_fields__.keys()
    return EngineConfig(**{k: v for k, v in kw.items() if k in known})


class ToneTether:
    def __init__(self, cfg, device):
        self.cfg, self.editor = cfg, build_editor(cfg, device)
        self.reset()

    def reset(self):
        self.editor.reset()
        self.ref, self.done, self.n_edit = {}, {}, 0

    def on_prune(self, layer, V, labels, sink_tokens, R):
        """V: [1, T, H, D] (source of the compression, edited in place); labels: [1, T] frame index of every token."""
        cfg, T = self.cfg, V.shape[1]
        lab = labels[0]
        if layer not in self.ref:
            x = [V[:, lab == f].float() for f in range(cfg.anchor_lo, cfg.anchor_hi + 1)]
            x = torch.cat([t for t in x if t.shape[1] == FS], 1)
            mu, sd = x.mean((0, 1)), x.std((0, 1), unbiased=False).clamp_min(1e-6)
            self.ref[layer] = (mu, sd, sd.log())
            self.done[layer] = cfg.anchor_hi
        cand = lab[sink_tokens:T - R]
        new = torch.unique(cand[cand > self.done[layer]]).tolist()
        for f in new:
            pos = torch.nonzero(cand == f).flatten() + sink_tokens
            assert pos.numel() == FS, (layer, f, pos.numel())
            V[:, pos] = self.editor(V[:, pos], self.ref[layer], layer, "v")
            self.n_edit += 1
        if new:
            self.done[layer] = max(new)


def install(pipeline, fresh_cache=True, tone_sets=None):
    """pipeline: Deep Forcing's CausalInferencePipeline (called at the end of its __init__). Returns the ToneTether (None when disabled)."""
    import wan.modules.causal_model as cm           # module of the Deep Forcing repository (cwd = its root)

    tone = None
    if tone_sets:
        tone = ToneTether(tone_cfg(tone_sets), torch.device("cuda"))
        cur = [None]
        for i, blk in enumerate(pipeline.generator.model.blocks):
            blk.self_attn.register_forward_pre_hook(lambda m, a, i=i: cur.__setitem__(0, i))
        orig = cm._mkv_prune_cache

        def prune(kv_cache, keep_lists, protect_lists, sink_tokens, *a, source_v=None, source_abs=None, **k):
            if source_v is not None and source_abs is not None:
                assert source_v.shape[0] == 1, "batch size 1 only"
                R = min(kv_cache["win_q"].shape[1], source_v.shape[1])
                tone.on_prune(cur[0], source_v, source_abs, sink_tokens, R)
            return orig(kv_cache, keep_lists, protect_lists, sink_tokens, *a, source_v=source_v, source_abs=source_abs, **k)

        cm._mkv_prune_cache = prune
    run = type(pipeline).inference

    def inference(self, *a, **k):
        if fresh_cache:
            self.kv_cache1 = None
        if tone is not None:
            tone.reset()
        out = run(self, *a, **k)
        if tone is not None:
            print(f"[df_plugin] ToneTether: corrected {tone.n_edit} frame-layers in this video", flush=True)
        return out

    pipeline.inference = inference.__get__(pipeline)
    return tone
