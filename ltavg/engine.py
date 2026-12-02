"""Unified KV cache engine: replaces every ``CausalWanSelfAttention.forward``.

Generalizes TetherCache's patched_attention.py (Apache-2.0, by Yu Meng et al.):
fifo / grab memory policies, pluggable editors, absolute / relative RoPE, plus FreqForcing's spectral anchoring
and K/V statistics recording. Same layout as TetherCache::

    [ sink S | memory M | recent R ]

K is stored unrotated and RoPE is applied at read-out according to the rope mode. Self-Forcing calls the generator several times per chunk
(once per denoising step plus a final context pass at timestep=context_noise); every call overwrites
this chunk's slots with its K/V, and the context pass writes the clean K/V.

Order of operations for one chunk:
A. Layout change (first call of the chunk only): append during warm-up; in steady state evict the first
   chunk_frames frames of recent, shift recent left and write the new chunk at its end. fifo immediately moves the evicted frames (through the editor)
   to the end of memory and drops the oldest memory frames, so denoising sees the adjacent history; grab, as in TetherCache,
   holds the evicted frames until the context pass scores them with clean queries and decides whether they enter memory.
B. Write this call's K/V.
C. Context pass: grab admission; FreqForcing anchor collection; statistics recording.
D. Attention read-out (FreqForcing blends in the low-frequency part of the anchor branch in the first freq_steps denoising steps).
"""
from __future__ import annotations

import math
import types
from typing import Optional

import torch

from tethercache.grab import grab_select
from wan.modules.attention import attention

from .config import EngineConfig
from .editors import build_editor, tame


# ---------------------------------------------------------------------------
# RoPE: an arbitrary temporal position per frame
# ---------------------------------------------------------------------------

def rope_frames(x: torch.Tensor, pos: torch.Tensor, h: int, w: int, freqs: torch.Tensor) -> torch.Tensor:
    """x: [B, F*h*w, H, D] (unrotated); pos: [F] temporal position of every frame. Same fp64 complex implementation as causal_rope_apply."""
    b, seq, n, d = x.shape
    c = d // 2
    f = pos.numel()
    assert seq == f * h * w, (seq, f, h, w)
    ft, fh, fw = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    assert int(pos.max()) < ft.shape[0], f"RoPE position {int(pos.max())} exceeds the table length {ft.shape[0]}"
    fr = torch.cat([
        ft[pos.to(ft.device)].view(f, 1, 1, -1).expand(f, h, w, -1),
        fh[:h].view(1, h, 1, -1).expand(f, h, w, -1),
        fw[:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(1, seq, 1, -1)
    xc = torch.view_as_complex(x.to(torch.float64).reshape(b, seq, n, -1, 2))
    return torch.view_as_real(xc * fr).flatten(3).type_as(x)


# ---------------------------------------------------------------------------
# state
# ---------------------------------------------------------------------------

class _Global:
    """Shared by the whole pipeline: index of the current denoising step / whether this is the context pass."""

    def __init__(self, context_noise: int, step_list):
        self.context_noise = int(context_noise)
        self.step_list = [int(round(float(t))) for t in step_list]
        self.is_context = False
        self.step_index = -1
        self.reset_static()

    def reset_static(self):
        """static_gate: per-chunk speed summed over layers / number of layers, EMA of the log speed, current gate value and history."""
        self.vel_sum, self.vel_n, self.vel_ema, self.static_gate, self.static_hist = 0.0, 0, None, 1.0, []


class _LayerState:
    def __init__(self, layer: int, cfg: EngineConfig, max_chunks: int):
        self.layer = layer
        self.S, self.M, self.R = cfg.sink, cfg.memory_size(), cfg.recent
        self.K = cfg.budget
        self.max_chunks = max_chunks
        self.reset()

    def reset(self):
        self.slot_frame = None        # [K] global frame index of every slot, -1 = empty
        self.n_frames = 0             # occupied slots (frames)
        self.filled = False
        self.mem_used = 0
        self.pending = None           # grab: (k, v, global_lo, n_frames)
        self.chunk_idx = -1
        self.anc_k, self.anc_v = [], []
        self.ref_acc = None           # trusted=anchor: token sum / sum of squares / count of the anchor frames inside the training window
        self.ref_window = None        # reference refresh: (lo, hi) window of global frame indices; editing pauses while it runs
        self.ref_new = None
        self.ref_refreshed = False
        self.ref_delta = None         # shadow reference: shift of ToneTether's reference per prompt segment [H, D] (set by generate.py at switches)
        self.n_admit = 0
        self.rec = None               # statistics recording buffer
        self.mem_km = None            # grab_raw / grab_pre_kal: frame-mean keys used to score each memory frame [B, n, H, D]
        self.pre_kal_km = None        # grab_pre_kal: frame-mean keys of the frames edited in this call, after TAME and before Kalman
        self.attn_acc = None          # record_attn: per-slot attention mass summed over this chunk's denoising steps
        self.attn_n = 0
        self.prev_v = None            # kal_guard: V of the previous frame, for the frame-to-frame motion energy
        self.mot_ref, self.mot_n, self.mot_ema, self.mot_gate = 0.0, 0, None, 1.0
        self.prev_mu_v = None         # static_gate: mean V written by the previous chunk [H, D]


def _stats(x: torch.Tensor):
    x32 = x.float()
    return x32.mean(dim=(0, 1)), x32.std(dim=(0, 1), unbiased=False)


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------

def engine_forward(self, x, seq_lens, grid_sizes, freqs, block_mask, kv_cache=None, current_start=0, cache_start=None):
    if kv_cache is None:
        # training / non-cached path unchanged
        return self._ltavg_orig_forward(x, seq_lens, grid_sizes, freqs, block_mask, kv_cache, current_start, cache_start)

    cfg: EngineConfig = self.ltavg_cfg
    st: _LayerState = self.ltavg_state
    g: _Global = self.ltavg_global
    b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

    q = self.norm_q(self.q(x)).view(b, s, n, d)
    k = self.norm_k(self.k(x)).view(b, s, n, d)
    v = self.v(x).view(b, s, n, d)

    fs = math.prod(grid_sizes[0][1:]).item()
    h_grid, w_grid = grid_sizes[0][1].item(), grid_sizes[0][2].item()
    cf = s // fs                                   # frames in this chunk
    cur_frame = current_start // fs                # global index of the chunk's first frame
    Kf = st.K
    cap = kv_cache["k"].shape[1]
    assert cap == Kf * fs, f"cache capacity {cap} does not match budget {Kf}x{fs}; call install_engine first"
    S_tok, M_tok, R_tok = st.S * fs, st.M * fs, st.R * fs
    dev = k.device
    if st.slot_frame is None or st.slot_frame.device != dev:
        st.slot_frame = torch.full((Kf,), -1, dtype=torch.long, device=dev)

    assert st.R >= cf, f"recent ({st.R}) must not be smaller than the chunk length ({cf})"
    first_write = (current_start + s) > kv_cache["global_end_index"].item()

    # ----- A. layout change ---------------------------------------------------
    if first_write:
        st.chunk_idx += 1
        if (st.n_frames + cf) <= Kf:
            lo_f = st.n_frames
            st.n_frames += cf
        else:
            if not st.filled:
                _seed_memory(st)
            r0 = st.S + st.M                         # start of recent (frames)
            ev_k = kv_cache["k"][:, r0 * fs:(r0 + cf) * fs].clone()
            ev_v = kv_cache["v"][:, r0 * fs:(r0 + cf) * fs].clone()
            ev_frames = st.slot_frame[r0:r0 + cf].clone()
            if st.R - cf > 0:
                kv_cache["k"][:, r0 * fs:(Kf - cf) * fs] = kv_cache["k"][:, (r0 + cf) * fs:Kf * fs].clone()
                kv_cache["v"][:, r0 * fs:(Kf - cf) * fs] = kv_cache["v"][:, (r0 + cf) * fs:Kf * fs].clone()
                st.slot_frame[r0:Kf - cf] = st.slot_frame[r0 + cf:Kf].clone()
            lo_f = Kf - cf
            if st.M > 0:
                if cfg.memory_policy == "fifo":
                    _admit_fifo(self, kv_cache, st, cfg, ev_k, ev_v, ev_frames, fs)
                else:
                    st.pending = (ev_k, ev_v, ev_frames)
        st.slot_frame[lo_f:lo_f + cf] = torch.arange(cur_frame, cur_frame + cf, device=dev)
        kv_cache["global_end_index"].fill_(current_start + s)
        kv_cache["local_end_index"].fill_((lo_f + cf) * fs)
    lo_tok = kv_cache["local_end_index"].item() - s
    hi_tok = lo_tok + s

    # ----- B. write -------------------------------------------------------------
    k_w, v_w = k, v
    if (g.is_context and cfg.edit_at == "write" and self.ltavg_editor is not None
            and cur_frame + cf - 1 > cfg.anchor_hi):
        k_w, v_w = _edit_write(self, kv_cache, st, cfg, k, v, cur_frame, cf, fs)
    kv_cache["k"][:, lo_tok:hi_tok] = k_w
    kv_cache["v"][:, lo_tok:hi_tok] = v_w

    # ----- C. context pass -----------------------------------------------------
    if g.is_context:
        if cfg.static_gate and st.layer == 0:
            _static_gate_update(g, cfg)
        if not st.filled and hi_tok == cap:
            _seed_memory(st)
        if st.pending is not None and st.filled:
            ev_k, ev_v, ev_frames = st.pending
            st.pending = None
            _admit_grab(self, kv_cache, st, cfg, q, ev_k, ev_v, ev_frames, fs)
        if cfg.freq and len(st.anc_k) < cfg.freq_anchors:
            for j in range(cf):
                gf = cur_frame + j
                if gf < cfg.pretrained_frames and gf % cfg.freq_anchor_stride == 0 and len(st.anc_k) < cfg.freq_anchors:
                    st.anc_k.append(k[:, j * fs:(j + 1) * fs].clone())
                    st.anc_v.append(v[:, j * fs:(j + 1) * fs].clone())
        if cfg.trusted == "anchor" or cfg.memory_policy == "dgrab":
            _accumulate_anchor(st, cfg, k, v, cur_frame, cf, fs)
        if cfg.kal_guard > 0:
            _motion_gate(st, cfg, v, cur_frame, cf, fs)
        if cfg.static_gate:
            _accumulate_velocity(self, st, g, v)
        if cfg.record:
            _record_chunk(st, k, v)

    # ----- D. read-out ----------------------------------------------------------
    n_cached = hi_tok // fs
    cK = kv_cache["k"][:, :hi_tok]
    cV = kv_cache["v"][:, :hi_tok]
    if cfg.rope == "relative":
        kpos = torch.arange(n_cached, device=dev)
        qpos = torch.arange(n_cached - cf, n_cached, device=dev)
    else:
        kpos = st.slot_frame[:n_cached]
        qpos = torch.arange(cur_frame, cur_frame + cf, device=dev)
    rK = rope_frames(cK, kpos, h_grid, w_grid, freqs).type_as(v)
    rQ = rope_frames(q, qpos, h_grid, w_grid, freqs).type_as(v)
    out = attention(rQ, rK, cV)
    if cfg.record and cfg.record_attn and not g.is_context and g.step_index >= 0:
        m = _attn_mass(rQ, rK, fs)
        st.attn_acc = m if st.attn_acc is None or st.attn_acc.numel() != m.numel() else st.attn_acc + m
        st.attn_n = 1 if st.attn_acc is m else st.attn_n + 1

    if (cfg.freq and not g.is_context and 0 <= g.step_index < cfg.freq_steps
            and cur_frame >= cfg.pretrained_frames and st.anc_k):
        out = _freq_fuse(cfg, out, q, k, v, st, cf, h_grid, w_grid, freqs, getattr(self, "ltavg_freqproj", None))

    out = out.flatten(2)
    return self.o(out)


# ---------------------------------------------------------------------------
# memory admission
# ---------------------------------------------------------------------------

def _seed_memory(st: _LayerState):
    st.filled = True
    st.mem_used = st.M


def _accumulate_anchor(st, cfg, k, v, cur_frame, cf, fs):
    for j in range(cf):
        gf = cur_frame + j
        target = None
        if st.ref_window is not None and st.ref_window[0] <= gf <= st.ref_window[1]:
            target = "ref_new"
        elif cfg.anchor_lo <= gf <= cfg.anchor_hi:
            target = "ref_acc"
        if target is not None:
            if getattr(st, target) is None:
                z = lambda: torch.zeros(k.shape[2], k.shape[3], device=k.device)
                setattr(st, target, dict(sk=z(), qk=z(), sv=z(), qv=z(), lk=z(), lv=z(), n=0, nf=0))
            a = getattr(st, target)
            xk = k[:, j * fs:(j + 1) * fs].float()
            xv = v[:, j * fs:(j + 1) * fs].float()
            a["sk"] += xk.sum((0, 1)); a["qk"] += (xk * xk).sum((0, 1))
            a["sv"] += xv.sum((0, 1)); a["qv"] += (xv * xv).sum((0, 1))
            a["lk"] += xk.std(dim=(0, 1), unbiased=False).clamp_min(1e-6).log()
            a["lv"] += xv.std(dim=(0, 1), unbiased=False).clamp_min(1e-6).log()
            a["n"] += xk.shape[0] * xk.shape[1]
            a["nf"] += 1
        if st.ref_window is not None and gf == st.ref_window[1] and st.ref_new is not None:
            st.ref_acc, st.ref_new, st.ref_window = st.ref_new, None, None
            st.ref_refreshed = True


def _motion_gate(st, cfg, v, cur_frame, cf, fs, alpha=0.2):
    """Motion guard: frame-to-frame motion energy of the written chunk e = mean((v_t - v_{t-1})^2 / sigma^2_anchor) (per layer).
    Inside the training window (frame index <= anchor_hi) accumulate the baseline e_ref; then EMA, ratio r = ema / e_ref, gate = clip((r - g)/g, 0, 1), g = kal_guard."""
    frames = [v[:, j * fs:(j + 1) * fs].float() for j in range(cf)]
    prev = [st.prev_v] + frames[:-1] if st.prev_v is not None else frames[:-1]
    cur = frames if st.prev_v is not None else frames[1:]
    st.prev_v = frames[-1]
    if not cur:
        return
    a = st.ref_acc
    if a is None or a["n"] == 0:                     # anchor statistics not started yet (chunk 0): no whitening scale, skip
        return
    var = (a["qv"] / a["n"] - (a["sv"] / a["n"]) ** 2).clamp_min(1e-6)
    d = torch.stack([(c - p) ** 2 for c, p in zip(cur, prev)]).mean((0, 1, 2))          # [H, D]
    e = float((d / var).mean())
    if cur_frame + cf - 1 <= cfg.anchor_hi:
        st.mot_ref, st.mot_n = st.mot_ref + e, st.mot_n + 1
        return
    if st.mot_n == 0:
        return
    ref = st.mot_ref / st.mot_n
    st.mot_ema = e if st.mot_ema is None else (1 - alpha) * st.mot_ema + alpha * e
    g = cfg.kal_guard
    st.mot_gate = min(1.0, max(0.0, (st.mot_ema / max(ref, 1e-12) - g) / g))


def _accumulate_velocity(self, st, g, v, kind="v"):
    """static_gate: energy sum_i (W^T dmu)_i^2 of the change of this layer's written V mean from the previous chunk, in the Kalman eigenbasis (head mean)."""
    mu = v.float().mean(dim=(0, 1))                                          # [H, D]
    if st.prev_mu_v is not None:
        W = self.ltavg_editor.W[kind][st.layer]
        y = torch.einsum("hdi,hd->hi", W, mu - st.prev_mu_v)
        g.vel_sum += float((y * y).sum(-1).mean())
        g.vel_n += 1
    st.prev_mu_v = mu


def _static_gate_update(g, cfg, alpha=0.25):
    """At the start of every context pass (layer 0), update the gate with the previous chunk's mean speed over layers:
    L = EMA(log speed), gate = clip((L - static_lo)/(static_hi - static_lo), 0, 1)."""
    if g.vel_n == 0:
        return
    lv = math.log(max(g.vel_sum / g.vel_n, 1e-12))
    g.vel_sum, g.vel_n = 0.0, 0
    g.vel_ema = lv if g.vel_ema is None else (1 - alpha) * g.vel_ema + alpha * lv
    g.static_gate = min(1.0, max(0.0, (g.vel_ema - cfg.static_lo) / max(cfg.static_hi - cfg.static_lo, 1e-6)))
    g.static_hist.append(round(g.static_gate, 3))


def _trusted(kv_cache, st: _LayerState, cfg: EngineConfig, fs: int):
    """Trusted reference: a token tensor (sink / sink_memory), or (mu, sigma) of the training-window anchor (anchor)."""
    if cfg.trusted == "anchor":
        a = st.ref_acc
        if a is None or st.ref_window is not None:      # refresh in progress: pause editing
            return None, None
        n = a["n"]
        mk, mv = a["sk"] / n, a["sv"] / n
        sk = (a["qk"] / n - mk * mk).clamp_min(0).sqrt().clamp_min(1e-6)
        sv = (a["qv"] / n - mv * mv).clamp_min(0).sqrt().clamp_min(1e-6)
        # third item: mean per-frame log sigma of the anchor frames (for the second-moment Kalman, same definition as the per-frame log sigma_x)
        return (mk, sk, a["lk"] / a["nf"]), (mv, sv, a["lv"] / a["nf"])
    hi = st.S * fs if cfg.trusted == "sink" else (st.S + st.mem_used) * fs
    if hi == 0:
        return None, None
    return kv_cache["k"][:, :hi], kv_cache["v"][:, :hi]


def _edit_frames(self, kv_cache, st, cfg, ek, ev, fs, record=True):
    """Edit the admitted frames one by one; return the edited (k, v). Also record the pre-edit deviation for calibration."""
    editor = self.ltavg_editor
    st.pre_kal_km = None
    if getattr(st, "ref_refreshed", False):
        st.ref_refreshed = False
        if hasattr(editor, "reset_layer"):
            editor.reset_layer(st.layer)
    tk, tv = _trusted(kv_cache, st, cfg, fs)
    if record and cfg.record and tk is not None:
        _record_admit(st, ek, ev, tk, tv)
    if editor is None or tk is None or st.layer not in self.ltavg_layers:
        return ek, ev
    if st.ref_delta is not None and isinstance(tv, tuple):
        tv = (tv[0] + st.ref_delta.to(tv[0]), tv[1], tv[2])
    pool = None
    if cfg.pre_tame > 0:                                  # plug-in mode: first TetherCache's TAME (reference sink+memory)
        hi = (st.S + st.mem_used) * fs
        pool = (kv_cache["k"][:, :hi], kv_cache["v"][:, :hi]) if hi > 0 else None
    nf = ek.shape[1] // fs
    ok, ov, km = [], [], []
    for j in range(nf):
        sk, sv = ek[:, j * fs:(j + 1) * fs], ev[:, j * fs:(j + 1) * fs]
        if pool is not None:
            if "k" in cfg.edit_kv:
                sk = tame(sk, pool[0], cfg.pre_tame, cfg.tame_mode, cfg.tame_std_tau)
            if "v" in cfg.edit_kv:
                sv = tame(sv, pool[1], cfg.pre_tame, cfg.tame_mode, cfg.tame_std_tau)
        if cfg.grab_pre_kal:
            km.append(_frame_kmean(sk, fs))
        ekv = cfg.kal_kv or cfg.edit_kv
        gate = (st.mot_gate if cfg.kal_guard > 0 else 1.0) * (self.ltavg_global.static_gate if cfg.static_gate else 1.0)
        if "k" in ekv:
            ek_ = editor(sk, tk, st.layer, "k")
            sk = ek_ if gate >= 1.0 else (sk.float() + gate * (ek_.float() - sk.float())).to(sk.dtype)
        if "v" in ekv:
            ev_ = editor(sv, tv, st.layer, "v")
            sv = ev_ if gate >= 1.0 else (sv.float() + gate * (ev_.float() - sv.float())).to(sv.dtype)
        ok.append(sk)
        ov.append(sv)
    st.n_admit += nf
    if cfg.grab_pre_kal:
        st.pre_kal_km = torch.cat(km, 1)
    return torch.cat(ok, 1), torch.cat(ov, 1)


def _edit_write(self, kv_cache, st, cfg, k, v, cur_frame, cf, fs):
    """edit_at=write: edit the clean K/V of a new chunk frame by frame before it is written (frames inside the anchor window untouched)."""
    ok, ov = [], []
    for j in range(cf):
        sk, sv = k[:, j * fs:(j + 1) * fs], v[:, j * fs:(j + 1) * fs]
        if cur_frame + j > cfg.anchor_hi:
            sk, sv = _edit_frames(self, kv_cache, st, cfg, sk, sv, fs, record=False)
        ok.append(sk)
        ov.append(sv)
    return torch.cat(ok, 1), torch.cat(ov, 1)


def _admit_fifo(self, kv_cache, st, cfg, ek, ev, ev_frames, fs):
    nf = ev_frames.numel()
    if cfg.edit_at == "admit":
        ek, ev = _edit_frames(self, kv_cache, st, cfg, ek, ev, fs)
    elif cfg.record:
        tk, tv = _trusted(kv_cache, st, cfg, fs)
        if tk is not None:
            _record_admit(st, ek, ev, tk, tv)
    m0, m1 = st.S, st.S + st.M
    keep = st.M - nf
    if keep > 0:
        kv_cache["k"][:, m0 * fs:(m0 + keep) * fs] = kv_cache["k"][:, (m1 - keep) * fs:m1 * fs].clone()
        kv_cache["v"][:, m0 * fs:(m0 + keep) * fs] = kv_cache["v"][:, (m1 - keep) * fs:m1 * fs].clone()
        st.slot_frame[m0:m0 + keep] = st.slot_frame[m1 - keep:m1].clone()
        kv_cache["k"][:, (m0 + keep) * fs:m1 * fs] = ek
        kv_cache["v"][:, (m0 + keep) * fs:m1 * fs] = ev
        st.slot_frame[m0 + keep:m1] = ev_frames
    else:
        kv_cache["k"][:, m0 * fs:m1 * fs] = ek[:, (nf - st.M) * fs:]
        kv_cache["v"][:, m0 * fs:m1 * fs] = ev[:, (nf - st.M) * fs:]
        st.slot_frame[m0:m1] = ev_frames[nf - st.M:]
    st.mem_used = st.M


def _admit_grab(self, kv_cache, st, cfg, q, ek, ev, ev_frames, fs):
    """TetherCache's GRAB: score current memory and evicted frames together, keep the top M; newly admitted frames pass through the editor."""
    S_tok = st.S * fs
    used = st.mem_used
    ex_k = kv_cache["k"][:, S_tok:S_tok + used * fs]
    ex_idx = st.slot_frame[st.S:st.S + used]
    cand_k = torch.cat([ex_k, ek], 1)
    cand_idx = torch.cat([ex_idx, ev_frames], 0)
    if cfg.memory_policy == "dgrab" and st.ref_acc is not None:
        ex_v = kv_cache["v"][:, S_tok:S_tok + used * fs]
        cand_v = torch.cat([ex_v, ev], 1)
        keep_mask = _dgrab_select(self, st, cfg, q, cand_k, cand_v, cand_idx, fs)
    elif cfg.grab_fast:
        n = cand_idx.numel()
        km = None
        if cfg.grab_raw or cfg.grab_pre_kal:
            # memory frames are scored by their pre-edit keys (grab_raw) or pre-Kalman keys (grab_pre_kal); new candidates come from recent and are unedited
            if st.mem_km is None or st.mem_km.shape[1] != used:
                st.mem_km = _frame_kmean(ex_k, fs)
            km = torch.cat([st.mem_km, _frame_kmean(ek, fs)], 1)
        if n <= st.M:
            keep_mask = torch.ones(n, dtype=torch.bool, device=cand_idx.device)
        else:
            s_attn, s_div = _grab_scores(cfg, q, cand_k, cand_idx, fs, km=km)
            keep_mask = torch.zeros(n, dtype=torch.bool, device=cand_idx.device)
            keep_mask[torch.topk((s_attn + cfg.alpha * s_div).mean(0), st.M).indices] = True
    else:
        keep_mask, _ = grab_select(q_chunk=q, candidate_k=cand_k, candidate_frame_indices=cand_idx,
                                   memory_size=st.M, frame_seqlen=fs, alpha=cfg.alpha,
                                   score_temperature=cfg.score_temperature)
    sel = torch.nonzero(keep_mask, as_tuple=False).flatten().tolist()
    if not sel:
        return
    if cfg.memory_policy == "grab" and cfg.grab_fast and (cfg.grab_raw or cfg.grab_pre_kal):
        st.mem_km = km[:, sel]
    new_pos = [p - used for p in sel if p >= used]
    if new_pos:
        sk = torch.cat([ek[:, p * fs:(p + 1) * fs] for p in new_pos], 1)
        sv = torch.cat([ev[:, p * fs:(p + 1) * fs] for p in new_pos], 1)
        if cfg.edit_at == "admit":
            sk, sv = _edit_frames(self, kv_cache, st, cfg, sk, sv, fs)
        edited = {p: j for j, p in enumerate(new_pos)}
        if cfg.memory_policy == "grab" and cfg.grab_fast and cfg.grab_pre_kal:
            # newly admitted frames: scored later by their keys after TAME and before Kalman (the written keys if unedited)
            pk = st.pre_kal_km if st.pre_kal_km is not None else _frame_kmean(sk, fs)
            for jj, p in enumerate(sel):
                if p >= used:
                    st.mem_km[:, jj] = pk[:, edited[p - used]]
    ks, vs, idx = [], [], []
    for p in sel:
        if p < used:
            ks.append(kv_cache["k"][:, S_tok + p * fs:S_tok + (p + 1) * fs].clone())
            vs.append(kv_cache["v"][:, S_tok + p * fs:S_tok + (p + 1) * fs].clone())
        else:
            j = edited[p - used]
            ks.append(sk[:, j * fs:(j + 1) * fs])
            vs.append(sv[:, j * fs:(j + 1) * fs])
        idx.append(cand_idx[p])
    nm = len(ks)
    kv_cache["k"][:, S_tok:S_tok + nm * fs] = torch.cat(ks, 1)
    kv_cache["v"][:, S_tok:S_tok + nm * fs] = torch.cat(vs, 1)
    st.slot_frame[st.S:st.S + nm] = torch.stack(idx)
    if nm < st.M:
        kv_cache["k"][:, S_tok + nm * fs:S_tok + st.M * fs].zero_()
        kv_cache["v"][:, S_tok + nm * fs:S_tok + st.M * fs].zero_()
        st.slot_frame[st.S + nm:st.S + st.M] = -1
    st.mem_used = nm


def _frame_kmean(k, fs):
    """[B, n*fs, H, D] -> per-frame token mean [B, n, H, D] (fp32)."""
    B, L, H, D = k.shape
    return k.float().view(B, L // fs, fs, H, D).mean(2)


def fast_attention_mass(q, cand_k, fs, temperature=1.0, km=None):
    """Mathematically equal to tethercache.grab.attention_mass_score: its frame-level logit is the mean of QK^T/sqrt(D) over (heads, queries, tokens in the frame),
    which by linearity equals mean_h <mean_q q_h, mean_tok k_{c,h}>/sqrt(D). Only frame means are needed; the cost drops from O(L_q L_k D) to O((L_q + L_k) D).
    km: precomputed candidate frame-mean keys (grab_raw uses the pre-edit values)."""
    B, Lq, H, D = q.shape
    qm = q.float().mean(1)                                                  # [B, H, D]
    if km is None:
        km = _frame_kmean(cand_k, fs)                                       # [B, n, H, D]
    logits = torch.einsum("bhd,bnhd->bn", qm, km) / (H * math.sqrt(D))
    return torch.softmax(logits / max(temperature, 1e-6), dim=-1)


def _grab_scores(cfg, q, cand_k, cand_idx, fs, km=None):
    from tethercache.grab import attention_mass_score, temporal_diversity_score
    if cfg.grab_fast:
        s_attn = fast_attention_mass(q, cand_k, fs, temperature=cfg.score_temperature, km=km)  # [B, n]
    else:
        s_attn = attention_mass_score(q, cand_k, fs, temperature=cfg.score_temperature)
    return s_attn, temporal_diversity_score(cand_idx, s_attn)


def _attn_mass(rQ, rK, fs, nq=64):
    """Diagnostics: sample nq equally spaced queries and compute the attention mass of every cached frame (slot) under exact softmax(QK^T/sqrt(D)) [n_frames] (mean over heads and queries)."""
    B, Lq, H, D = rQ.shape
    idx = torch.linspace(0, Lq - 1, nq, device=rQ.device).long()
    lg = torch.einsum("bqhd,bkhd->bhqk", rQ[:, idx].float(), rK.float()) / math.sqrt(D)
    p = torch.softmax(lg, -1)
    return p.view(B, H, nq, rK.shape[1] // fs, fs).sum(-1).mean((0, 1, 2))


def _dgrab_select(self, st, cfg, q, cand_k, cand_v, cand_idx, fs):
    """Drift-aware GRAB: subtract gamma * (drift-energy share of the candidate) from the GRAB score."""
    n = cand_idx.numel()
    if n <= st.M:
        return torch.ones(n, dtype=torch.bool, device=cand_idx.device)
    s_attn, s_div = _grab_scores(cfg, q, cand_k, cand_idx, fs)
    a = st.ref_acc
    ref_k, ref_v = a["sk"] / a["n"], a["sv"] / a["n"]
    mk = cand_k.float().view(cand_k.shape[0], n, fs, *cand_k.shape[2:]).mean((0, 2))        # [n, H, D]
    mv = cand_v.float().view(cand_v.shape[0], n, fs, *cand_v.shape[2:]).mean((0, 2))
    e = self.ltavg_drift(st.layer, mk, mv, ref_k, ref_v)                                     # [n]
    p_drift = e / e.sum().clamp_min(1e-12)
    score = (s_attn + cfg.alpha * s_div).mean(0) - cfg.drift_gamma * p_drift
    keep = torch.zeros(n, dtype=torch.bool, device=score.device)
    keep[torch.topk(score, st.M).indices] = True
    return keep


# ---------------------------------------------------------------------------
# FreqForcing: low-frequency residual injection from the anchor branch
# ---------------------------------------------------------------------------

def _lowpass(cf, h, w, sig_t, sig_xy, device):
    kt = torch.fft.fftfreq(cf, device=device).view(cf, 1, 1)
    ky = torch.fft.fftfreq(h, device=device).view(1, h, 1)
    kx = torch.fft.fftfreq(w, device=device).view(1, 1, w)
    return torch.exp(-kt ** 2 / (2 * sig_t ** 2) - (ky ** 2 + kx ** 2) / (2 * sig_xy ** 2))


def _freq_fuse(cfg, out, q, k, v, st, cf, h, w, freqs, proj=None):
    """proj (freq_basis): project the low-frequency residual per head onto the tone subspace before injecting. The projection acts on channels and commutes with the space-time FFT; proj=None is bit-identical to the original."""
    na = len(st.anc_k)
    fs = h * w
    aK = torch.cat(st.anc_k + [k], 1)
    aV = torch.cat(st.anc_v + [v], 1)
    dev = k.device
    rK = rope_frames(aK, torch.arange(na + cf, device=dev), h, w, freqs).type_as(v)
    rQ = rope_frames(q, torch.arange(na, na + cf, device=dev), h, w, freqs).type_as(v)
    anc = attention(rQ, rK, aV)
    b, s, n, d = out.shape
    lo = out.float().view(b, cf, h, w, n * d)
    an = anc.float().view(b, cf, h, w, n * d)
    Fl = torch.fft.fftn(lo, dim=(1, 2, 3))
    Fa = torch.fft.fftn(an, dim=(1, 2, 3))
    H = _lowpass(cf, h, w, cfg.freq_sigma_t, cfg.freq_sigma_xy, dev)[None, ..., None]
    fused = torch.fft.ifftn(Fl + cfg.freq_lambda * H * (Fa - Fl), dim=(1, 2, 3)).real.view(b, s, n, d)
    if proj is not None:
        # original = lo + lambda r (r: low-frequency residual); subtracting lambda (r - P r) gives lo + lambda P r. Written as a subtraction so that P = I is bit-identical to the original
        r = torch.fft.ifftn(H * (Fa - Fl), dim=(1, 2, 3)).real.view(b, s, n, d)
        fused = fused - cfg.freq_lambda * (r - proj.project(st.layer, r))
    return fused.to(out.dtype)


# ---------------------------------------------------------------------------
# statistics recording
# ---------------------------------------------------------------------------

def _rec_buf(st: _LayerState, n, d, dev):
    if st.rec is None:
        z = lambda: torch.full((st.max_chunks, n, d), float("nan"), device=dev)
        st.rec = {name: z() for name in ("mu_k", "sd_k", "mu_v", "sd_v", "adm_k", "adm_v", "tr_k", "tr_v")}
    return st.rec


def _record_chunk(st, k, v):
    c = st.chunk_idx
    if c >= st.max_chunks:
        return
    rec = _rec_buf(st, k.shape[2], k.shape[3], k.device)
    rec["mu_k"][c], rec["sd_k"][c] = _stats(k)
    rec["mu_v"][c], rec["sd_v"][c] = _stats(v)
    if st.attn_acc is not None:
        # slot attention mass over this chunk's denoising steps (mean) and the current global frame index of every slot
        if "attn" not in rec:
            rec["attn"] = torch.full((st.max_chunks, st.K), float("nan"), device=k.device)
            rec["slot"] = torch.full((st.max_chunks, st.K), float("nan"), device=k.device)
        m = st.attn_acc / st.attn_n
        rec["attn"][c, :m.numel()] = m
        rec["slot"][c] = st.slot_frame.float()
        st.attn_acc, st.attn_n = None, 0


def _record_admit(st, ek, ev, tk, tv):
    c = st.chunk_idx
    if c >= st.max_chunks:
        return
    rec = _rec_buf(st, ek.shape[2], ek.shape[3], ek.device)
    rec["adm_k"][c] = _stats(ek)[0]
    rec["adm_v"][c] = _stats(ev)[0]
    rec["tr_k"][c] = tk[0] if isinstance(tk, tuple) else _stats(tk)[0]
    rec["tr_v"][c] = tv[0] if isinstance(tv, tuple) else _stats(tv)[0]


# ---------------------------------------------------------------------------
# installation
# ---------------------------------------------------------------------------

def install_engine(pipeline, cfg: EngineConfig, max_chunks: int = 400):
    cfg.validate()
    fsl = pipeline.frame_seq_length
    model = pipeline.generator.model
    model.local_attn_size = cfg.budget
    pipeline.local_attn_size = cfg.budget
    g = _Global(getattr(pipeline.args, "context_noise", 0), pipeline.denoising_step_list.tolist())
    _wrap_generator(pipeline, g)
    device = next(model.parameters()).device
    editor = build_editor(cfg, device)
    drift = None
    if cfg.memory_policy == "dgrab" and cfg.drift_basis:
        from .editors import ToneDriftScorer
        drift = ToneDriftScorer(cfg.drift_calib or cfg.calib_path, cfg.drift_basis, device, shrink=cfg.shrink)
    elif cfg.memory_policy == "dgrab":
        from .editors import DriftScorer
        drift = DriftScorer(cfg.drift_calib or cfg.calib_path, device, beta=cfg.drift_beta, shrink=cfg.shrink)
    freqproj = None
    if cfg.freq and cfg.freq_basis:
        from .editors import ToneProjector
        freqproj = ToneProjector(cfg.calib_path, cfg.freq_basis, device, shrink=cfg.shrink)
    layers = cfg.layer_set(len(model.blocks))
    for i, blk in enumerate(model.blocks):
        attn = blk.self_attn
        attn.local_attn_size = cfg.budget
        attn.sink_size = cfg.sink
        attn.max_attention_size = cfg.budget * fsl
        attn.ltavg_cfg = cfg
        attn.ltavg_state = _LayerState(i, cfg, max_chunks)
        attn.ltavg_global = g
        attn.ltavg_editor = editor
        attn.ltavg_drift = drift
        attn.ltavg_freqproj = freqproj
        attn.ltavg_layers = layers
        if not getattr(attn, "_ltavg_patched", False):
            attn._ltavg_orig_forward = attn.forward
            attn.forward = types.MethodType(engine_forward, attn)
            attn._ltavg_patched = True
    pipeline.kv_cache1 = None          # let the pipeline reallocate the cache for the new budget


def _wrap_generator(pipeline, g: _Global):
    gen = pipeline.generator
    gen._ltavg_global = g
    if getattr(gen, "_ltavg_wrapped", False):
        return
    orig = gen.forward

    def wrapped(self, *args, **kwargs):
        ts = kwargs.get("timestep", args[2] if len(args) >= 3 else None)
        gs = self._ltavg_global
        t = int(round(float(ts.flatten()[0].item())))
        gs.is_context = (t == gs.context_noise)
        gs.step_index = gs.step_list.index(t) if (not gs.is_context and t in gs.step_list) else -1
        return orig(*args, **kwargs)

    gen.forward = types.MethodType(wrapped, gen)
    gen._ltavg_wrapped = True


def reset_engine(pipeline):
    for blk in pipeline.generator.model.blocks:
        if getattr(blk.self_attn, "_ltavg_patched", False):
            blk.self_attn.ltavg_global.reset_static()
            blk.self_attn.ltavg_state.reset()
            ed = blk.self_attn.ltavg_editor
            if hasattr(ed, "reset"):
                ed.reset()


def refresh_anchor(pipeline, lo: int, hi: int):
    """Reference refresh: rebuild the anchor statistics in the global frame window [lo, hi]; editing pauses until the window ends, then the new anchor is used and the layer's editor state is reset."""
    for blk in pipeline.generator.model.blocks:
        st = blk.self_attn.ltavg_state
        st.ref_window = (lo, hi)
        st.ref_new = None


def collect_records(pipeline) -> Optional[dict]:
    """Concatenate the per-layer records into {name: [n_chunks, L, H, D] fp16 CPU}."""
    blocks = pipeline.generator.model.blocks
    recs = [blk.self_attn.ltavg_state.rec for blk in blocks]
    if recs[0] is None:
        return None
    n = blocks[0].self_attn.ltavg_state.chunk_idx + 1
    return {name: torch.stack([r[name][:n] for r in recs], 1).half().cpu() for name in recs[0]}
