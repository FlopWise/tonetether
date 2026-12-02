"""Configuration of the unified cache engine.

Cache layout (in latent frames; tokens = frames x frame_seqlen)::

    [ sink S ][ memory M ][ recent R ]      K = S + M + R

* sink: the first S frames, never evicted.
* memory: frames evicted from recent compete for entry according to ``memory_policy`` (fifo = the latest M frames,
  i.e. sink + sliding window; grab = TetherCache's GRAB).
* recent: the latest R frames, FIFO.

When a frame enters memory, ``editor`` edits the statistics of its K/V (none / tame / ours), see editors.py.
``rope``: absolute rotates by the global frame index (Self-Forcing's extrapolation); relative rotates by the order inside the cache
0..n-1 (as in MemRoPE / Infinity-RoPE / TetherCache; positions always stay in the trained range).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class EngineConfig:
    # --- layout ---------------------------------------------------------------
    budget: int = 21
    sink: int = 3
    recent: int = 4
    memory: Optional[int] = None          # default: budget - sink - recent
    memory_policy: str = "fifo"           # fifo | grab | dgrab (drift-aware GRAB)
    rope: str = "relative"                # relative | absolute

    # --- GRAB (TetherCache) --------------------------------------------------
    alpha: float = 0.35
    score_temperature: float = 1.0
    grab_fast: bool = False               # exact GRAB attention mass from frame means (mathematically equal to the original, near-zero cost)
    grab_raw: bool = False                # (needs grab_fast) score memory frames by their unedited keys: selection decoupled from the tether
    grab_pre_kal: bool = False            # (plug-in, needs grab_fast) score memory frames by keys after TAME and before the Kalman tether: same selection rule as TetherCache

    # dgrab: score = attention mass + alpha * temporal diversity - gamma * drift-energy share (drift energy: editors.DriftScorer)
    drift_gamma: float = 1.0
    drift_calib: Optional[str] = None
    drift_beta: float = 1.0
    drift_basis: Optional[str] = None     # directed dgrab: drift energy only from the whitened value deviation inside the tone subspace ||Q^T W^T (mu_v - mu_ref)||^2 (keys ignored)

    # --- editor ---------------------------------------------------------------
    editor: str = "none"                  # none | tame | ours
    tau: float = 0.35                     # edit strength (TAME's tau; the overall factor of ours)
    edit_kv: str = "kv"                   # what to edit: k | v | kv
    edit_at: str = "admit"                # admit: edit a frame when it enters memory (as TetherCache); write: edit every new chunk before the context pass writes it
    trusted: str = "sink_memory"          # trusted reference: sink | sink_memory | anchor (frozen statistics of frames anchor_lo..anchor_hi inside the training window)
    pre_tame: float = 0.0                 # >0: first apply TetherCache's TAME (tau=pre_tame, reference sink+memory), then the editor corrects the residual drift (ours as a plug-in)
    tame_mode: str = "full"               # TAME (editor=tame or pre_tame): full | mean (align means only) | std (align standard deviations only)
    kal_kv: Optional[str] = None          # plug-in mode: the editor (Kalman) acts only on k / v; None = same as edit_kv (TAME still follows edit_kv)
    kal_tau_k: float = -1.0               # >=0: separate Kalman strength for K (V keeps tau); <0 = same as tau
    tame_std_tau: float = -1.0            # >=0: separate strength for TAME's std alignment (mean keeps tau); <0 = same as tau (original)
    kal_guard: float = 0.0                # >0: motion guard. The tether is off when the frame-to-frame motion energy of written frames (V, whitened by the anchor variance, EMA)
                                          #     is below kal_guard times its level inside the training window, fully on above 2*kal_guard, linear in between
    static_gate: bool = False             # static gate (needs gain=kalman): speed of the written mean, log sum (W^T dmu_v)^2 (mean over layers and heads, EMA)
    static_lo: float = 4.9                #     <= static_lo: Kalman off (static scene, same as TetherCache); >= static_hi: fully on; linear in between;
    static_hi: float = 6.0                #     thresholds from development prompts: static segments median ~4.8, moving segments ~6.4 (AUC 0.85)
    anchor_lo: int = 3
    anchor_hi: int = 20
    # ours: calibration file (written by analysis/calibrate.py), see editors.py
    calib_path: Optional[str] = None
    gain: str = "wiener"                  # wiener | gev | pca (hard subspace projection) | kalman | identity (reduces to mean-only TAME)
    beta: float = 1.0                     # content weight of Wiener / Kalman: G_beta = Sigma_d (Sigma_d + beta Sigma_c)^{-1}
    shrink: float = 0.05                  # shrinkage of Sigma_c (towards tr/D * I), see editors.gev_decomp
    kalman_q: float = 1.0                 # Kalman: Q = q * Sigma_d / n_ref
    kalman_nref: float = 100.0
    kalman_qc: float = 0.0                # content random-walk rate: Q_c = qc * Sigma_c' / n_ref; >0 splits persistent deviation qlambda:qc between drift and content; <0 uses the calibrated per-layer kappa
    kalman_accept: float = 0.0            # >0: accept a content jump when NIS/D exceeds this value for kalman_accept_n consecutive frames
    kalman_accept_n: int = 3
    kalman_std: bool = False              # also run a Kalman tether on the drift of per-channel log sigma (needs *_ls in the calibration file)
    tau_std: float = 1.0
    kalman_rank: int = 0                  # >0: correct only the top-r generalized eigendirections (largest lambda, drift-dominated); omega=0 elsewhere
    color_basis: Optional[str] = None     # ToneTether: keep only the tone subspace of the Kalman correction (Q from analysis/color_subspace.py; V only)
    color_omega: bool = True              #     still multiply by omega (drift share) inside the subspace; False = pull fully back to the anchor there
    kal_filter: str = "kalman"            # estimator: kalman; proj = no filtering, use the current deviation y (not 'none': --set parses it as None); ema = fixed-gain kal_ema
                                          #     exponential moving average; wiener = static Wiener gain lambda/(lambda+beta) times y. The last three use no omega and no jump acceptance
    kal_ema: float = 0.4                  # fixed EMA gain (~ the steady-state Kalman gain 0.35-0.48 under the calibrated kappa)
    kalman_cap: float = 0.0               # >0: cap the correction at whitened energy cap*tr(Lambda) (typical late drift energy of the calibration); the excess is not pulled back
    rank: int = 0                         # subspace dimension k for proj gains; 0 = all
    edit_std: bool = False                # ours: also align standard deviations inside the subspace
    layers: str = "all"                   # layers to act on: "all" or e.g. "0-9,20-29"

    # --- FreqForcing (spectral self-anchoring, re-implementation) ----------------
    freq: bool = False
    freq_anchors: int = 6                 # one frame in three inside the training window, at most 6, then frozen
    freq_anchor_stride: int = 3
    freq_lambda: float = 0.6
    freq_sigma_t: float = 0.125
    freq_sigma_xy: float = 0.125
    freq_steps: int = 2                   # active only in the first 2 denoising steps
    freq_basis: Optional[str] = None      # directed low-frequency injection: project the injected residual per layer and head onto the tone subspace (P = W^{-T} Q Q^T W^T,
                                          #     the least-change projection in the Sigma_c' metric as in Proposition 5.3; W from calib_path) before injecting; Q = I gives the original
    pretrained_frames: int = 21           # training window (latent frames)

    # --- statistics recording ---------------------------------------------------
    record: bool = False                  # record per-chunk K/V mean and std per head and channel on the context pass
    record_attn: bool = False             # (needs record) also record per-slot attention mass at the denoising steps (64 sampled queries, exact softmax) and slot frame indices

    extra: dict = field(default_factory=dict)

    def memory_size(self) -> int:
        return int(self.memory) if self.memory is not None else int(self.budget - self.sink - self.recent)

    def layer_set(self, n_layers: int) -> set:
        if self.layers == "all":
            return set(range(n_layers))
        out = set()
        for part in self.layers.split(","):
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
        return out

    def validate(self) -> None:
        m = self.memory_size()
        assert self.sink >= 0 and self.recent >= 1 and m >= 0, (self.sink, m, self.recent)
        assert self.sink + m + self.recent == self.budget, "budget must equal S+M+R"
        assert self.memory_policy in ("fifo", "grab", "dgrab")
        assert not self.grab_raw or (self.grab_fast and self.memory_policy == "grab"), "grab_raw needs grab_fast and memory_policy=grab"
        assert not self.grab_pre_kal or (self.grab_fast and self.memory_policy == "grab" and not self.grab_raw
                                         and self.edit_at == "admit"), \
            "grab_pre_kal needs grab_fast, memory_policy=grab and edit_at=admit, and excludes grab_raw"
        if self.memory_policy == "dgrab":
            assert self.drift_calib or self.calib_path, "dgrab needs drift_calib"
        assert not self.drift_basis or self.memory_policy == "dgrab", "drift_basis needs memory_policy=dgrab"
        assert not self.freq_basis or (self.freq and self.calib_path), "freq_basis needs freq=True and calib_path (for W)"
        assert self.rope in ("relative", "absolute")
        assert self.editor in ("none", "tame", "ours")
        assert self.trusted in ("sink", "sink_memory", "anchor")
        assert self.edit_kv in ("k", "v", "kv")
        assert self.edit_at in ("admit", "write")
        assert self.gain in ("wiener", "gev", "pca", "kalman", "identity")
        assert not self.static_gate or (self.editor == "ours" and self.gain == "kalman"), "static_gate needs the Kalman editor (it uses its generalized eigenbasis)"
        assert not self.color_basis or (self.editor == "ours" and self.gain == "kalman"), "color_basis needs the Kalman editor"
        if self.editor == "ours" and self.gain != "identity":
            assert self.calib_path, "editor=ours needs calib_path"

    def to_dict(self) -> dict:
        return asdict(self)
