"""Statistical edits of a frame's K/V when it enters memory.

Every editor sees two sets of statistics: the per-head, per-channel mean mu_x (and std sigma_x) of the candidate frame x,
and mu_T (and sigma_T) of the trusted pool T. Deviation delta = mu_x - mu_T.

* TAME (TetherCache): x' = (1-tau) x + tau * AdaIN(x; T), the same for every direction and channel.
* ours: correct only the part of delta judged to be drift, x' = x - tau * G delta, with one DxD matrix G per (layer, K/V, head):
    - wiener: G = Sigma_d (Sigma_d + Sigma_c)^{-1}, the MMSE estimate of drift under a linear-Gaussian model;
    - gev / pca: G = orthogonal projection onto the top-k generalized eigenvectors (Sigma_d v = lambda Sigma_c v) / principal components of Sigma_d;
    - identity: G = I, i.e. mean-only TAME.
  With ``edit_std`` the standard deviation is also pulled by tau towards the trusted pool inside the same subspace (gev / pca).
Sigma_d and Sigma_c come from analysis/calibrate.py.
"""
from __future__ import annotations

from typing import Optional

import torch


def _stats(x):
    """x: [B, L, H, D] -> per-head, per-channel mean and std [H, D] (fp32, over batch and tokens); (mu, sigma) is returned as is."""
    if isinstance(x, tuple):
        return x[0], x[1]
    x32 = x.float()
    return x32.mean(dim=(0, 1)), x32.std(dim=(0, 1), unbiased=False).clamp_min(1e-6)


def tame(x: torch.Tensor, trusted: torch.Tensor, tau: float, mode: str = "full", tau_std: float = -1.0) -> torch.Tensor:
    """mode: full = TetherCache's AdaIN (mean and std pulled towards the trusted pool); mean = align means only; std = align stds only (means unchanged)."""
    # full uses exactly the operation order of tethercache/tame.py (bf16 rounding differences are amplified autoregressively)
    mu_x, sd_x = _stats(x)
    mu_t, sd_t = _stats(trusted)
    x32 = x.float()
    x_norm = (x32 - mu_x) / sd_x
    if tau_std >= 0 and mode == "full":
        # mean pulled by tau, std by tau_std: x' = mu_x + [(1-tau_s) + tau_s sigma_t/sigma_x](x - mu_x) + tau (mu_t - mu_x)
        scale = (1.0 - tau_std) + tau_std * sd_t / sd_x
        return (mu_x + scale * (x32 - mu_x) + tau * (mu_t - mu_x)).to(x.dtype)
    if mode == "full":
        x_ada = sd_t * x_norm + mu_t
    elif mode == "mean":
        x_ada = x32 - mu_x + mu_t
    else:
        x_ada = sd_t * x_norm + mu_x
    return ((1.0 - tau) * x32 + tau * x_ada).to(x.dtype)


def gev_decomp(Sd: torch.Tensor, Sc: torch.Tensor, shrink: float):
    """Generalized eigendecomposition (float64): W^T Sigma_c' W = I, W^T Sigma_d W = diag(lambda), lambda descending.

    Sigma_c' = (1-s) Sigma_c + s (tr Sigma_c / D) I shrinks the content covariance. With few calibration samples (64 x 6 chunks) Sigma_c is
    nearly singular in some directions; without shrinkage their lambda is inflated (legitimate change 'corrected' with gain ~1) and fp32 solves become inaccurate.
    Returns W, W^{-T} = Sigma_c' W and lambda, shapes [..., D, D] / [..., D]."""
    Sd, Sc = Sd.double(), Sc.double()
    D = Sc.shape[-1]
    eye = torch.eye(D, dtype=Sc.dtype)
    Sc = (1.0 - shrink) * Sc + shrink * Sc.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * eye
    ce, cv = torch.linalg.eigh(Sc)
    Ci = cv @ torch.diag_embed(ce.clamp_min(1e-12).rsqrt()) @ cv.transpose(-1, -2)
    lam, E = torch.linalg.eigh(Ci @ Sd @ Ci)
    lam, E = lam.flip(-1).clamp_min(0), E.flip(-1)
    W = Ci @ E
    return W, Sc @ W, lam


class SelectiveEditor:
    """ours (static): x' = x - tau * G delta.

    wiener: G_beta = Sigma_d (Sigma_d + beta Sigma_c')^{-1} = W^{-T} diag(lambda/(lambda+beta)) W^T; gev: projection onto the span of the top-k generalized eigenvectors;
    pca: projection onto the top-k principal components of Sigma_d; identity: G = I (isotropic mean-only tether)."""

    def __init__(self, calib_path: Optional[str], gain: str, rank: int, tau: float,
                 edit_std: bool, device, beta: float = 1.0, shrink: float = 0.05):
        self.tau = tau
        self.edit_std = edit_std
        self.gain = gain
        self.G = {}     # kind -> [L, H, D, D]
        self.U = {}     # kind -> [L, H, D, k] (orthonormal basis, gev / pca only)
        if gain == "identity":
            self.G = None
            return
        calib = torch.load(calib_path, map_location="cpu", weights_only=False)
        for kind in ("k", "v"):
            Sd = calib["sigma_d"][kind].double()      # [L, H, D, D]
            Sc = calib["sigma_c"][kind].double()
            D = Sd.shape[-1]
            W, WiT, lam = gev_decomp(Sd, Sc, shrink)
            if gain == "wiener":
                G = WiT @ torch.diag_embed(lam / (lam + beta)) @ W.transpose(-1, -2)
                self.G[kind] = G.float().to(device)
                continue
            if gain == "pca":
                evals, evecs = torch.linalg.eigh(Sd)
                V = evecs.flip(-1)
            else:
                V = W
            k = rank if rank > 0 else D
            Q, _ = torch.linalg.qr(V[..., :k])     # orthonormal basis of the subspace
            self.U[kind] = Q.float().to(device)
            self.G[kind] = (Q @ Q.transpose(-1, -2)).float().to(device)

    def __call__(self, x: torch.Tensor, trusted: torch.Tensor, layer: int, kind: str) -> torch.Tensor:
        mu_x, sd_x = _stats(x)
        mu_t, _ = _stats(trusted)
        delta = mu_x - mu_t                                          # [H, D]
        if self.G is None:
            corr = delta
        else:
            corr = torch.einsum("hde,he->hd", self.G[kind][layer], delta)
        x32 = x.float() - self.tau * corr
        if self.edit_std and kind in self.U and not isinstance(trusted, tuple):
            U = self.U[kind][layer]                                  # [H, D, k]
            y = torch.einsum("blhd,hdk->blhk", x32 - mu_x + self.tau * corr, U)
            sd_y = y.std(dim=(0, 1), unbiased=False).clamp_min(1e-6)
            yt = torch.einsum("blhd,hdk->blhk", trusted.float() - mu_t, U)
            sd_t = yt.std(dim=(0, 1), unbiased=False).clamp_min(1e-6)
            factor = (1.0 - self.tau) + self.tau * sd_t / sd_y       # [H, k]
            x32 = x32 + torch.einsum("blhk,hdk->blhd", y * (factor - 1.0), U)
        return x32.to(x.dtype)


class KalmanEditor:
    """Kalman tether: drift as a state that random-walks slowly with the number of admissions, updated frame by frame.

    d_{n+1} = d_n + w, w ~ (0, Q), Q = q Sigma_d / n_ref; observation delta_n = mu_x - mu_ref = d_n + c_n, c ~ (0, beta Sigma_c').
    Since Q ~ Sigma_d, R ~ Sigma_c' and P_0 = 0, the recursion decouples exactly into D scalar filters in the generalized eigenbasis W:
      z = W^T d, p-_i = p_i + q lambda_i / n_ref, k_i = p-_i / (p-_i + beta), z_i <- z_i + k_i (W^T delta - z)_i, p_i <- (1 - k_i) p-_i,
      d_hat = W^{-T} z. Equivalent to the full-matrix Kalman filter but with scalar operations only, which is numerically stable.
    The gain starts at 0 and grows with p (almost no correction at first); lambda_i sets it per direction. Correction x' = x - tau d_hat. reset() at the start of every video.
    Jump acceptance: when the normalized innovation NIS/D exceeds accept_thr for accept_n consecutive frames, its mean is accepted as a content offset.
    Content walk (qc > 0): legitimate content also evolves, c_{n+1} = c_n + v, v ~ (0, qc Sigma_c'/n_ref). In W coordinates every direction observes the sum of
    two independent random walks; with P_0 = 0 the gain vector stays proportional to (q lambda_i, qc), so this is exactly a scalar filter on the level l = d + c with process noise (q lambda_i + qc)/n_ref,
    whose share omega_i = q lambda_i/(q lambda_i + qc) is the drift: d_hat = W^{-T} diag(omega) z_hat. qc = 0 gives omega = 1, the original model.
    """

    def __init__(self, calib_path, tau, q, n_ref, device, beta=1.0, shrink=0.05, accept_thr=0.0, accept_n=3,
                 std=False, tau_std=1.0, qc=0.0, rank=0, cap=0.0, color_basis=None, color_omega=True, tau_k=-1.0,
                 filt="kalman", ema=0.4):
        calib = torch.load(calib_path, map_location="cpu", weights_only=False)
        # tone subspace (analysis/color_subspace.py): keep only the directions spanned by Q (orthogonal projection in W coordinates); color_omega=False skips omega
        self.Qc, self.color_omega = {}, color_omega
        if color_basis:
            self.Qc = {k: q.float().to(device) for k, q in torch.load(color_basis, map_location="cpu", weights_only=False)["Q"].items()}
        self.tau, self.beta = tau, beta
        assert filt in ("kalman", "proj", "ema", "wiener"), filt
        self.filt, self.ema, self.gw = filt, ema, {}      # estimator: kalman / proj / ema / wiener (see config.kal_filter)
        self.tau_kind = {"k": tau_k if tau_k >= 0 else tau, "v": tau}
        self.accept_thr, self.accept_n = accept_thr, accept_n
        self.W, self.WiT, self.qlam, self.omega = {}, {}, {}, {}
        # correction cap: ||omega * z_hat||^2 <= cap tr(Lambda) in whitened units (tr Lambda = typical late drift energy of the calibration, per layer and head)
        self.cap, self.drift_e = cap, {}
        # second-moment branch: the same diagonal Kalman filter on the drift of per-channel log sigma (calibration: *_ls in analysis/calibrate.py)
        self.std, self.tau_std = std and "sigma_d_ls" in calib, tau_std
        streams = [(kind, "") for kind in ("k", "v")] + ([(kind, "_ls") for kind in ("k", "v")] if self.std else [])
        if qc < 0:
            assert "kappa" in calib, "qc < 0 needs per-layer kappa in the calibration file (analysis/content_rate.py --write_calib)"
        for kind, suf in streams:
            W, WiT, lam = gev_decomp(calib["sigma_d" + suf][kind], calib["sigma_c" + suf][kind], shrink)
            # qc < 0: use the calibrated per-layer kappa (content walk rate inside the training window / drift rate), qc_l = q kappa_l
            qcl = q * calib["kappa"][kind].double()[:, None, None] if qc < 0 else qc
            self.W[kind + suf] = W.float().to(device)
            self.WiT[kind + suf] = WiT.float().to(device)
            self.qlam[kind + suf] = ((q * lam + qcl) / n_ref).float().to(device)
            omega = q * lam / (q * lam + qcl).clamp_min(1e-12)
            if rank > 0:                       # correct only the top-rank directions by lambda (gev_decomp sorts lambda descending)
                omega[..., rank:] = 0.0
            self.omega[kind + suf] = omega.float().to(device)
            self.drift_e[kind + suf] = lam.sum(-1).float().to(device)          # [L, H]
            self.gw[kind + suf] = (lam / (lam + beta)).float().to(device)       # static Wiener gain (kal_filter=wiener)
        self.reset()

    def reset(self):
        self.z = {}
        self.p = {}
        self.off = {}      # accepted content offsets (W coordinates)
        self.run = {}      # innovations above the threshold in a row
        self.n_accept = 0

    def reset_layer(self, layer):
        for kind in ("k", "v", "k_ls", "v_ls"):
            for st in (self.z, self.p, self.off, self.run):
                st.pop((layer, kind), None)

    def _filter(self, key, kind, y, layer):
        """One scalar Kalman step (W coordinates): returns the W-coordinate estimate of d_hat."""
        if key not in self.z:
            self.z[key] = torch.zeros_like(y)
            self.p[key] = torch.zeros_like(y)
        pm = self.p[key] + self.qlam[kind][layer]
        k = pm / (pm + self.beta)
        self.z[key] = self.z[key] + k * (y - self.z[key])
        self.p[key] = (1.0 - k) * pm
        return self.z[key]

    def __call__(self, x, trusted, layer, kind):
        mu_x, sd_x = _stats(x)
        mu_t, _ = _stats(trusted)
        out = x.float()
        if self.std and isinstance(trusted, tuple) and len(trusted) == 3:
            kl = kind + "_ls"
            yl = torch.einsum("hdi,hd->hi", self.W[kl][layer], sd_x.clamp_min(1e-6).log() - trusted[2])
            dl = torch.einsum("hdi,hi->hd", self.WiT[kl][layer], self.omega[kl][layer] * self._filter((layer, kl), kl, yl, layer))
            out = mu_x + (out - mu_x) * torch.exp(-self.tau_std * dl)
        key = (layer, kind)
        W = self.W[kind][layer]                                      # [H, D, D]
        y = torch.einsum("hdi,hd->hi", W, mu_x - mu_t) - self.off.get(key, 0.0)   # W^T δ
        if self.filt != "kalman":
            if self.filt == "proj":
                zd = y
            elif self.filt == "wiener":
                zd = self.gw[kind][layer] * y
            else:                                                          # ema
                self.z[key] = self.z.get(key, torch.zeros_like(y))
                self.z[key] = self.z[key] + self.ema * (y - self.z[key])
                zd = self.z[key]
            return self._apply(out, zd, kind, layer, x.dtype)
        if key not in self.z:
            self.z[key] = torch.zeros_like(y)
            self.p[key] = torch.zeros_like(y)
        pm = self.p[key] + self.qlam[kind][layer]
        S = pm + self.beta
        if self.accept_thr > 0:
            nu = y - self.z[key]
            if float((nu * nu / S).mean()) > self.accept_thr:
                run = self.run.setdefault(key, [])
                run.append(nu)
                if len(run) >= self.accept_n:
                    acc = torch.stack(run).mean(0)
                    self.off[key] = self.off.get(key, 0.0) + acc
                    y = y - acc
                    self.run[key] = []
                    self.n_accept += 1
            else:
                self.run[key] = []
        k = pm / S
        self.z[key] = self.z[key] + k * (y - self.z[key])
        self.p[key] = (1.0 - k) * pm
        zd = self.omega[kind][layer] * self.z[key] if self.color_omega or kind not in self.Qc else self.z[key]
        return self._apply(out, zd, kind, layer, x.dtype)

    def _apply(self, out, zd, kind, layer, dtype):
        """zd: drift estimate in W coordinates (Sigma_c'-whitened) -> project onto the tone subspace (if any), cap, map back and correct."""
        if kind in self.Qc:
            Q = self.Qc[kind][layer]                                       # [H, D, r]
            zd = torch.einsum("hdr,hr->hd", Q, torch.einsum("hdr,hd->hr", Q, zd))
        if self.cap > 0:
            e = (zd * zd).sum(-1, keepdim=True)                            # [H, 1]
            lim = self.cap * self.drift_e[kind][layer][:, None]
            zd = zd * torch.sqrt(lim / e.clamp_min(1e-12)).clamp(max=1.0)
        d_hat = torch.einsum("hdi,hi->hd", self.WiT[kind][layer], zd)
        return (out - self.tau_kind.get(kind, self.tau) * d_hat).to(dtype)


class DriftScorer:
    """Drift-aware memory selection: a frame's drift energy e = sum_i g_i y_i^2, y = W^T (mu_frame - mu_ref), g_i = lambda_i/(lambda_i+beta).

    i.e. the deviation energy in the Sigma_c' metric weighted by the Wiener gain: deviations along high-drift, low-change directions weigh most. K and V are added, heads averaged."""

    def __init__(self, calib_path, device, beta=1.0, shrink=0.05):
        calib = torch.load(calib_path, map_location="cpu", weights_only=False)
        self.W, self.g = {}, {}
        for kind in ("k", "v"):
            W, _, lam = gev_decomp(calib["sigma_d"][kind], calib["sigma_c"][kind], shrink)
            self.W[kind] = W.float().to(device)
            self.g[kind] = (lam / (lam + beta)).float().to(device)

    def __call__(self, layer, mu_k, mu_v, ref_k, ref_v):
        """mu_*: [N, H, D] candidate frame means; ref_*: [H, D] -> [N]."""
        e = 0.0
        for kind, mu, ref in (("k", mu_k, ref_k), ("v", mu_v, ref_v)):
            y = torch.einsum("hdi,nhd->nhi", self.W[kind][layer], mu - ref)
            e = e + (self.g[kind][layer] * y * y).sum(-1).mean(-1)
        return e


class ToneProjector:
    """Directed version: restrict any correction to the tone subspace. Per layer and head P = W^{-T} Q Q^T W^T, the orthogonal projection onto Q in W coordinates and the least-change projection in the Sigma_c' metric
    (Proposition 5.3); Q = I gives P = I. W as in ToneTether (value part of gev_decomp(Sigma_d, Sigma_c, shrink)), Q from analysis/color_subspace.py."""

    def __init__(self, calib_path, basis_path, device, shrink=0.05, kind="v"):
        calib = torch.load(calib_path, map_location="cpu", weights_only=False)
        W, WiT, _ = gev_decomp(calib["sigma_d"][kind], calib["sigma_c"][kind], shrink)          # [L, H, D, D]
        Q = torch.load(basis_path, map_location="cpu", weights_only=False)["Q"][kind].double()  # [L, H, D, r]
        self.P = (WiT @ Q @ Q.transpose(-1, -2) @ W.transpose(-1, -2)).float().to(device)
        self.W, self.Q = W.float().to(device), Q.float().to(device)

    def project(self, layer, x):
        """x: [..., H, D] -> P x."""
        return torch.einsum("hde,...he->...hd", self.P[layer], x.float())

    def energy(self, layer, x):
        """Whitened energy of x inside the tone subspace ||Q^T W^T x||^2: [..., H, D] -> [..., H]."""
        y = torch.einsum("hdi,...hd->...hi", self.W[layer], x.float())
        return torch.einsum("hdr,...hd->...hr", self.Q[layer], y).pow(2).sum(-1)


class ToneDriftScorer:
    """Directed drift-aware selection: a candidate's drift energy counts only the whitened value deviation inside the tone subspace (heads averaged, keys ignored); same interface as DriftScorer."""

    def __init__(self, calib_path, basis_path, device, shrink=0.05):
        self.proj = ToneProjector(calib_path, basis_path, device, shrink)

    def __call__(self, layer, mu_k, mu_v, ref_k, ref_v):
        return self.proj.energy(layer, mu_v - ref_v).mean(-1)


def build_editor(cfg, device):
    if cfg.editor == "none":
        return None
    if cfg.editor == "tame":
        return lambda x, trusted, layer, kind: tame(x, trusted, cfg.tau, cfg.tame_mode, cfg.tame_std_tau)
    if cfg.gain == "kalman":
        return KalmanEditor(cfg.calib_path, cfg.tau, cfg.kalman_q, cfg.kalman_nref, device, beta=cfg.beta,
                            shrink=cfg.shrink, accept_thr=cfg.kalman_accept, accept_n=cfg.kalman_accept_n,
                            std=cfg.kalman_std, tau_std=cfg.tau_std, qc=cfg.kalman_qc, rank=cfg.kalman_rank,
                            cap=cfg.kalman_cap, color_basis=cfg.color_basis, color_omega=cfg.color_omega,
                            tau_k=getattr(cfg, "kal_tau_k", -1.0),
                            filt=getattr(cfg, "kal_filter", "kalman"), ema=getattr(cfg, "kal_ema", 0.4))
    return SelectiveEditor(cfg.calib_path, cfg.gain, cfg.rank, cfg.tau, cfg.edit_std, device, beta=cfg.beta,
                           shrink=cfg.shrink)
