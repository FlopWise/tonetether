"""Read the .stats.pt files written by generate.py --record.

Each file is {name: [n_chunks, L, H, D] fp16}, name in mu_k sd_k mu_v sd_v (per-head, per-channel mean / std of the new chunk on the
context pass), adm_k adm_v (mean of the frames admitted to memory in this chunk, before editing), tr_k tr_v (trusted-pool mean at admission).
Chunk 0 = frames 0-2, which is exactly the sink for S=3.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import torch


def list_stats(d: str):
    return sorted(glob.glob(os.path.join(d, "*.stats.pt")))


_CACHE = {}


def load_field(files, name, layer=None, max_chunks=None, dtype=np.float32):
    """-> [V, C, (L), H, D]; different lengths are cut to the shortest. Each file is read from disk once (fields cached in memory as fp16)."""
    key = tuple(files)
    if key not in _CACHE:
        _CACHE.clear()
        per = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
        c = min(p["mu_k"].shape[0] for p in per)
        _CACHE[key] = {n: np.stack([p[n][:c].numpy() for p in per]) for n in per[0]}
        del per
    a = _CACHE[key][name]
    if max_chunks:
        a = a[:, :max_chunks]
    if layer is not None:
        a = a[:, :, layer]
    return a.astype(dtype)


def second_moment(x: np.ndarray) -> np.ndarray:
    """x: [N, ..., D] -> uncentered second moment E[x x^T] of shape [..., D, D] (mean over N, NaN samples ignored)."""
    ok = ~np.isnan(x).any(axis=-1)
    x = np.where(ok[..., None], x, 0.0)
    n = ok.sum(axis=0)[..., None, None].clip(min=1)
    return np.einsum("n...d,n...e->...de", x, x) / n
