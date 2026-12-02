"""Method presets: name -> EngineConfig arguments. Override on the command line with --set key=value.

All methods share a cache budget of 21 frames (Self-Forcing's training window).
"""
from __future__ import annotations

PRESETS = {
    # LongLive native: 12-frame window (3 sink frames), absolute RoPE
    "ll_native": dict(budget=12, sink=3, recent=4, memory_policy="fifo", rope="absolute"),
    "ll_kal": dict(budget=12, sink=3, recent=4, memory_policy="fifo", rope="absolute", editor="ours", gain="kalman",
                   trusted="anchor", kalman_q=1.0, tau=1.0),
    # memory selection / TetherCache / ours under LongLive's budget (memory = 12 - 3 - 4 = 5 frames)
    "ll_grab": dict(budget=12, sink=3, recent=4, memory_policy="grab", grab_fast=True, rope="absolute"),
    "ll_tc": dict(budget=12, sink=3, recent=4, memory_policy="grab", grab_fast=True, rope="absolute", editor="tame", tau=0.6),
    "ll_ours": dict(budget=12, sink=3, recent=4, memory_policy="grab", grab_fast=True, rope="absolute", editor="ours",
                    gain="kalman", trusted="anchor", kalman_q=1.0, tau=1.0),
    # Self-Forcing's rolling cache: no sink, absolute RoPE (position extrapolation)
    "vanilla": dict(sink=0, recent=4, memory_policy="fifo", rope="absolute"),
    # Self-Forcing + 3-frame sink, absolute RoPE
    "sink_abs": dict(sink=3, recent=4, memory_policy="fifo", rope="absolute"),
    # sink + sliding window + block-relative RoPE (positions as in Infinity-RoPE / MemRoPE)
    "sink": dict(sink=3, recent=4, memory_policy="fifo", rope="relative"),
    # the deep-sink part of Deep Forcing (the full method runs in its official code)
    "deep_sink": dict(sink=10, recent=4, memory_policy="fifo", rope="relative"),
    # TetherCache: GRAB + TAME (tau=0.6 as in the paper; README default 0.35)
    "tethercache": dict(sink=3, recent=4, memory_policy="grab", rope="relative", editor="tame", tau=0.6),
    "tethercache_t035": dict(sink=3, recent=4, memory_policy="grab", rope="relative", editor="tame", tau=0.35),
    "grab": dict(sink=3, recent=4, memory_policy="grab", rope="relative"),
    # TAME without memory selection
    "fifo_tame": dict(sink=3, recent=4, memory_policy="fifo", rope="relative", editor="tame", tau=0.6),
    # mean-only TAME (the G=I special case of ours)
    "fifo_meanalign": dict(sink=3, recent=4, memory_policy="fifo", rope="relative", editor="ours", gain="identity", tau=0.6),
    # FreqForcing: 12-frame sink + 21-frame window, spectral self-anchoring
    "freqforcing": dict(sink=12, recent=9, memory=0, memory_policy="fifo", rope="relative", freq=True),
    # ours (needs --set calib_path=...)
    "ours_fifo": dict(sink=3, recent=4, memory_policy="fifo", rope="relative", editor="ours", gain="wiener", tau=1.0),
    # drift-aware GRAB (needs --set drift_calib=...), combinable with any editor
    "dgrab": dict(sink=3, recent=4, memory_policy="dgrab", rope="relative"),
    "dgrab_tame": dict(sink=3, recent=4, memory_policy="dgrab", rope="relative", editor="tame", tau=0.6),
    # ours as a TetherCache plug-in: exact GRAB + TAME (tau=0.6, sink+memory) + anchored Kalman tether on the residual drift (needs --set calib_path=...)
    "tc_ours": dict(sink=3, recent=4, memory_policy="grab", grab_fast=True, rope="relative", editor="ours", gain="kalman",
                    trusted="anchor", pre_tame=0.6, kalman_q=1.0, tau=1.0),
    "ours_grab": dict(sink=3, recent=4, memory_policy="grab", rope="relative", editor="ours", gain="wiener", tau=1.0),
}


def parse_value(v: str):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    if v.lower() in ("none", "null"):
        return None
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v
