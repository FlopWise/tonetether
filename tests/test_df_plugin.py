"""Checks of ltavg.df_plugin (one GPU, Deep Forcing's official code, 3 videos generated in one process):
  orig  official behaviour (cache reused across videos)   fresh cache rebuilt per video          rep  fresh run again (run-to-run noise)
  t0    fresh + ToneTether tau=0                           t1    fresh + ToneTether tau=1
  d*    the same with deterministic kernels (df_launch --deterministic)
With the official default kernels two runs of the same config are not bit-identical, so:
  if deterministic kernels reproduce bit-exactly (drep = dfresh): the first video of dorig and all of dt0 must equal dfresh bit-exactly;
  otherwise: the differences t0 vs fresh and orig vs fresh (first video) must stay within run-to-run noise (<= 3 x max |rep - fresh|).
In both cases t1 must differ from fresh far beyond the noise (> 5 x). Also reports orig vs fresh on videos 2 and 3 (whether state carried across videos changes the result).
Usage: python -m tests.test_df_plugin [--nl 120] [--out runs/tests/df_plugin]
"""
from __future__ import annotations

import argparse
import os
import subprocess

import av
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TONE = ("calib_path={r}/calib/sf_60s.anchor.b0.kap.calib.pt,kalman_qc=-1,kal_kv=v,"
        "color_basis={r}/calib/sf_dev.color.pt,tau={t}")


def frames(p):
    with av.open(p) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nl", type=int, default=120)
    ap.add_argument("--out", default="runs/tests/df_plugin")
    a = ap.parse_args()
    runs = os.environ["RUNS"]
    out = os.path.join(runs, a.out.removeprefix("runs/"))
    D = os.environ.get("DEEPFORCING_DIR", "DeepForcing")             # set up with scripts/setup_deepforcing.sh
    os.makedirs(out, exist_ok=True)
    short = open(f"{PROJ}/prompts/MovieGenVideoBench.txt").read().split("\n")[:3]
    ext = open(f"{PROJ}/prompts/MovieGenVideoBench_extended.txt").read().split("\n")[:3]
    open(f"{out}/short.txt", "w").write("\n".join(short))
    open(f"{out}/ext.txt", "w").write("\n".join(ext))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    modes = {"orig": ["--no_fresh"], "fresh": [], "rep": [], "t0": ["--tone", TONE.format(r=runs, t=0.0)],
             "t1": ["--tone", TONE.format(r=runs, t=1.0)]}
    modes |= {"d" + m: ["--deterministic", *modes[m]] for m in ("orig", "fresh", "rep", "t0")}
    for m, extra in modes.items():
        od = f"{out}/{m}"
        if len([f for f in os.listdir(od) if f.endswith(".mp4")] if os.path.isdir(od) else []) < 3:
            subprocess.run([f"{PROJ}/.venv/bin/python", f"{PROJ}/scripts/df_launch.py", *extra, "--",
                            "--config_path", "configs/self_forcing_dmd/self_forcing_dmd_sink10.yaml",
                            "--checkpoint_path", "checkpoints/self_forcing_dmd.pt", "--data_path", f"{out}/short.txt",
                            "--extended_prompt_path", f"{out}/ext.txt", "--output_folder", od,
                            "--num_output_frames", str(a.nl), "--use_ema", "--save_with_index", "--Budget", "16", "--Recent", "4"],
                           cwd=D, env=env, check=True)
    v = {m: [frames(f"{out}/{m}/{i}-0_ema.mp4").astype(np.int16) for i in range(3)] for m in modes}
    d = lambda x, y: float(np.abs(x - y).mean())
    D_ = {(x, y): [d(v[x][i], v[y][i]) for i in range(3)] for x, y in
          [("orig", "fresh"), ("rep", "fresh"), ("t0", "fresh"), ("t1", "fresh"), ("dorig", "dfresh"), ("drep", "dfresh"),
           ("dt0", "dfresh"), ("dfresh", "fresh")]}
    for i in range(3):
        print(f"video {i}: " + "  ".join(f"|{x}−{y}| {D_[x, y][i]:.4f}" for x, y in D_), flush=True)
    noise = max(D_["rep", "fresh"])
    if max(D_["drep", "dfresh"]) == 0.0:
        print("deterministic kernels reproduce bit-exactly", flush=True)
        assert D_["dorig", "dfresh"][0] == 0.0, "rebuilding the cache changed the first video"
        assert max(D_["dt0", "dfresh"]) == 0.0, "the plug-in with tau=0 changed the generation"
    else:
        print(f"deterministic kernels still not reproducible; run-to-run noise with default kernels {noise:.4f}", flush=True)
        assert D_["orig", "fresh"][0] <= 3 * noise, "rebuilding the cache changed the first video (beyond run-to-run noise)"
        assert max(D_["t0", "fresh"]) <= 3 * noise, "the plug-in with tau=0 changed the generation (beyond run-to-run noise)"
    assert min(D_["t1", "fresh"]) > 5 * noise, "the effect of the plug-in with tau=1 does not exceed run-to-run noise"
    print("PASS")


if __name__ == "__main__":
    main()
