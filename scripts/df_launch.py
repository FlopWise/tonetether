"""Run Deep Forcing's official inference.py from its repository root with ltavg.df_plugin installed (KV cache rebuilt per video; optional ToneTether).
Usage (cwd = Deep Forcing repository): python <this repo>/scripts/df_launch.py [--no_fresh] [--tone key=value,...] -- <arguments of inference.py>
"""
import argparse
import importlib.util
import os
import runpy
import sys

LTAVG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--no_fresh", action="store_true", help="keep the official behaviour (cache reused across videos)")
ap.add_argument("--tone", default="", help="EngineConfig overrides for ToneTether, comma-separated; empty = not installed")
ap.add_argument("--deterministic", action="store_true", help="deterministic kernels (two runs of the official code with the same config are not bit-identical)")
a, rest = ap.parse_known_args()
if a.deterministic:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")     # must be set before CUDA initializes
rest = rest[1:] if rest[:1] == ["--"] else rest
# Deep Forcing's wan/, pipeline/, utils/ share names with this repository, and its utils/, demo_utils/ have no __init__.py (namespace packages):
# if this repository's root is on sys.path at all, its regular packages win. So the root stays off sys.path and only the ltavg package is loaded by path.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path = [os.getcwd()] + [p for p in sys.path if os.path.abspath(p or ".") not in (LTAVG, HERE)]
spec = importlib.util.spec_from_file_location("ltavg", os.path.join(LTAVG, "ltavg", "__init__.py"),
                                              submodule_search_locations=[os.path.join(LTAVG, "ltavg")])
sys.modules["ltavg"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sys.modules["ltavg"])

from ltavg import df_plugin                                   # noqa: E402
from pipeline.causal_inference import CausalInferencePipeline  # noqa: E402

assert sys.modules["utils"].__path__[0].startswith(os.getcwd()), sys.modules["utils"].__path__   # Deep Forcing's utils is used

init = CausalInferencePipeline.__init__


def __init__(self, *args, **kw):
    init(self, *args, **kw)
    df_plugin.install(self, fresh_cache=not a.no_fresh, tone_sets=[s for s in a.tone.split(",") if s])


CausalInferencePipeline.__init__ = __init__
if a.deterministic:
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
print(f"[df_launch] fresh_cache={not a.no_fresh} tone={a.tone or '-'} deterministic={a.deterministic}", flush=True)
sys.argv = ["inference.py"] + rest
runpy.run_path("inference.py", run_name="__main__")
