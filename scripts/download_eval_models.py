"""Download the evaluation weights in advance (offline afterwards). Usage: HF_HUB_OFFLINE=0 LTAVG_MODELS=models python scripts/download_eval_models.py"""
import os
import urllib.request

from huggingface_hub import snapshot_download

for repo in ("facebook/dino-vitb16", "openai/clip-vit-base-patch32", "openai/clip-vit-large-patch14"):
    print("==", repo, snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model"] + ["pytorch_model.bin"]))

d = os.path.join(os.environ["LTAVG_MODELS"], "eval")
os.makedirs(d, exist_ok=True)
p = os.path.join(d, "sa_0_4_vit_l_14_linear.pth")
if not os.path.exists(p):
    urllib.request.urlretrieve("https://github.com/LAION-AI/aesthetic-predictor/raw/main/sa_0_4_vit_l_14_linear.pth", p)
print("== aesthetic", p, os.path.getsize(p))

import torch  # noqa: E402
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large  # noqa: E402
raft_large(weights=Raft_Large_Weights.C_T_V2)
print("== raft ok")
import pyiqa  # noqa: E402
pyiqa.create_metric("musiq-spaq", device=torch.device("cpu"))
print("== musiq-spaq ok")
print("EVAL-MODELS-DONE")
