"""torchvision>=0.28 removed torchvision.io.write_video: a drop-in replacement for Deep Forcing's official code (libx264, the original defaults)."""
import av
import numpy as np
import torch


def write_video(filename, video_array, fps, video_codec="libx264", options=None):
    v = video_array
    if isinstance(v, torch.Tensor):
        v = v.detach().cpu()
        if v.dtype != torch.uint8:
            v = v.clamp(0, 255).to(torch.uint8)
        v = v.numpy()
    v = np.asarray(v, dtype=np.uint8)
    with av.open(filename, mode="w") as c:
        s = c.add_stream(video_codec, rate=int(round(float(fps))))
        s.width, s.height = v.shape[2], v.shape[1]
        s.pix_fmt = "yuv420p"
        if options:
            s.options = options
        for f in v:
            for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
