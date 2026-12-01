"""YOLOX-tiny inference benchmark, same method as lab/s1/bench.py (warm-up, sync before every
clock read, median). Times each stage separately so the bottleneck is visible:

    pre    CPU: cv2 resize + pad + HWC->CHW for every image in the batch (YOLOX ValTransform)
    h2d    copy the batch to the GPU
    fwd    model forward (GPU), includes the YOLOX head decode
    post   postprocess: score filter + batched NMS (torchvision), on the device of the output

Run from the repo root (YOLOX source on PYTHONPATH, see SETUP-yolox.md):
    .venv/Scripts/python submission/yolox/bench_yolox.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/yolox/YOLOX-0.3.0"
sys.path.insert(0, str(SRC))
from yolox.data.data_augment import ValTransform  # noqa: E402
from yolox.exp import get_exp  # noqa: E402
from yolox.utils import postprocess  # noqa: E402

TSIZE = 416
CONF, NMS = 0.25, 0.45
WARMUP, ITERS = 10, 50
OUT = Path(__file__).with_name("bench_results.json")


def load_model():
    exp = get_exp(None, "yolox-tiny")
    m = exp.get_model().eval()
    m.load_state_dict(torch.load(ROOT / "data/yolox/yolox_tiny.pth", map_location="cpu", weights_only=False)["model"])
    return m.cuda()


def sync():
    torch.cuda.synchronize()


def pre_cpu(imgs):
    tf = ValTransform()
    return torch.from_numpy(np.stack([tf(im, None, (TSIZE, TSIZE))[0] for im in imgs]))


def pre_gpu(raw_u8):
    """Letterbox on the GPU: same ratio/padding as ValTransform (pad value 114, top-left anchored)."""
    n, h, w, _ = raw_u8.shape
    r = min(TSIZE / h, TSIZE / w)
    nh, nw = int(h * r), int(w * r)
    x = raw_u8.permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    out = torch.full((n, 3, TSIZE, TSIZE), 114.0, device=x.device)
    out[:, :, :nh, :nw] = x
    return out


def run_timed(cfg, model, img):
    b, half, cl, gpu_pre = cfg["batch"], cfg["fp16"], cfg["channels_last"], cfg["gpu_pre"]
    m = model.half() if half else model.float()
    m = m.to(memory_format=torch.channels_last if cl else torch.contiguous_format)
    imgs = [img] * b
    raw = torch.from_numpy(np.stack(imgs))
    t = {k: [] for k in ("pre", "h2d", "fwd", "post", "total")}
    dets = None
    for i in range(WARMUP + ITERS):
        sync(); t0 = time.perf_counter()
        x = raw if gpu_pre else pre_cpu(imgs)
        t1 = time.perf_counter()
        x = x.cuda()
        sync(); t2 = time.perf_counter()
        if gpu_pre:
            x = pre_gpu(x)
        x = x.half() if half else x.float()
        if cl:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            y = m(x)
        sync(); t3 = time.perf_counter()
        o = postprocess(y.float(), 80, CONF, NMS)
        sync(); t4 = time.perf_counter()
        if i >= WARMUP:
            for k, v in (("pre", t1 - t0), ("h2d", t2 - t1), ("fwd", t3 - t2), ("post", t4 - t3), ("total", t4 - t0)):
                t[k].append(v * 1e3)
        dets = o[0]
    med = {k: statistics.median(v) for k, v in t.items()}
    med["p95_total"] = statistics.quantiles(t["total"], n=20)[18]
    med["img_s"] = b / (med["total"] / 1e3)
    return med, dets.float().cpu()


def match(ref, d):
    """Same detections? count, classes, max |box diff| in pixels of the 416 input, max |score diff|."""
    if ref is None or d is None or len(ref) != len(d):
        return {"same_count": False}
    ref, d = ref[ref[:, 4].argsort()], d[d[:, 4].argsort()]
    return {"same_count": True, "same_classes": bool(torch.equal(ref[:, 6], d[:, 6])),
            "max_box_px": float((ref[:, :4] - d[:, :4]).abs().max()),
            "max_score": float(((ref[:, 4] * ref[:, 5]) - (d[:, 4] * d[:, 5])).abs().max())}


CONFIGS = [
    ("b1-fp32", dict(batch=1, fp16=False, channels_last=False, gpu_pre=False)),
    ("b8-fp32", dict(batch=8, fp16=False, channels_last=False, gpu_pre=False)),
    ("b8-fp16", dict(batch=8, fp16=True, channels_last=False, gpu_pre=False)),
    ("b8-fp16-cl", dict(batch=8, fp16=True, channels_last=True, gpu_pre=False)),
    ("b8-fp16-cl-gpupre", dict(batch=8, fp16=True, channels_last=True, gpu_pre=True)),
    ("b32-fp16-cl-gpupre", dict(batch=32, fp16=True, channels_last=True, gpu_pre=True)),
]

if __name__ == "__main__":
    torch.backends.cudnn.benchmark = False
    model = load_model()
    img = cv2.imread(str(SRC / "assets/dog.jpg"))
    out = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "tsize": TSIZE,
           "image": "YOLOX 0.3.0 assets/dog.jpg (replicated to fill the batch)", "warmup": WARMUP, "iters": ITERS,
           "runs": {}}
    ref = None
    print(f"{'config':20s} {'pre':>7s} {'h2d':>6s} {'fwd':>7s} {'post':>6s} {'total':>7s} {'p95':>7s} {'img/s':>7s}  match vs b1-fp32")
    for name, cfg in CONFIGS:
        med, dets = run_timed(cfg, load_model(), img)
        ref = dets if ref is None else ref
        med["match_vs_b1_fp32"] = match(ref, dets)
        out["runs"][name] = {"config": cfg, **med}
        print(f"{name:20s} {med['pre']:7.2f} {med['h2d']:6.2f} {med['fwd']:7.2f} {med['post']:6.2f} "
              f"{med['total']:7.2f} {med['p95_total']:7.2f} {med['img_s']:7.0f}  {med['match_vs_b1_fp32']}")
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("saved", OUT)
