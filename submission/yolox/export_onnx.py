"""Export YOLOX-tiny to ONNX, run it on ONNX Runtime (CUDA EP) and compare with PyTorch.

Run from the repo root:  .venv/Scripts/python submission/yolox/export_onnx.py
The .onnx file goes to data/yolox/ (not committed). Results: submission/yolox/onnx_results.json.
Timing: same method as bench_yolox.py fwd stage (warm-up, then median of timed runs, input already on the host
for ORT and on the GPU for PyTorch, so only the model run is compared).
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch  # import before onnxruntime so ORT can reuse torch's CUDA/cuDNN DLLs

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/yolox/YOLOX-0.3.0"
sys.path.insert(0, str(SRC))
from yolox.data.data_augment import ValTransform  # noqa: E402
from yolox.exp import get_exp  # noqa: E402
from yolox.utils import postprocess  # noqa: E402

TSIZE, BATCH = 416, 8
ONNX_PATH = ROOT / "data/yolox/yolox_tiny.onnx"
WARMUP, ITERS = 10, 50


def median_ms(fn):
    for _ in range(WARMUP):
        fn()
    t = []
    for _ in range(ITERS):
        t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(t)


def main():
    exp = get_exp(None, "yolox-tiny")
    m = exp.get_model().eval()
    m.load_state_dict(torch.load(ROOT / "data/yolox/yolox_tiny.pth", map_location="cpu", weights_only=False)["model"])
    img = cv2.imread(str(SRC / "assets/dog.jpg"))
    x = torch.from_numpy(np.stack([ValTransform()(img, None, (TSIZE, TSIZE))[0]] * BATCH)).float()

    torch.onnx.export(m, x, str(ONNX_PATH), input_names=["images"], output_names=["output"],
                      dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}}, opset_version=17, dynamo=False)

    m = m.cuda()
    xg = x.cuda()
    with torch.no_grad():
        ref = m(xg).float().cpu().numpy()

    ort.preload_dlls() if hasattr(ort, "preload_dlls") else None
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    used = sess.get_providers()
    xn = x.numpy()
    out = sess.run(None, {"images": xn})[0]

    diff = np.abs(out - ref)
    boxes_ref = postprocess(torch.from_numpy(ref), 80, 0.25, 0.45)[0]
    boxes_ort = postprocess(torch.from_numpy(out), 80, 0.25, 0.45)[0]

    def torch_fwd():
        with torch.no_grad():
            m(xg)
        torch.cuda.synchronize()

    res = {
        "onnx": str(ONNX_PATH.relative_to(ROOT)), "opset": 17, "batch": BATCH, "tsize": TSIZE,
        "torch": torch.__version__, "onnxruntime": ort.__version__, "providers_used": used,
        "max_abs_diff_raw_output": float(diff.max()), "mean_abs_diff_raw_output": float(diff.mean()),
        "max_abs_diff_obj_conf": float(diff[..., 4].max()),
        "detections_torch": len(boxes_ref), "detections_ort": len(boxes_ort),
        "same_classes": bool(len(boxes_ref) == len(boxes_ort) and
                             torch.equal(boxes_ref[:, 6].sort().values, boxes_ort[:, 6].sort().values)),
        "fwd_ms_torch_fp32": median_ms(torch_fwd),
        "fwd_ms_ort_cuda_fp32_incl_copies": median_ms(lambda: sess.run(None, {"images": xn})),
    }
    print(json.dumps(res, indent=2))
    Path(__file__).with_name("onnx_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
