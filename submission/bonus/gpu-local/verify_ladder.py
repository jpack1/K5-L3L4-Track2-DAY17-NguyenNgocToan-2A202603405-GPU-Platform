"""Bonus · verification ladder for the local GPU stack, bottom rung first.

Each rung only makes sense if the one below passed. Run from the repo root:
    .venv/Scripts/python submission/bonus/gpu-local/verify_ladder.py
"""
from __future__ import annotations

import subprocess
import sys


def rung(name, fn):
    try:
        msg = fn()
        print(f"[PASS] {name}: {msg}")
        return True
    except Exception as e:  # noqa: BLE001 - report any failure as the rung that broke
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
        return False


def r1_hardware_driver():
    q = "name,driver_version,memory.total,compute_cap"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip()
    head = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    cuda = head.split("CUDA Version:")[1].split()[0]
    return f"{out} | driver supports CUDA <= {cuda}"


def r2_torch_build():
    import torch
    return f"torch {torch.__version__}, built for CUDA {torch.version.cuda}, archs {torch.cuda.get_arch_list()}"


def r3_runtime_sees_gpu():
    import torch
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
    p = torch.cuda.get_device_properties(0)
    cap = f"sm_{p.major}{p.minor}"
    assert cap in torch.cuda.get_arch_list(), f"{cap} not in the wheel's arch list"
    return f"{p.name}, {cap}, {p.total_memory / 2**30:.1f} GiB, {p.multi_processor_count} SMs"


def r4_kernel_and_copy():
    import torch
    x = torch.arange(1 << 20, dtype=torch.float32)
    y = (x.cuda() * 2).cpu()
    assert torch.equal(y, x * 2)
    return "H2D copy + elementwise kernel + D2H copy match CPU"


def r5_cublas():
    import torch
    torch.manual_seed(0)
    a, b = torch.randn(512, 512), torch.randn(512, 512)
    ref = a.double() @ b.double()
    e32 = ((a.cuda() @ b.cuda()).cpu().double() - ref).abs().max().item()
    e16 = ((a.cuda().half() @ b.cuda().half()).float().cpu().double() - ref).abs().max().item()
    assert e32 < 1e-1 and e16 < 1.0, (e32, e16)
    return f"matmul max |err| vs fp64 CPU: fp32 {e32:.2e} (TF32 allowed: {torch.backends.cuda.matmul.allow_tf32}), fp16 {e16:.2e}"


def r6_cudnn():
    import torch
    assert torch.backends.cudnn.is_available()
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(3, 16, 3, padding=1)
    x = torch.randn(4, 3, 64, 64)
    ref = conv(x)
    out = conv.cuda()(x.cuda()).cpu()
    err = (out - ref).abs().max().item()
    assert err < 1e-2, err
    return f"cuDNN {torch.backends.cudnn.version()} conv2d max |err| vs CPU {err:.2e}"


def r7_model():
    import torch
    import torchvision
    m = torchvision.models.resnet18(num_classes=10).eval()
    x = torch.randn(8, 3, 64, 64)
    with torch.no_grad():
        ref = m(x).argmax(1)
        gpu = m.cuda()(x.cuda()).argmax(1).cpu()
    assert torch.equal(ref, gpu), (ref, gpu)
    return "ResNet-18 forward on GPU gives the same argmax as CPU"


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]}")
    ok = True
    for name, fn in [("1 hardware + driver (nvidia-smi)", r1_hardware_driver),
                     ("2 PyTorch wheel / CUDA runtime", r2_torch_build),
                     ("3 runtime sees GPU, arch matches", r3_runtime_sees_gpu),
                     ("4 copy + kernel", r4_kernel_and_copy),
                     ("5 cuBLAS fp32/fp16", r5_cublas),
                     ("6 cuDNN conv", r6_cudnn),
                     ("7 framework model", r7_model)]:
        ok = ok and rung(name, fn)
        if not ok:
            print("stop: fix this rung before trusting anything above it")
            break
    sys.exit(0 if ok else 1)
