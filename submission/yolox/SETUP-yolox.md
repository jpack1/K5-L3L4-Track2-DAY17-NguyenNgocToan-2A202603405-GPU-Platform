# YOLOX-tiny · setup tái lập được

Thực hiện bằng Claude Code theo yêu cầu của học viên (khai trong báo cáo cá nhân). Mọi lệnh chạy từ root repo, Git Bash trên Windows.

## Môi trường

| | |
|---|---|
| Máy | Windows 11, Ryzen 5 5600H, RTX 3050 Laptop 4 GB (sm_86), driver 576.28 (CUDA ≤ 12.9) |
| Python | 3.14.10, venv `.venv` của lab |
| PyTorch | 2.11.0+cu128, torchvision 0.26.0+cu128 (đã cài từ S1, xem `docs/setup.md` và `submission/bonus/README.md`) |
| Thêm cho YOLOX | loguru 0.8.0, opencv-python 5.1.0.95, thop 0.1.1-2209072238, pycocotools 2.0.11, tabulate 0.10.0, tqdm 4.70.1 |
| Thêm cho ONNX | onnx 1.23.2, onnxscript 0.7.2, **onnxruntime-gpu 1.24.4** (không phải bản mới nhất, xem lỗi 3) |

## Nguồn tải (lưu trong `data/yolox/`, không commit)

| File | URL | sha256 |
|---|---|---|
| source YOLOX tag 0.3.0 | https://github.com/Megvii-BaseDetection/YOLOX/archive/refs/tags/0.3.0.zip | `50b484d2fe08dd8d90fe66d41b71072eb10c7065a661086364b1482d98413bf6` |
| `yolox_tiny.pth` (release 0.1.1rc0) | https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth | `9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0` |
| ảnh mẫu `assets/dog.jpg` | nằm trong source tag 0.3.0 | `5a9522051c3cec2bbd2f6323fccba32e8fbf3ddcc2b3e2fd46b04c720bc6f866` |

## Các bước

```bash
# 1. tải về data/yolox/ (data/ đã nằm trong .gitignore)
mkdir -p data/yolox && cd data/yolox
curl -sSL -o yolox-0.3.0.zip https://github.com/Megvii-BaseDetection/YOLOX/archive/refs/tags/0.3.0.zip
curl -sSL -o yolox_tiny.pth  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth
unzip -q yolox-0.3.0.zip && cd ../..

# 2. chỉ cài những gói inference thật sự import (KHÔNG pip install -e ., KHÔNG requirements.txt của YOLOX)
.venv/Scripts/python -m pip install loguru opencv-python thop pycocotools tabulate tqdm

# 3. inference trên ảnh mẫu, dùng source qua PYTHONPATH
export PYTHONUTF8=1 PYTHONPATH=data/yolox/YOLOX-0.3.0
.venv/Scripts/python data/yolox/YOLOX-0.3.0/tools/demo.py image -n yolox-tiny \
  -c data/yolox/yolox_tiny.pth --path data/yolox/YOLOX-0.3.0/assets/dog.jpg \
  --conf 0.25 --nms 0.45 --tsize 416 --device gpu --save_result

# 4. benchmark và ONNX
.venv/Scripts/python -m pip install onnx onnxscript "onnxruntime-gpu==1.24.4"
.venv/Scripts/python submission/yolox/bench_yolox.py
.venv/Scripts/python submission/yolox/export_onnx.py
```

Kết quả bước 3: [dog_detect.jpg](dog_detect.jpg). Ở 416×416: bicycle 0.89, car 0.70, cat 0.55, dog 0.54, truck 0.51.

## Lỗi gặp phải và cách sửa

| # | Lỗi | Tầng | Sửa |
|---|---|---|---|
| 1 | `ModuleNotFoundError: loguru`, rồi lần lượt `thop`, `pycocotools`, `tabulate`, `tqdm` | import (Python) | cài đúng từng gói bị thiếu. Không cài `requirements.txt` của YOLOX: nó ghim `onnx==1.8.1`, `onnxruntime==1.8.0`, `onnx-simplifier==0.3.5` — không có wheel cho Python 3.14, sẽ phải build từ source. Không `pip install -e .` vì `setup.py` build C++ extension (cần MSVC) mà inference không dùng |
| 2 | `--legacy` cho **0 detection** | tiền xử lý | weights 0.1.1rc0 dùng cách tiền xử lý mới (ảnh BGR 0–255, không chuẩn hoá mean/std); bỏ `--legacy`. Đã kiểm: torch CPU và GPU cho cùng detection ở 416 và 640 |
| 3 | `onnxruntime-gpu 1.32.0`: `Failed to create CUDAExecutionProvider. Require cuDNN 9.* and CUDA 13.*` → rơi về CPU EP | driver ↔ CUDA runtime (giống câu 1 của STACK.md) | bản 1.32 build cho CUDA 13, driver 576.28 chỉ hỗ trợ CUDA ≤ 12.9. Hạ xuống `onnxruntime-gpu==1.24.4` (build CUDA 12, có wheel cp314); `import torch` trước `onnxruntime` để ORT dùng DLL CUDA/cuDNN đi kèm PyTorch |
| 4 | output ONNX lệch PyTorch GPU tới 4.0 (đơn vị pixel) | số học (TF32) | không phải lỗi export: xem [README.md](README.md) mục Export |
| 5 | `UnicodeEncodeError` khi in log | console Windows | `export PYTHONUTF8=1` (như phần lab chính) |

Ghi chú: ở 416×416 model tiny phân vân cat 0.55 / dog 0.54 cho con chó; ở 640×640 cho dog 0.85. Đây là giới hạn của model tiny, không phải lỗi setup (CPU và GPU cho cùng kết quả).
