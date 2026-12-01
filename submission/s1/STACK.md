# S1 · Stack phần cứng → framework trên máy của tôi

Nguồn: `results/env.json` (`python run.py check env`), `torch.cuda.get_arch_list()`.

```
ứng dụng      lab/s1/pipeline.py  (ResNet-18, fp16 autocast)
   │
framework     PyTorch 2.11.0+cu128 · torchvision 0.26.0  (Python 3.14.10, venv .venv)
   │          kernel đã build sẵn cho: sm_75 sm_80 sm_86 sm_90 sm_100 sm_120
thư viện      cuDNN 9.19 (91900) · cuBLAS — đi kèm trong wheel PyTorch
   │
CUDA runtime  12.8  (libcudart đóng gói trong wheel, không cần cài CUDA Toolkit)
   │
driver        NVIDIA 576.28 (Windows)  → hỗ trợ CUDA tối đa 12.9 (nvidia-smi)
   │
phần cứng     NVIDIA GeForce RTX 3050 Laptop GPU · Ampere · compute capability 8.6 (sm_86)
              4096 MiB VRAM · CPU 12 luồng · Windows 11 AMD64
```

Ràng buộc giữa các tầng:

- **Driver ↔ runtime:** driver 576.28 hỗ trợ đến CUDA 12.9 ≥ runtime 12.8 của wheel → chạy được. Driver tương thích ngược, nên wheel cu126/cu128 đều dùng được; wheel cu130 thì không.
- **Framework ↔ phần cứng:** wheel có SASS cho `sm_86`, khớp đúng compute capability 8.6 của GPU, không cần JIT từ PTX.
- **VRAM 4 GB:** giới hạn batch; batch 64 (train) và 256 (infer) với ảnh 64×64 vẫn vừa.

## Câu 1 · Wheel build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ cài wheel `cu130` trên driver 576.28 (tối đa CUDA 12.9). `import torch` vẫn thành công, nhưng khi khởi tạo CUDA, PyTorch cảnh báo
`The NVIDIA driver on your system is too old (found version 12090)...`, `torch.cuda.is_available()` trả về `False`;
gọi thẳng vào CUDA sẽ ra lỗi `CUDA driver version is insufficient for CUDA runtime version`.

**Tầng:** ranh giới **driver ↔ CUDA runtime**. Runtime đóng gói trong wheel đòi API của driver mới hơn bản đang cài. GPU và code không có lỗi; sửa bằng cách nâng driver hoặc cài wheel có CUDA ≤ 12.9 (như cu128 tôi đang dùng).

## Câu 2 · Image chỉ build cho `sm_90` chạy trên GPU của tôi

GPU của tôi là `sm_86`. SASS build cho `sm_90` (Hopper) không chạy được trên kiến trúc cũ hơn, và PTX `compute_90` cũng không JIT xuống 8.6 được (PTX chỉ tương thích lên, không tương thích xuống).
Driver và runtime vẫn bình thường, `torch.cuda.is_available()` vẫn `True`, nhưng kernel đầu tiên chạy trên GPU sẽ lỗi:
`RuntimeError: CUDA error: no kernel image is available for execution on the device`.
Khi khởi tạo CUDA, PyTorch thường cảnh báo trước: `... with CUDA capability sm_86 is not compatible with the current PyTorch installation`.

**Tầng:** ranh giới **framework (binary kernel đã biên dịch) ↔ phần cứng** (compute capability). Sửa bằng image/wheel có `sm_86` (hoặc PTX ≤ `compute_86`) trong arch list.
