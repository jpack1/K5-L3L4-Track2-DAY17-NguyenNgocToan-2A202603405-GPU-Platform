# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Nguyễn Ngọc Toàn
- MSSV: 2A202603405
- Lớp: L3 - Track 2
- Email: [ngoctoan140604@gmail.com](mailto:ngoctoan140604@gmail.com)
- Link repo bài nộp: [https://github.com/jpack1/K5-L3L4-Track2-DAY17-NguyenNgocToan-2A202603405-GPU-Platform](https://github.com/jpack1/K5-L3L4-Track2-DAY17-NguyenNgocToan-2A202603405-GPU-Platform)
- Ngày học Day17 theo lịch lớp: 2026-12-01
- Môi trường S1 và laptop S2: cùng một laptop — NVIDIA GeForce RTX 3050 Laptop GPU (Ampere, sm_86, 4 GB, driver 576.28), PyTorch 2.11.0+cu128, cuDNN 9.19; CPU AMD Ryzen 5 5600H (6 nhân / 12 luồng), Windows 11, Python 3.14.10 (có GIL). Nguồn: [env.json](../../results/env.json), [local.json](../../results/local.json).
- Nguồn S1: **số đo GPU thật của mình** trên RTX 3050 Laptop, không dùng fixture dự phòng.

## 2. Tóm tắt cách làm

- CP1 → CP5 đều đã có bằng chứng và commit (bảng ở mục 6).
- S1: profile baseline → nút thắt là CPU (GPU chỉ bận ~45 %/step) → 8 lượt đo, 2 lượt không giúp (workers2, cudnn-bench) → chọn `cl-infer-only`.
- S2: dự đoán commit trước matrix → sửa spawn/pickle, `run_async`, shard key, `policy_queue` → matrix, scaling W1, so sánh policy.
- S3: phân loại ảnh kiện hàng LogiX-VN cho 100 trạm, 1 T4, scale theo hàng đợi.
- Giới hạn bằng chứng: X của T4 trong S3 là giả định (đo trên RTX 3050 Laptop); số CPU ResNet-18 ở DESIGN mục 8 là đo nhanh, dao động lớn (script: [cpu_bench.py](../../submission/s3/cpu_bench.py); output không được lưu thành file); kết quả seed ẩn S2 chưa biết.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md). Kết quả export: [s1.json](../../results/s1.json).
- Profile baseline: [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) (chờ dữ liệu 4.6 ms, chuyển + tính 20.3 ms mỗi step); trace `results/s1/trace_baseline.json`.
- Raw benchmark: `results/s1/bench_<tag>.json`, mỗi tag một commit:


| Tag                        | Commit                      | Train img/s | Infer img/s | Ghi chú                              |
| -------------------------- | --------------------------- | -----------: | -----------: | ------------------------------------ |
| baseline                   | `80e2167`                   | 762         | 1 907       |                                      |
| workers2                   | `7585dfd`                   | 497         | 208         | không giúp (spawn trên Windows)      |
| gpu-preproc                | `158cb91`                   | 963         | 3 542       |                                      |
| infer-batch256             | `876e476`                   | 970         | 7 831       |                                      |
| amp                        | `2623d19`                   | 783         | 10 728      |                                      |
| train-batch64              | `426d9ea`                   | 2 420       | 11 088      |                                      |
| channels-last              | `33d1fab`                   | 1 025       | 14 787      | infer tăng, train giảm               |
| cudnn-bench                | `d73eb40`                   | 363         | 4 702       | không giúp (autotune không khấu hao) |
| **cl-infer-only** (export) | `b5f3a12`, export `9ee8da2` | **2 379**   | **15 299**  | train 3.12×, infer 8.02× so baseline |


- Lượt export: `cl-infer-only`, batch 256, p50 13.74 ms / p95 14.91 ms, T_cold 0.18 s, agreement 0.996.
- Thay đổi không giúp ích: giải thích bằng số trong OPTIMISE, mục "workers2" và "cudnn-bench".

### S2 — Cụm worker

- [Dự đoán ban đầu](../../submission/s2/predictions.yaml): commit `1a12513` (`S2: predictions`), **trước** lần đo matrix ở `47a1870`.
- Phân tích: [FINDINGS.md](../../submission/s2/FINDINGS.md). Export: [s2.json](../../results/s2.json).
- Code: `91b78a8` sửa `lab/s2/executors.py` (spawn/pickle, `run_async`), `demo_spawn.py`, `shard.py`, `policy.py`.
- Bằng chứng:
  - spawn: `python run.py s2 spawn` chạy sạch (grader: "demo_spawn runs under spawn" 3/3);
  - matrix: [matrix.json](../../results/s2/matrix.json), n = 8, 12/12 ô chạy;
  - scaling W1 processes: [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), S(n) = 1.00 / 1.71 / 2.45 / 2.44 ở n = 1/2/4/8;
  - shard: [shard.json](../../results/s2/shard.json), 6 000 kiện, 0 trùng, 0 thiếu, lệch tải 1.02×;
  - policy: [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) và [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json): p95 chờ 128 s so với 1 s, cost 21 432 so với 290; trên 6 seed công khai, cost của policy queue bằng ×0.83–1.05 so với tham chiếu.

### S3 — Thiết kế scale

- [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md), commit `7a96f17`.
- Manifest: [classifier.yaml](../../submission/s3/manifests/classifier.yaml), [classifier-autoscale.yaml](../../submission/s3/manifests/classifier-autoscale.yaml), [ingest.yaml](../../submission/s3/manifests/ingest.yaml).
- Ứng dụng: phân loại ảnh kiện hàng LogiX-VN cho 100 trạm (model ResNet-18 của S1), 200 req/s peak, SLO p95 200 ms.
- Tám câu hỏi: DESIGN.md mục 1–8, đánh số theo đúng thứ tự câu hỏi.
- Bonus/stretch đã làm (chi tiết, lệnh và số đo trong [submission/bonus/README.md](../../submission/bonus/README.md) và [submission/yolox/README.md](../../submission/yolox/README.md)):
  - gloo all-reduce trên CPU so với công thức ring: [allreduce/](../../submission/bonus/allreduce/);
  - verification ladder trên GPU local, 7/7 bậc PASS: [gpu-local/](../../submission/bonus/gpu-local/);
  - W1 với threads trên Python 3.14t (free-threaded): 1.02× → 4.33×: [freethreaded/](../../submission/bonus/freethreaded/);
  - YOLOX-tiny: setup, tối ưu inference (6.2× ở batch 8), export ONNX chạy trên ONNX Runtime CUDA EP: [submission/yolox/](../../submission/yolox/).
- Phép đo ResNet-18 trên CPU trong DESIGN mục 8 là đo phụ cho câu chi phí, không phải stretch.

## 4. Quyết định kỹ thuật

- Tách channels_last chỉ cho inference (`b5f3a12`): channels-last tăng infer 11 088 → 14 787 nhưng làm train giảm 2 420 → 1 025 (đo lặp 2 lần).
- Bỏ `cudnn.benchmark` (`d73eb40` → `b5f3a12`): 2 shape mỗi epoch, chỉ 157 step → train 363 img/s, cold 4.9 s.
- S2: scale theo hàng đợi chứ không theo CPU (worker chờ IO chỉ dùng ≤ 15 % CPU).
- S3: X = 3 542 (batch 16) thay vì 15 299; T_cold pod 30 s thay vì 0.18 s.

## 5. Khó khăn và cách xử lý


| Lỗi                                                       | Dấu hiệu                                                                     | Xử lý                                                  | Kiểm lại                                    |
| --------------------------------------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------- |
| `permute` để tensor ở layout channels\_last               | gpu-preproc lần đầu chỉ đạt 611 img/s train                                  | thêm `.contiguous()`                                   | 963 img/s                                   |
| DataLoader worker trên Windows                            | workers2: cold 8.2 s, infer 208 img/s                                        | trả về `NUM_WORKERS = 0`, chuyển tiền xử lý sang GPU   | gpu-preproc                                 |
| `cudnn.benchmark` không khấu hao kịp                      | p95 145 ms, cold 4.9 s                                                       | bỏ đi                                                  | cl-infer-only                               |
| `run_processes` lỗi dưới spawn (lambda không pickle được) | lỗi pickle khi chạy processes                                                | truyền hàm cấp module và tham số theo cột              | matrix 12/12 ô                              |
| checker trên Windows không phân biệt hoa thường           | `DESIGN*` khớp nhầm `design.yaml`                                            | viết `DESIGN.md` thật                                  | `s3 check` 19/19                            |
| `UnicodeEncodeError` (cp1258) trên terminal Windows       | traceback khi in ký tự ✓ ở `check env` / `check local`, sau đó cả `s3 check` | đặt `PYTHONUTF8=1` (hoặc `PYTHONIOENCODING=utf-8`)     | các lệnh in đầy đủ                          |
| `SSL: certificate has expired` khi tải CIFAR              | `python run.py s1 data` dừng lúc tải                                         | đặt `SSL_CERT_FILE` trỏ tới bộ chứng chỉ của `certifi` | có `data/cifar10k.npz`                      |
| `s1 profile` bị dừng                                      | máy gần hết RAM; `results/s1/` chưa tồn tại nên không ghi được trace         | giải phóng RAM, tạo thư mục `results/s1/` rồi chạy lại | có `profile_baseline_summary.json` và trace |


## 6. Tự đánh giá

Điểm script ước tính (lệnh `python run.py grade` chạy trên máy mình): **67/67**, gồm S1 25/25, S2 30/30, S3 12/12 (consistency 19/19 check). Phần TA chấm (chất lượng OPTIMISE, FINDINGS, DESIGN, vấn đáp) **chưa có**. Kết quả policy trên seed ẩn chỉ có ở lượt chấm chính thức.


| CP  | Trạng thái | Bằng chứng                                       |
| --- | ---------- | ------------------------------------------------ |
| CP1 | xong       | `bc653e3`, env.json, local.json                  |
| CP2 | xong       | `80e2167` → `9ee8da2`, s1.json, OPTIMISE.md      |
| CP3 | xong       | `1a12513` (dự đoán) → `47a1870` (matrix)         |
| CP4 | xong       | shard.json, autoscale\_\*\_sim.json, FINDINGS.md |
| CP5 | xong       | `7a96f17`, s3 check 19/19                        |


Còn hở: X của T4 chưa đo (đang dùng số của RTX 3050 Laptop); giá cloud trong DESIGN chưa kiểm lại; kết quả seed ẩn S2 chưa biết.

**Công cụ AI đã dùng** (RULES.md yêu cầu khai báo). Mọi commit từ `bc653e3` trở đi có trailer `Co-Authored-By: Claude Opus 5.5`. Cụ thể:

Công cụ: Claude Code (Claude Opus 5.5), dùng trong làm code, đo và review.


| Phần         | Claude Code đã làm                                                                                                                                                                     |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| S1 code + đo | chọn các lượt tối ưu và đặt tên tag; sửa `lab/s1/pipeline.py`; viết script chẩn đoán lỗi layout (`permute` → channels\_last); chạy `s1 profile`/`bench`/`export`; commit theo từng tag |
| S1 phân tích | soạn `STACK.md`; soạn khung `OPTIMISE.md` kèm bảng số đo.                                                                                                                              |
| S2           | sửa `executors.py`, `demo_spawn.py`, `shard.py`; viết `policy_queue` và tinh chỉnh trên seed công khai                                                                                 |
| S3           | soạn `design.yaml` và 3 manifest; chọn giả định X = 3 542, T\_cold 30 s, giá g4dn, 4 failure mode; viết và chạy `submission/s3/cpu_bench.py` (đo ResNet-18 trên CPU) |
| Bonus        | gloo all-reduce: viết và chạy `submission/bonus/allreduce/allreduce_gloo.py` (sửa 3 lỗi đo ở lượt đầu). Verification ladder: viết và chạy `verify_ladder.py`, cài PyTorch cu128 vào `.venv` (driver có sẵn từ trước). Python 3.14t: cài bằng `uv`, viết và chạy `w1_gil_vs_nogil.py`. YOLOX: tải source/weights, cài dependency, sửa các lỗi setup, viết và chạy `bench_yolox.py` và `export_onnx.py`; soạn `SETUP-yolox.md`, phần bảng số và ghi chú đo của `submission/yolox/README.md` và `submission/bonus/README.md`. Phần "Giải thích" trong hai README do học viên viết |
| Review       | review `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.md`, báo cáo; chỉ ra lỗi số liệu và lập luận                                                                                              |


Cách kiểm chứng: mọi con số trong OPTIMISE, FINDINGS, DESIGN được đối chiếu lại với các file JSON do lệnh tạo ra (`results/`); điểm script được kiểm bằng `python run.py grade` và `python run.py s3 check`. Không có số đo nào được sửa tay.

## 7. Tài liệu tham khảo

- Code và dữ liệu khởi đầu của lab: repo starter `3a264d0` (`LAB 17: GPU to cluster — student starter`), dữ liệu `data/cifar10k.npz` sinh bởi `python run.py s1 data`.
- Tài liệu trong repo: `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`.