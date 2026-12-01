# Bonus · bằng chứng


## 1. gloo all-reduce so với công thức ring (+2)

- Script: [allreduce/allreduce_gloo.py](allreduce/allreduce_gloo.py) · kết quả: [allreduce/allreduce_results.json](allreduce/allreduce_results.json)
- Lệnh: `.venv/Scripts/python submission/bonus/allreduce/allreduce_gloo.py`
- Cách đo: backend gloo trên CPU, `spawn`, mỗi process `torch.set_num_threads(1)`, 3 lượt warm-up + median 20 lượt, `barrier` trước mỗi lượt, lấy thời gian của **rank chậm nhất**.
  B đo trong cùng lần chạy bằng `send/recv` giữa 2 process, lấy thời gian phía **nhận**: **B = 2.62 GB/s**.
- Công thức ring: `t = 2(N−1)/N · S / B`.

| N | S (MB) | đo (ms) | ring (ms) | đo / ring |
|---:|---:|---:|---:|---:|
| 2 | 1 | 11.43 | 0.40 | 28.6 |
| 2 | 4 | 14.70 | 1.60 | 9.2 |
| 2 | 16 | 87.94 | 6.40 | 13.8 |
| 2 | 64 | 339.06 | 25.59 | 13.3 |
| 4 | 1 | 1.69 | 0.60 | 2.8 |
| 4 | 4 | 8.07 | 2.40 | 3.4 |
| 4 | 16 | 37.96 | 9.60 | 4.0 |
| 4 | 64 | 155.94 | 38.39 | 4.1 |

Ghi chú đo:
- Lượt đầu (B đo ở phía gửi, process con không giới hạn thread, chỉ lấy rank 0) cho B = 9.08 GB/s và tỉ lệ 14–91×; đã sửa cả ba lỗi đo trước khi lấy bảng trên.
- **N = 2 chậm hơn N = 4 về thời gian tuyệt đối** và lặp lại khi đảo thứ tự chạy (4 → 2 → 3): 64 MB mất 173 / 393 / 165 ms với N = 4 / 2 / 3.

### Giải thích (học viên tự viết)

**Công thức ring chỉ là cận dưới, tính riêng phần băng thông.** `2(N−1)/N · S / B` giả định ba điều:
- mỗi bước chỉ tốn thời gian truyền dữ liệu;
- N đường truyền chạy đồng thời, mỗi đường đều đạt B;
- phép cộng (reduce) không tốn gì.

Trên một laptop thì cả ba đều sai:

- **Phép cộng trên CPU.** Mỗi phần tử nhận được phải đọc, cộng và ghi lại trên một luồng (`set_num_threads(1)`). Với 64 MB thì phần này chạy ở tốc độ bộ nhớ, không còn là "miễn phí".
- **Copy qua loopback.** gloo gửi bằng TCP qua 127.0.0.1. Mỗi lần gửi là copy user → kernel → user, CPU phải làm, không có DMA như NIC thật.
- **Các đường truyền tranh cùng tài nguyên.** B = 2.62 GB/s đo khi **chỉ một cặp** process truyền. Trong ring N = 4 có 4 cặp truyền cùng lúc, cộng phép cộng, tất cả chia chung 6 nhân và một bus bộ nhớ, nên mỗi đường đạt ít hơn B nhiều.
  Dấu hiệu: với N = 4, tỉ lệ đo/ring **tăng** theo kích thước (2.8 → 3.4 → 4.0 → 4.1). Nếu phần lệch là độ trễ cố định mỗi bước thì tỉ lệ phải **giảm** khi S lớn lên. Vậy phần lệch nằm ở băng thông hiệu dụng, khớp với ba nguyên nhân trên.
- **Độ trễ mỗi bước** (2(N−1) bước, mỗi bước có chi phí khởi tạo gửi/nhận) chỉ đáng kể ở 1 MB.

**N = 2 bất thường**, chậm hơn N = 4 cả về thời gian tuyệt đối (64 MB: 339 so với 156 ms), và lặp lại khi đảo thứ tự chạy, nên không phải do nóng máy hay thứ tự.
Với N = 2, băng thông all-reduce hiệu dụng chỉ khoảng 64 MB / 0.339 s ≈ 0.2 GB/s, tức chậm hơn send/recv giữa **chính hai process đó** tới ~13 lần. Như vậy vấn đề không nằm ở đường truyền mà ở cách gloo làm all-reduce khi N = 2.
Giả thuyết (chưa kiểm): gloo chọn thuật toán và cách chia chunk theo N và kích thước tensor. Với N = 2, mỗi chunk là S/2 (32 MB ở 64 MB), lớn hơn L3 16 MB của 5600H, nên phần truyền và phần cộng khó gối lên nhau. Riêng 1 MB mất 11.4 ms (so với 1.7 ms ở N = 4) gợi ý có thêm một độ trễ cố định riêng cho trường hợp 2 rank.
Muốn kiểm thì profile gloo hoặc chạy lại N = 2 với tensor chia nhỏ (gọi all-reduce trên nhiều tensor 1–4 MB). Mình chưa làm bước này.

**Ý nghĩa cho cụm thật:** công thức ring đúng khi băng thông mạng là thứ chậm nhất, ví dụ NIC 10–100 Gb/s giữa các node và NCCL dùng GPU để cộng. Trên một máy CPU, thứ chậm nhất là CPU và bộ nhớ, nên phải đo, không suy ra từ công thức.

## 2. Verification ladder trên GPU local (+1)

- Script: [gpu-local/verify_ladder.py](gpu-local/verify_ladder.py) · output: [gpu-local/ladder_output.txt](gpu-local/ladder_output.txt) — 7/7 bậc PASS.
- Các bước cài đã chạy trong phiên này:
  ```
  python -m venv .venv
  .venv/Scripts/python -m pip install -r requirements.txt
  .venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  ```
  Chọn wheel `cu128` vì `nvidia-smi` báo driver 576.28 hỗ trợ CUDA ≤ 12.9.
- **Khai rõ:** driver NVIDIA 576.28 đã có sẵn trên laptop từ trước, không cài trong phiên này; không cài CUDA Toolkit (runtime CUDA và cuDNN đi kèm wheel PyTorch). Phần "tự cài" chỉ gồm PyTorch.

| Bậc | Kiểm gì | Kết quả |
|---|---|---|
| 1 | phần cứng + driver (`nvidia-smi`) | RTX 3050 Laptop, driver 576.28, CUDA ≤ 12.9, sm 8.6 |
| 2 | wheel PyTorch / CUDA runtime | torch 2.11.0+cu128, có `sm_86` |
| 3 | runtime thấy GPU, arch khớp | sm_86, 4.0 GiB, 16 SM |
| 4 | copy H2D/D2H + kernel | khớp CPU |
| 5 | cuBLAS fp32/fp16 | sai số max so với fp64: 5.6e-05 / 4.8e-02 |
| 6 | cuDNN conv | cuDNN 9.19, sai số 7.2e-07 |
| 7 | model framework | ResNet-18 argmax GPU = CPU |

### Giải thích (học viên tự viết)

**Thứ tự quan trọng vì mỗi bậc đứng trên bậc dưới nó**, giống các tầng trong [STACK.md](../s1/STACK.md): phần cứng → driver → CUDA runtime → thư viện (cuBLAS/cuDNN) → framework → model.
Nếu chạy thẳng bậc 7 (model) mà lỗi, thông báo thường chỉ là "CUDA error" hoặc kết quả sai, không cho biết tầng nào hỏng. Đi từ dưới lên thì bậc đầu tiên FAIL chỉ đúng tầng cần sửa, và các bậc trên nó chưa cần xét.

| Bậc hỏng | Tầng thường gây lỗi | Ví dụ |
|---|---|---|
| 1 | phần cứng / driver | chưa cài driver, GPU bị tắt (laptop Optimus), `nvidia-smi` không chạy |
| 2 | wheel PyTorch | cài nhầm wheel CPU-only, hoặc wheel build cho CUDA mới hơn driver (STACK.md câu 1: `cu130` trên driver ≤ 12.9) |
| 3 | arch | wheel không có SASS/PTX cho sm của GPU (GPU quá mới hoặc quá cũ so với wheel) → "no kernel image is available" |
| 4 | runtime ↔ driver, bộ nhớ | copy hoặc kernel đơn giản lỗi/sai: driver hỏng, hết VRAM, lỗi phần cứng |
| 5 | cuBLAS | thiếu/lệch DLL cuBLAS; sai số lớn bất thường. fp32 lệch 5.6e-05 (đã tắt TF32) là bình thường; fp16 lệch 4.8e-02 cũng bình thường vì fp16 chỉ có ~3 chữ số thập phân và sai số cộng dồn theo chiều k |
| 6 | cuDNN | thiếu hoặc lệch phiên bản cuDNN (lỗi 3 trong SETUP YOLOX là cùng loại: ORT cần CUDA 13 trong khi driver chỉ hỗ trợ 12.9) |
| 7 | framework / model | op không có kernel CUDA, lệch dtype/layout, hoặc lỗi trong code model. Đến đây mới là lỗi "của mình" |

Bậc 5–7 so với CPU chứ không chỉ kiểm "chạy được không", vì lỗi nguy hiểm nhất là chạy được nhưng ra số sai.

## 3. Python 3.14t (free-threaded), W1 với threads (+1)

- Script: [freethreaded/w1_gil_vs_nogil.py](freethreaded/w1_gil_vs_nogil.py) · kết quả: [w1_gil.json](freethreaded/w1_gil.json), [w1_nogil.json](freethreaded/w1_nogil.json)
- Cài 3.14t (bản standalone, không đụng Python hiện có):
  ```
  .venv/Scripts/python -m pip install uv          # uv 0.13.10
  .venv/Scripts/python -m uv python install 3.14t # cpython-3.14.10+freethreaded-windows-x86_64
  ```
- Dùng đúng workload W1 và runner của S2 (`lab.s2.measure.time_one`), n = 8, median 3 lượt.

| Interpreter | GIL lúc chạy | sequential (s) | threads (s) | processes (s) | threads speed-up | processes speed-up |
|---|---|---:|---:|---:|---:|---:|
| 3.14.10 (thường) | bật | 2.06 | 2.01 | 0.91 | **1.02×** | 2.26× |
| 3.14.10t (free-threaded) | tắt | 2.18 | 0.50 | 1.03 | **4.33×** | 2.12× |

### Giải thích (học viên tự viết)

**Bỏ GIL thì thread chạy song song thật:** 1.02× → **4.33×**, cùng workload W1, cùng runner, cùng máy. Đây đúng là thứ mà matrix S2 (w1 threads 0.98×) không làm được.

**Vì sao 4.33× mà không phải 8×:**
- 8 thread nhưng chỉ có **6 nhân vật lý**. W1 là vòng lặp Python thuần, hai luồng SMT trên một nhân tranh cùng bộ giải mã và ALU, nên trần thực tế gần 6× chứ không phải 8×.
- Khi cả 6 nhân cùng bận, xung nhịp boost của laptop giảm so với lúc chỉ một nhân chạy (lượt sequential), nên mỗi nhân chạy chậm hơn.
- Bản free-threaded còn có chi phí riêng khi nhiều thread chạy: đếm tham chiếu (refcount) phải đồng bộ giữa các thread.
- 16 task chia cho 8 thread là 2 lượt; thread nào xong trước phải chờ thread chậm nhất.
- Mình không đo riêng từng yếu tố. Đây là các nguyên nhân hợp lý; ước lượng sơ bộ ~6 × 0.8 ≈ 4.8× là cùng cỡ với 4.33×.

**Vì sao sequential của 3.14t chậm hơn ~6 % (2.18 so với 2.06 s):** bản free-threaded trả giá cho việc không có GIL ngay cả khi chỉ có một thread. Refcount và khoá trên từng object đắt hơn, và một số tối ưu của interpreter bị hạn chế. Tài liệu CPython cho biết bản này chậm hơn bản thường vài phần trăm khi chạy đơn luồng, khớp với mức 6 % đo được. Lượt processes của 3.14t cũng chậm hơn chút (2.12× so với 2.26×) vì cùng lý do.

**Vì sao threads thắng processes ở đây** (0.50 s so với 1.03 s): FINDINGS mục 2 cho thấy processes trên Windows trả chi phí spawn T(n) ≈ 0.18 + 0.061·n s, tức ~0.67 s ở n = 8, trong khi cả việc W1 chỉ ~2 s.
Thread không phải spawn interpreter mới, không pickle task. Khi GIL không còn chặn, thread có được song song mà không mất chi phí khởi động, nên với task ngắn thì thread thắng.
Process vẫn có ích khi cần cách ly (một worker crash không kéo theo các worker khác) hoặc khi thư viện C chưa an toàn khi chạy không có GIL.

## 4. YOLOX (+2/+2/+2)

Đặt ở thư mục riêng theo đề: [submission/yolox/](../yolox/README.md): setup ([SETUP-yolox.md](../yolox/SETUP-yolox.md)), tối ưu inference (6.2× ở batch 8), export ONNX chạy trên ONNX Runtime CUDA EP.
