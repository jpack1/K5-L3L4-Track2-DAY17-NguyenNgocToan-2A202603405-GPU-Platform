# YOLOX-tiny · kết quả bonus


| Bước | Bằng chứng |
|---|---|
| Setup (+2) | [SETUP-yolox.md](SETUP-yolox.md), ảnh kết quả [dog_detect.jpg](dog_detect.jpg) |
| Baseline + tối ưu (+2) | [bench_yolox.py](bench_yolox.py) → [bench_results.json](bench_results.json) |
| Export ONNX (+2) | [export_onnx.py](export_onnx.py) → [onnx_results.json](onnx_results.json) |

## Baseline và tối ưu inference

Cách đo: giống `lab/s1/bench.py`: 10 lượt warm-up, 50 lượt đo, `torch.cuda.synchronize()` trước mỗi lần đọc đồng hồ, lấy median. Ảnh `dog.jpg` (768×576) nhân lên cho đủ batch, input 416×416, conf 0.25, NMS 0.45. Mỗi dòng đổi **một** yếu tố so với dòng trên.

Các stage (ms, median mỗi batch):
- `pre`: CPU, `ValTransform` của YOLOX (cv2 resize + pad + HWC→CHW) cho từng ảnh.
- `h2d`: copy batch lên GPU.
- `fwd`: forward model, gồm cả phần decode của head. Ở 2 dòng `gpupre`, stage này gồm luôn letterbox trên GPU.
- `post`: `yolox.utils.postprocess`, gồm lọc theo score và `batched_nms` của torchvision. Chạy trên GPU nhưng có vòng lặp Python theo từng ảnh.

| config | pre | h2d | fwd | post | total | p95 total | img/s | so b1-fp32 | lệch score max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b1-fp32 | 2.09 | 0.66 | 16.62 | 1.64 | 20.91 | 28.38 | 48 | 1.0× | 0 |
| b8-fp32 | 14.46 | 3.99 | 28.24 | 7.75 | 56.19 | 69.97 | 142 | 3.0× | 4e-4 |
| b8-fp16 | 16.49 | 3.94 | 18.50 | 7.88 | 47.26 | 63.74 | 169 | 3.5× | 2e-3 |
| b8-fp16-cl (channels_last) | 12.57 | 3.45 | 16.17 | 7.64 | 40.08 | 72.44 | 200 | 4.2× | 3e-3 |
| b8-fp16-cl-gpupre | — | 1.76 | 17.80 | 7.38 | 26.92 | 43.12 | **297** | **6.2×** | 5e-3 |
| b32-fp16-cl-gpupre | — | 6.64 | 64.19 | 28.89 | 100.37 | 126.26 | 319 | 6.7× | 5e-3 |

Mọi cấu hình cho **cùng số detection và cùng class** với b1-fp32 (cột `match_vs_b1_fp32` trong JSON). Box lệch tối đa 0.12 px.

Số đo đáng chú ý cho phần giải thích:
- Ở b8-fp32, `pre` (14.5 ms) + `post` (7.8 ms) chiếm 40 % tổng thời gian, gần bằng `fwd` (28.2 ms).
- fp16 giảm `fwd` từ 28.2 xuống 18.5 ms nhưng không chạm vào `pre` và `post`.
- Ở b32, `post` tăng gần tuyến tính theo batch (7.4 → 28.9 ms, gấp 3.9 lần khi batch gấp 4).
- Ở b8-fp16-cl-gpupre, nút thắt còn lại là `fwd` (66 %) và `post` (27 %).

### Giải thích (học viên tự viết)

**Nút thắt ở từng bước** (cùng cách đọc như S1: đo từng stage rồi mới sửa):

| Bước | Nút thắt trước khi sửa | Sửa | Kết quả |
|---|---|---|---|
| b1 → b8 | batch 1: `fwd` 16.6 ms cho **1 ảnh**; GPU bị giới hạn bởi tốc độ phát lệnh (giống S1 baseline: GPU chỉ bận ~45 %) | batch 8 | `fwd` chỉ 28.2 ms cho 8 ảnh (3.5 ms/ảnh), 48 → 142 img/s |
| b8-fp32 → fp16 | `fwd` 28.2 ms là stage lớn nhất | autocast fp16 | `fwd` 28.2 → 18.5 ms, nhưng tổng chỉ 56.2 → 47.3 ms (1.19×), vì `pre` + `post` (~24 ms) không đổi |
| → channels_last | đổi layout NCHW↔NHWC quanh conv fp16 (như lượt channels-last ở S1) | model + input channels_last | `fwd` 18.5 → 16.2 ms |
| → gpupre | `pre` 12.6 ms: cv2 resize + pad cho từng ảnh trong vòng lặp Python trên CPU, rồi copy float32 | copy uint8 lên GPU, letterbox trên GPU cho cả batch | bỏ được `pre`, `h2d` 3.45 → 1.76 ms, `fwd` +1.6 ms; tổng 40.1 → 26.9 ms |

`pre` đổi từ 14.5 sang 16.5 rồi 12.6 ms giữa các dòng dù code tiền xử lý không đổi. Đó là nhiễu CPU của laptop (boost và nhiệt), không phải tác dụng của fp16 hay channels_last.

**Vì sao gpupre giúp nhiều hơn fp16:**
- fp16 chỉ rút ngắn `fwd` khoảng 9.7 ms, trong khi gpupre bỏ hẳn 12.6 ms `pre`.
- `pre` là vòng lặp tuần tự theo từng ảnh trên CPU (~1.6–1.8 ms/ảnh), nên tăng tuyến tính theo batch. Trên GPU, letterbox cả batch chỉ là vài kernel, tốn khoảng 1.6 ms.
- `h2d` cũng giảm khoảng một nửa: ảnh gốc uint8 768×576×3 ≈ 1.3 MB so với tensor float32 416×416×3 ≈ 2.1 MB mỗi ảnh.
- Đây là bài học Amdahl của S1/S2: tăng tốc phần đã nhanh (GPU) thì lợi ít; bỏ phần tuần tự trên CPU thì lợi nhiều.

**Vì sao `post` tăng gần tuyến tính theo batch** (7.4 → 28.9 ms khi batch tăng từ 8 lên 32):
`yolox.utils.postprocess` có vòng `for` Python **theo từng ảnh**. Mỗi ảnh: lọc theo score bằng boolean mask, `torch.cat`, rồi gọi `batched_nms` riêng.
Boolean indexing buộc CPU chờ GPU (phải biết số phần tử còn lại), nên mỗi ảnh tốn một khoản cố định gồm phát vài kernel nhỏ + một lần đồng bộ, khoảng 0.9 ms/ảnh, bất kể batch lớn đến đâu. Batch lớn không gộp được phần này.
Cách sửa (chưa làm): lọc score cho cả batch một lần, rồi gọi **một** `batched_nms` với index = `image_id * num_classes + class`, hoặc dùng NMS trong TensorRT/ONNX (EfficientNMS).

**Chọn cấu hình:**
- **Theo SLO latency:** b1-fp32 có p50 20.9 / p95 28.4 ms cho một ảnh và không phải chờ gom batch. Nếu chấp nhận gom 8 ảnh thì b8-fp16-cl-gpupre có p95 43 ms cho cả batch, throughput gấp 6.2 lần. Nên dùng dynamic batching với cửa sổ chờ ngắn, như classifier ở S3.
- **Theo throughput:** **b8-fp16-cl-gpupre (297 img/s)**. Lên b32 chỉ được thêm 7 % (319 img/s) nhưng latency gấp 3.7 lần (26.9 → 100.4 ms), vì `post` tăng tuyến tính và GPU đã gần đầy ở batch 8. Muốn tăng tiếp thì phải sửa `post` (NMS cho cả batch) trước, không phải tăng batch.
- Mọi cấu hình đều cho cùng số detection và cùng class với b1-fp32 (box lệch tối đa 0.12 px), nên các tối ưu không làm đổi kết quả.

## Export ONNX → ONNX Runtime GPU

- Export bằng `torch.onnx.export(..., opset_version=17, dynamo=False)`, batch động. File 20.3 MB ở `data/yolox/yolox_tiny.onnx`, không commit.
- Chạy bằng onnxruntime-gpu 1.24.4, CUDAExecutionProvider (xem lỗi 3 trong SETUP).

| batch 8, fp32 | forward median (ms) |
|---|---:|
| PyTorch CUDA | 30.9 |
| ORT CUDA EP (gồm copy host↔device trong `sess.run`) | 35.5 |

Độ lệch output, cùng một ảnh, so với PyTorch CPU fp32:

| Runtime | box: lệch tương đối max | score: lệch max |
|---|---:|---:|
| PyTorch GPU (cuDNN TF32 bật, mặc định) | 2.9e-02 | 5.7e-03 |
| PyTorch GPU (TF32 tắt) | 3.6e-05 | 3.6e-06 |
| ORT CUDA EP | 4.4e-02 | 9.8e-03 |
| ORT CPU EP | 4.3e-05 | 5.5e-06 |

- Lệch tuyệt đối lớn nhất (4.0 px ORT CUDA so với PyTorch GPU, ghi trong `onnx_results.json`) nằm ở các anchor có objectness ≈ 0, tức bị lọc bỏ trước NMS.
- Sau postprocess, hai bên cho cùng 5 detection và cùng class.
- ONNX khớp PyTorch tới ~1e-5 khi cả hai tính fp32 thật (CPU). Phần lệch lớn chỉ xuất hiện khi conv chạy bằng TF32 trên GPU.

### Giải thích (học viên tự viết)

**Vì sao ORT CUDA chưa nhanh hơn PyTorch (35.5 so với 30.9 ms):**
- **Không so cùng điều kiện.** `sess.run` nhận và trả mảng numpy, nên mỗi lần gọi phải copy input lên GPU (8 × 3 × 416 × 416 float32 ≈ 16.6 MB) và copy output về. Số 30.9 ms của PyTorch thì đo khi input đã nằm sẵn trên GPU. Phần chênh ~4.6 ms cùng cỡ với thời gian copy 16.6 MB qua PCIe của laptop.
  Muốn so công bằng phải dùng **IO binding** (`sess.io_binding()`, bind tensor đã nằm trên GPU) để đo riêng phần tính. Mình chưa đo lại theo cách này.
- **Cả hai cùng chạy fp32 (TF32).** ORT CUDA EP cũng dùng TF32 cho conv (độ lệch của nó cùng cỡ với PyTorch khi bật TF32), nên phần tính chạy cùng một loại kernel cuDNN, không có lý do để nhanh hơn nhiều.
- Lợi thế của ONNX nằm ở các bước sau: **TensorRT EP** (gộp layer, fp16/int8, chọn kernel theo đúng shape), model fp16, và triển khai không cần cài PyTorch. Chỉ đổi runtime mà giữ fp32 thì chưa có lợi.

**TF32 là gì:** định dạng mà Tensor Core của Ampere dùng cho conv/matmul fp32. Nó giữ 8 bit mũ như fp32 (cùng phạm vi giá trị) nhưng chỉ 10 bit phần định trị như fp16, tức khoảng 3 chữ số thập phân thay vì 7.
PyTorch bật TF32 mặc định cho cuDNN (`torch.backends.cudnn.allow_tf32 = True`), nên conv "fp32" trên RTX 3050 thực ra chạy TF32. Đó là lý do lệch 2.9e-02 khi bật TF32 và chỉ 3.6e-05 khi tắt. Cũng vì thế, ONNX khớp PyTorch tới ~1e-5 trên CPU: phần export đúng, phần lệch đến từ cách tính trên GPU.

**Vì sao độ lệch này chấp nhận được:**
- Lệch tuyệt đối lớn nhất (4.0 px) nằm ở các anchor có objectness ≈ 0. Chúng bị loại bởi ngưỡng conf 0.25 trước NMS nên không bao giờ thành detection. Lệch trung bình chỉ 0.002.
- Sau postprocess, ORT CUDA và PyTorch cho cùng 5 detection và cùng class. Trong bench, mọi cấu hình lệch box tối đa 0.12 px.
- Với detection, cái cần giữ là quyết định cuối (có/không có vật, class, box sai lệch dưới 1 px), không phải từng giá trị thô. Đây cũng là cách bench S1 kiểm `agreement` thay vì so logits.
- Nếu ứng dụng cần đúng từng bit (ví dụ so sánh hồi quy giữa các phiên bản), tắt TF32 khi kiểm tra và chấp nhận chạy chậm hơn.
