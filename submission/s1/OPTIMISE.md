# S1 · OPTIMISE

GPU: RTX 3050 Laptop (sm_86, 4 GB) · số đo từ `results/s1/bench_<tag>.json`, so sánh bằng `python run.py s1 report`.
Lượt export: `cl-infer-only` → `results/s1.json`.

## Profile baseline (trước khi sửa)

`results/s1/profile_baseline_summary.json`, batch 16, median mỗi step:
chờ dữ liệu **4.6 ms** · chuyển + tính **20.3 ms**.
Bảng profiler: GPU self time 397 ms / 35 step (~11.4 ms/step) so với ~25 ms wall/step; CPU self 1.169 s;
`nchwToNhwcKernel` 15 % thời gian GPU (3115 lần gọi); `convolution_backward` 40 %, `SGD.step` 26 %.

Nút thắt mình đọc được: GPU **đói việc**, không phải tính chậm. GPU chỉ bận ~11.4 ms trong ~25 ms mỗi step (≈45 %), còn CPU bận 1.169 s (gấp ~3 lần GPU).
Phần chờ dữ liệu (4.6 ms, ~18 %) là PIL resize + `ToTensor` từng ảnh trên CPU. Phần lớn còn lại là Python phát hàng trăm kernel nhỏ cho batch 16 (ResNet-18 forward + backward + `SGD.step` theo từng tensor) và `loss.item()` đồng bộ mỗi step.
Trong thời gian GPU có chạy thì 15 % là `nchwToNhwcKernel`: đổi layout, không phải tính toán.
Thứ tự sửa: (1) bỏ việc tiền xử lý trên CPU, (2) tăng batch để mỗi lần phát lệnh làm nhiều việc hơn, (3) fp16 + layout NHWC khi GPU đã thật sự bận.

## Bảng tổng

| Tag | Đổi gì | Train img/s | Infer img/s | p50 / p95 ms | cold s | agreement | loss tail |
|---|---|---:|---:|---|---:|---:|---:|
| baseline | — | 762 | 1907 | 3.66 / 7.43 | 0.1 | 1.000 | 1.820 |
| workers2 | `NUM_WORKERS` 0 → 2 | 497 | 208 | 3.89 / 28.48 | 8.2 | 1.000 | 1.862 |
| gpu-preproc | loader trả uint8 32×32, resize + normalize trên GPU | 963 | 3542 | 3.89 / 5.31 | 0.1 | 0.999 | 1.875 |
| infer-batch256 | `INFER_BATCH` 16 → 256 | 970 | 7831 | 29.94 / 30.74 | 0.2 | 0.995 | 1.878 |
| amp | autocast fp16 + GradScaler | 783 | 10728 | 21.31 / 21.94 | 0.2 | 0.997 | 1.920 |
| train-batch64 | `BATCH_SIZE` 16 → 64 | 2420 | 11088 | 20.85 / 21.63 | 0.2 | 0.996 | 1.653 |
| channels-last | model + input channels_last (train và infer) | 1025 | 14787 | 14.54 / 14.96 | 0.2 | 0.995 | 1.615 |
| cudnn-bench | `cudnn.benchmark = True` | 363 | 4702 | 17.60 / 145.43 | 4.9 | 0.998 | 1.720 |
| **cl-infer-only** | bỏ cudnn-bench; channels_last chỉ cho inference | **2379** | **15299** | 13.74 / 14.91 | 0.18 | 0.996 | 1.653 |

## Từng lượt

### workers2 — không giúp gì
- Nút thắt mình thấy: chờ dữ liệu 4.6 ms/step, nên thử đưa phần PIL resize sang tiến trình worker để chạy song song với bước tính.
- Đổi: `NUM_WORKERS = 2`
- Trước → sau: train 762 → 497 img/s · infer 1907 → 208 img/s · cold 0.1 → 8.2 s
- Vì sao: trên Windows DataLoader dùng `spawn`. Mỗi lần gọi `iter(loader)` sẽ tạo lại 2 tiến trình Python mới: import lại torch và torchvision, pickle dataset (mảng numpy) gửi sang từng worker. Việc này tốn vài giây mỗi epoch.
  Bench gọi `iter` ở cả lượt cold lẫn lượt đo infer, nên cold lên 8.2 s. Infer chỉ có 2000 ảnh nên chi phí spawn nằm gần trọn trong thời gian đo (2000 / 208 ≈ 9.6 s, trong khi tổng thời gian `infer_step` < 1 s).
  Ngoài spawn còn có chi phí IPC cho mỗi batch: tensor do worker tạo ra phải pickle và truyền qua queue về tiến trình chính (625 batch train mỗi epoch).
  Train: 13.1 → 20.1 s/epoch, tức mất ~7 s; spawn + IPC cộng lại mới giải thích được con số này. Phần tiết kiệm được nhiều nhất cũng chỉ 4.6 ms × 625 ≈ 2.9 s.
  Kết luận: sửa đúng chỗ nhưng sai cách. Cách đúng là bỏ hẳn việc tiền xử lý trên CPU (lượt sau).
- Code đã trả về `NUM_WORKERS = 0` ở lượt sau.

### gpu-preproc
- Nút thắt mình thấy: 4.6 ms/step chờ CPU làm PIL resize 32→64 + `ToTensor` + `Normalize` cho từng ảnh. Sau đó còn phải copy float32 64×64 sang GPU: 49 KB/ảnh, gấp 16 lần ảnh uint8 32×32 (3 KB).
- Đổi: dataset trả thẳng tensor uint8 NHWC 32×32, không qua PIL. Trên GPU, `preprocess()` làm permute → float → `interpolate` bilinear → `round_` → chuẩn hoá. `.round_()` xấp xỉ bước lượng tử hoá về uint8 của PIL. Kết quả không trùng tuyệt đối nên agreement 0.999 chứ không phải 1.000.
- Trước → sau: train 762 → 963 · infer 1907 → 3542
- Ghi chú đo: lần chạy đầu train chỉ 611 img/s; nguyên nhân là `permute` để lại layout channels_last → ResNet chạy fp32 ở NHWC. Thêm `.contiguous()` → 963. (JSON lần đầu bị ghi đè khi chạy lại cùng tag.)
- Vì sao: thời gian một step giảm từ 21 ms xuống 16.6 ms (13.1 → 10.4 s/epoch cho 625 step), khớp với phần chờ dữ liệu 4.6 ms đã mất. `preprocess()` trên GPU chạy khoảng 6 kernel cho cả batch (permute/contiguous, float, interpolate, round, sub, div) và mỗi lần gọi còn copy MEAN/STD lên GPU bằng `torch.tensor(..., device=...)`. Dù vậy vẫn không đáng kể so với việc xử lý từng ảnh bằng PIL.
  Infer tăng gần 2× vì ở batch 16, việc tiền xử lý trên CPU chiếm phần lớn thời gian mỗi batch.
  Train chưa tăng hơn được vì phần còn lại vẫn bị giới hạn ở tốc độ phát lệnh (batch 16).

### infer-batch256
- Nút thắt mình thấy: ở batch 16, mỗi batch mất ~3.9 ms dù chỉ có 16 ảnh 64×64. Profiler cho thấy GPU bận chưa tới nửa thời gian, nên phần lớn là chi phí cố định của mỗi lần forward (Python + phát ~60 kernel), không phải tính toán.
- Trước → sau: infer 3542 → 7831 · p50 3.89 → 29.94 ms
- Vì sao / đánh đổi latency: batch lớn hơn 16× nhưng thời gian một batch chỉ tăng ~7.7×. Chi phí phát lệnh giờ chia cho 256 ảnh, kernel đủ lớn để lấp đầy các SM.
  Thời gian mỗi ảnh giảm từ 0.24 xuống 0.12 ms, nhưng một request phải chờ cả batch: p50 từ 3.9 lên 30 ms.
  Với trạm phân loại cần trả lời từng kiện hàng thì đây là cái giá phải trả. Muốn giữ latency thấp thì nên dùng dynamic batching có giới hạn thời gian chờ thay vì cố định 256.

### amp
- Nút thắt mình thấy (suy luận, chưa profile lượt này): khi lên batch 256, thời gian mỗi ảnh giảm từ 0.24 xuống 0.12 ms, nên chi phí phát lệnh không còn là phần chính; infer giờ nhiều khả năng bị giới hạn bởi tính toán và băng thông bộ nhớ.
  Conv fp32 ở baseline đã chạy trên Tensor Core dưới dạng TF32 (`torch.backends.cudnn.allow_tf32` mặc định `True`). fp16 không phải từ chỗ không có Tensor Core thành có, mà cho throughput Tensor Core cao hơn TF32 và giảm một nửa lượng dữ liệu phải đọc/ghi.
- Trước → sau: train 970 → 783 · infer 7831 → 10728
- Vì sao train không tăng: train vẫn chạy batch 16, nút thắt là CPU phát lệnh chứ không phải phép tính. Tensor Core fp16 (so với TF32) chỉ làm phần GPU vốn đã rảnh xong nhanh hơn.
  Trong khi đó autocast thêm kernel cast fp32↔fp16 trước mỗi conv/linear, GradScaler thêm scale, unscale, kiểm tra inf và `update`. Kết quả là nhiều lệnh hơn trên một đường vốn đã nghẽn vì phát lệnh, nên train chậm đi.
  Infer ở batch 256 thì ngược lại: phép tính và băng thông là nút thắt, nên +37 %. Agreement 0.997 cho thấy fp16 không làm đổi dự đoán.

### train-batch64
- Nút thắt mình thấy: lượt amp cho thấy train bị giới hạn bởi số lượng step: 625 step × (vài trăm kernel + `optimizer.step` + `loss.item()` đồng bộ), mỗi step chỉ có 16 ảnh.
- Trước → sau: train 783 → 2420 · loss tail 1.920 → 1.653
- Vì sao: số step giảm 4× (625 → 157), nên chi phí cố định mỗi step (phát lệnh, SGD trên ~60 tensor tham số, đồng bộ `.item()`) cũng giảm 4×.
  Mỗi step mất 26 ms so với 20 ms trước đây, dù làm việc gấp 4 lần, nên 3.1× img/s.
  Giả thuyết (chưa có lượt đối chứng batch 64 chạy fp32): ở batch 64, fp16 của lượt amp mới bắt đầu có lợi cho train.
  Loss tail tốt hơn chứ không tệ đi: với lr 0.05 thì batch 16 cho gradient quá nhiễu, batch 64 ổn định hơn. Vẫn cần lưu ý đây chỉ là 1 epoch nên số loss chưa nói nhiều về độ chính xác cuối.

### channels-last
- Nút thắt mình thấy: profiler baseline có `nchwToNhwcKernel<float,float,float>` chiếm 15 % thời gian GPU (3115 lần gọi), và baseline chạy fp32. Nghĩa là ngay cả ở fp32/TF32, cuDNN đã chọn kernel conv NHWC, nên với tensor NCHW nó phải đổi layout trước và sau mỗi conv.
  Sau khi chuyển sang fp16 (lượt amp), kernel Tensor Core fp16 càng ưu tiên NHWC, nên đưa thẳng tensor channels_last vào càng có lợi.
- Trước → sau: train 2420 → 1025 · infer 11088 → 14787 (chạy 2 lần, lặp lại: 1052/15155 và 1025/14787)
- Vì sao: infer tăng 33 %, p50 giảm 20.9 → 14.5 ms vì không còn bước đổi layout, conv đọc thẳng NHWC.
  Train lại giảm 2.4×, lặp lại ở cả 2 lần chạy nên không phải nhiễu. Giả thuyết của mình: ở batch 64 với ảnh 64×64, cuDNN (không bật benchmark) chọn theo heuristic những kernel backward NHWC chậm hơn trên GPU này (backward cho trọng số của conv, BatchNorm NHWC). Ngoài ra gradient và momentum của SGD giờ ở dạng channels_last, có thể phát sinh thêm bước chuyển layout.
  Mình chưa profile riêng lượt này nên chưa chỉ ra được kernel cụ thể. Bằng chứng duy nhất là số đo: chỉ train chậm đi, infer vẫn nhanh hơn. Từ đó mới có lượt cl-infer-only.

### cudnn-bench — không giúp gì
- Nút thắt mình thấy: giả thuyết là cuDNN chọn kernel bằng heuristic không tối ưu (chính là thứ làm train channels_last chậm). Để cuDNN tự đo thử rồi chọn kernel nhanh nhất có thể gỡ được.
- Trước → sau: train 1025 → 363 · infer 14787 → 4702 · cold 0.2 → 4.9 s · p95 14.96 → 145.43 ms
- Vì sao: `benchmark=True` chạy thử mọi thuật toán cho **mỗi shape mới** của mỗi lớp conv, cả forward lẫn backward. Một epoch train có 2 shape (156 batch 64 + batch cuối 10000 − 156×64 = 16), infer cũng 2 shape (7 batch 256 + batch cuối 208).
  Chỉ có 157 step train và 8 batch infer, quá ít để bù chi phí autotune: epoch train từ 9.8 lên 27.5 s, cold từ 0.2 lên 4.9 s.
  Trong lượt đo infer, `per_batch_ms` là [145.4, 127.1, 49.3, 17.6, …]: 3 batch đầu vẫn chậm, batch thứ ba còn 49 ms rồi mới về ~17 ms. Vậy là pass cold chưa autotune hết (cache của cuDNN có thể khoá theo thêm yếu tố ngoài shape, ví dụ alignment của buffer; mình chưa kiểm). Với chỉ 8 batch, 3 batch chậm đó kéo p95 lên 145 ms và throughput xuống 4702.
  benchmark chỉ đáng bật khi shape cố định và job chạy đủ lâu để khấu hao chi phí autotune.

### cl-infer-only (lượt chọn)
- Đổi: bỏ `torch.backends.cudnn.benchmark = True`. Train quay về NCHW (`preprocess` mặc định `contiguous_format`, model train không chuyển layout). Chỉ `prepare_for_inference` mới chuyển model sang `channels_last`, và `infer_step` gọi `preprocess(x, torch.channels_last)`.
- Trước → sau: train 363 → 2379 (so baseline 3.12×) · infer 4702 → 15299 (so baseline 8.02×)
- Vì sao: lấy mỗi chiều cấu hình tốt nhất đã đo được. Train bằng cấu hình train-batch64 (2379 ≈ 2420, chênh trong mức nhiễu), infer bằng cấu hình channels-last (15299 ≈ 14787–15155).
  Layout bộ nhớ không đổi trọng số, nên model train ở NCHW vẫn chuyển sang channels_last để phục vụ được. Agreement 0.996 và loss tail 1.653 giống train-batch64.

## Nếu chỉ được sửa một thứ

**Tăng batch size** (train 16 → 64, infer 16 → 256). Profile baseline cho thấy nút thắt gốc là GPU bận chỉ ~45 % thời gian vì CPU phát quá nhiều lệnh nhỏ.
Batch lớn đánh thẳng vào chỗ đó: riêng hai lượt đổi batch đã cho train 3.1× (783 → 2420) và infer 2.2× (3542 → 7831). Đó là hai bước nhảy lớn nhất trong bảng, và còn là điều kiện để AMP và channels_last có tác dụng (AMP ở batch 16 còn làm train chậm đi).
Lưu ý: mình không đo riêng "chỉ tăng batch trên baseline fp32 + PIL", nên con số nếu chỉ áp dụng thay đổi này sẽ thấp hơn mức 3.1×/2.2× ở trên. Ở batch lớn, phần chờ dữ liệu trên CPU (PIL) sẽ chiếm tỉ lệ cao hơn.

## Cold start

T_cold = 0.18 s (`results/s1.json`). Gồm những phần nào (theo `run_infer` trong `lab/s1/bench.py`): load state_dict vào ResNet-18 mới tạo, `prepare_for_inference` (copy ~45 MB trọng số lên GPU + chuyển sang channels_last), `iter(loader)` (`num_workers=0` nên không spawn tiến trình), copy H2D batch đầu (256 ảnh uint8, ~0.8 MB) và forward đầu tiên.
Giả thuyết (chưa đo riêng từng phần): forward đầu tiên tốn nhiều nhất, vì lần đầu chạy autocast fp16 + NHWC phải nạp module kernel CUDA (lazy loading) và cuDNN phải chọn thuật toán bằng heuristic.
Không gồm: đọc ckpt từ đĩa (`torch.load` nằm trước `t0`) và tạo CUDA context (đã có từ lượt train). Không có `torch.compile` và không bật cudnn.benchmark, nên không có autotune; so với cudnn-bench (4.9 s) và workers2 (8.2 s) thì 0.18 s là nhỏ.

**Khác với cold start của một pod thật:** 0.18 s chỉ đo phần trong một process đã chạy sẵn. Một replica mới còn phải khởi động process Python, `import torch` + torchvision, tạo CUDA context, đọc checkpoint từ đĩa (hoặc kéo image/model qua mạng) trước khi phục vụ được request đầu tiên, nên thực tế mất cỡ vài giây trở lên. Vì vậy ở S2 không nên coi 0.18 s là thời gian scale-up của autoscaler; grader replay với T_cold 10–40 s là sát với một pod thật hơn.
