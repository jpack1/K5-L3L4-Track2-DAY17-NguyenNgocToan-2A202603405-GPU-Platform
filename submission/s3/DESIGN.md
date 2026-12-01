# LogiX-VN · phân loại ảnh kiện hàng cho 100 trạm phân loại

Số liệu máy kiểm nằm ở `design.yaml`; manifest ở `manifests/`. Bằng chứng: `results/s1.json`, `results/s2.json`, `submission/s1/OPTIMISE.md`, `submission/s2/FINDINGS.md`.

**Tóm tắt 2 phút:** 100 trạm × 2 kiện/s = 200 req/s ở đỉnh, SLO p95 200 ms. Model đạt 3 542 ảnh/s ở batch 16 trên RTX 3050 Laptop (S1); mình **giả định** một T4 đạt mức tương đương. Như vậy **cả hệ thống chỉ cần 1 GPU và chỉ dùng ~6 % công suất của nó**, và kết luận này vẫn đúng kể cả khi T4 chậm hơn tới ~10 lần (mục 3).
Phần khó của bài không phải là throughput, mà là (1) đừng để mất GPU duy nhất trong ca, (2) đừng scale theo CPU, (3) có phương án rẻ hơn hay không. Đo thêm cho câu 8: ResNet-18 trên CPU đủ cho tải này, và hòa vốn với T4 ở khoảng 1 100 req/s.

## 1. Ứng dụng và tải

Hôm nay: một trạm phân loại, một máy, camera chụp kiện hàng trên băng chuyền, model ResNet-18 ở S1 trả về loại kiện để cần gạt (diverter) đẩy kiện sang đúng làn. 100× số người dùng = 100 trạm.

Đường đi của một request:

1. Camera ở trạm cắt ảnh kiện 32×32 (vài KB), gửi HTTP tới cụm.
2. **ingest** nhận request, giải mã ảnh và gửi sang classifier.
3. **classifier** gom batch động (cửa sổ ≤ 10 ms), chạy `preprocess` trên GPU (resize 64×64 + chuẩn hoá) và ResNet-18 ở fp16 + channels_last, rồi trả về class và độ tin cậy.
4. ingest trả kết quả cho trạm. Nếu độ tin cậy < 0.6, kiện được đẩy sang làn phân loại thủ công.

| Giả định | Giá trị | Vì sao tin |
|---|---|---|
| λ peak | 200 req/s | băng chuyền ở đỉnh chạy ~2 kiện/s (7 200 kiện/giờ) × 100 trạm |
| peak / trung bình | 3 | ca đêm và giờ nghỉ chỉ còn ~1/3 → trung bình ~67 req/s, 5.76 triệu req/ngày |
| SLO p95 | 200 ms | thời gian kiện đi từ camera tới cần gạt ở tốc độ băng chuyền |

**Nếu giả định sai:** λ gấp 10 (2 000 req/s) thì vẫn vừa một GPU (sức chứa 2 125 req/s ở ρ = 0.6, xem mục 3), nhưng đã dùng tới 94 %. Chỉ cần tải tăng thêm ~6 % (vượt 2 125 req/s) là phải có GPU thứ hai. Kiến trúc giữ nguyên, chỉ đổi `maxReplicaCount`.
Nếu SLO chặt hơn, ví dụ 50 ms, thì vẫn ổn với GPU (W ≈ 20 ms), nhưng phương án CPU ở mục 8 sẽ sát giới hạn.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

| Bước | Loại | Bằng chứng |
|---|---|---|
| nhận ảnh từ 100 trạm | IO-bound | S2: W3 (chờ mạng) đạt **8.5×** với async và 8.7× với threads ở n = 8, nên một process async cũng giữ được nhiều kết nối |
| giải mã ảnh 32×32 | CPU, rất nhẹ | ảnh vài KB; S1 cho thấy làm việc này trong Python **trên từng ảnh** chính là nút thắt (chờ dữ liệu 4.6 ms/step ở baseline) |
| resize + normalize | GPU | S1 gpu-preproc: đưa sang GPU thì train 762 → 963 img/s, infer 1 907 → 3 542 img/s |
| ResNet-18 | GPU-bound khi batch lớn, bị giới hạn ở tốc độ phát lệnh khi batch nhỏ | S1 baseline: GPU chỉ bận ~45 % mỗi step ở batch 16. Lượt cuối: **15 299 img/s** ở batch 256, p50 13.7 ms |

Hệ quả cho thiết kế:

- **Tiền xử lý không làm bằng Python thuần trong nhiều process.** S2 cho thấy W1 (Python thuần) với processes chỉ lên được ~2.4× và đứng yên từ 4 lên 8 process: mỗi process tốn ~0.06 s để spawn, n tối ưu ≈ 5.7, s Amdahl ≈ 0.29. Ingest chỉ giải mã ảnh rồi chuyển tiếp; resize/normalize để GPU làm theo batch.
- **Không scale theo CPU.** S2 policy: scale theo CPU cho p95 chờ **128 s**, scale theo hàng đợi cho **1 s**. Tầng GPU và tầng chờ IO đều có CPU thấp ngay cả khi đang quá tải.
- **Ở tải này, GPU không phải nút thắt**, vì 200 req/s chỉ bằng 6 % của 3 542. Thứ quyết định độ trễ là cửa sổ gom batch và mạng.

## 3. Sizing

`replicas = ⌈λ·share / (X·ρ)⌉`, `L = λ·W`, headroom = `λ·T_cold`.

| Tầng | X mỗi replica | ρ | replicas peak | min | W | L = λW | T_cold | λ·T_cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ingest | 100 req/s (giả định, cần load test) | 0.7 | ⌈200 / 70⌉ = **3** | 2 | 10 ms | **2** | 3 s | 600 req |
| classifier | 3 542 img/s (S1 trên RTX 3050 Laptop, batch 16; giả định T4 tương đương) | 0.6 | ⌈200 / 2 125⌉ = **1** | 1 | 20 ms | **4** | 30 s | **6 000 req** |

- **Vì sao X = 3 542 mà không phải 15 299:** ở 200 req/s với cửa sổ 10 ms, mỗi batch chỉ gom được ~2 ảnh, nên không bao giờ đạt batch 256. Mình dùng số đo ở batch 16 (S1 gpu-preproc, fp32, p95 5.3 ms) làm số đại diện thận trọng. Đây không phải mức sàn: batch ~2 thì GPU còn kém hiệu quả hơn batch 16. Bù lại, ở 200 req/s thì chỉ cần X ≥ 333 img/s. `evidence.from_s1` vẫn ghi 15 299 đúng như `results/s1.json`.
- **X đo trên RTX 3050 Laptop, chưa đo trên T4; đây là giả định.** Hai GPU khác thế hệ (Ampere so với Turing), nên số thật có thể lệch nhiều. Kịch bản:
  - T4 chậm hơn 3 lần (X ≈ 1 180): sức chứa ở ρ = 0.6 là ~710 req/s, vẫn **1 replica** ở 200 req/s. Chỉ có ngưỡng tăng trưởng ở mục 1 giảm từ ~2 125 xuống ~710 req/s.
  - Muốn 200 req/s cần tới 2 replica thì T4 phải chậm hơn **~10.6 lần** (X < 333 img/s); khi đó latency mỗi batch cũng sẽ vượt mức hợp lý và phải xem lại cả SLO.
  - Việc đầu tiên khi có T4 thật: chạy `python run.py s1 bench` trên T4 rồi cập nhật X, `replicas_peak` và điểm hòa vốn ở mục 8.
- **W của classifier = 20 ms:** gồm ≤ 10 ms chờ gom batch, ~5 ms p95 tính (S1) và mạng trong cụm. L = 4 nghĩa là trung bình chỉ có 4 request đang nằm trong tầng GPU, rất xa mức đầy.
- **T_cold = 30 s chứ không phải 0.18 s.** 0.18 s ở S1 chỉ đo phần trong một process đã chạy sẵn. Pod thật còn phải kéo image, khởi động Python, `import torch`, tạo CUDA context và đọc trọng số (xem OPTIMISE.md, mục Cold start).
  Headroom λ·T_cold = **6 000 kiện**: nếu replica GPU duy nhất chết giữa ca thì 6 000 kiện sẽ tới trước khi pod mới Ready. Hàng đợi không thể giữ chúng, vì SLO là 200 ms chứ không phải 30 s. Mục 4 và 7 xử lý chuyện này bằng fallback, không bằng hàng đợi.

## 4. Kiến trúc

```mermaid
flowchart LR
  subgraph site["100 trạm phân loại"]
    cam["camera + cắt ảnh 32×32"] --> div["cần gạt"]
  end
  cam -- "HTTP · 200 req/s peak" --> ing
  subgraph k8s["Cụm Kubernetes · namespace logix-sorting"]
    ing["ingest · Deployment<br/>2–6 pod, 1 vCPU, async<br/>HPA theo request đang xử lý"]
    q[("hàng đợi trong classifier<br/>metric: classifier_queue_depth")]
    cls["classifier · Deployment<br/>1 pod × 1 T4<br/>dynamic batching ≤10 ms · fp16 · channels_last<br/>KEDA theo queue_depth + cron trước ca"]
    cpu["fallback CPU ResNet-18<br/>~300 img/s mỗi 2 vCPU (đo)"]
    ing --> q --> cls
    ing -. "classifier không Ready" .-> cpu
  end
  ing -- "class + độ tin cậy" --> div
  ing -. "độ tin cậy < 0.6 / quá tải" .-> manual["làn thủ công"]
```

| Tầng | Loại | Scale theo | Vì sao không dùng CPU |
|---|---|---|---|
| ingest | Deployment, trải trên nhiều node (`topologySpreadConstraints`) | số request đang xử lý (HPA, metric Pods) | tầng chờ IO: CPU thấp ngay cả khi đã đầy kết nối, giống W3 ở S2 |
| classifier | Deployment GPU (không dùng InferenceService vì chỉ 1 model, 1 replica; KServe chỉ thêm phần vận hành) | độ dài hàng đợi (KEDA, Prometheus) + lịch cron trước 06:00 / 14:00 / 22:00 | CPU của pod GPU chỉ phản ánh Python phát lệnh, không phản ánh hàng đợi; S2: theo CPU cho p95 128 s, theo hàng đợi 1 s |

Không dùng serverless cho tầng GPU, vì T_cold 30 s phá SLO 200 ms ngay ở request đầu tiên. Không dùng Job, vì đây là request trực tuyến chứ không phải xử lý theo lô.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại: NVIDIA T4** (Turing, 16 GB, có Tensor Core fp16). ResNet-18 nặng ~45 MB fp32, activation ở batch nhỏ không đáng kể, nên T4 là loại rẻ nhất phổ biến trên cloud mà vẫn có Tensor Core fp16. A10/L4 mạnh hơn nhưng chỉ làm phần 94 % đang thừa càng thừa hơn. (Con số 94 % dựa trên X đo trên RTX 3050 Laptop; số thật trên T4 cần đo lại, xem mục 3.)
- **Số lượng:** 1 cho tải, cộng 1 bản dự phòng nóng quanh lúc chuyển ca (cron `desiredReplicas: 2`, 40 phút × 3 ca). Cả ngày chỉ khoảng 2 GPU-giờ thêm.
- **Chia sẻ:** dùng riêng thì phí 94 % GPU. Vì vậy `design.yaml` ghi `sharing: time-slicing`: node T4 được khai báo nhiều `nvidia.com/gpu` ảo để team khác (ví dụ batch OCR hoá đơn ban đêm) chạy chung.
  - **Không dùng MIG:** T4 không hỗ trợ MIG (chỉ có ở A100/A30/H100).
  - **MPS** cho phép chạy đồng thời thật sự, nhưng một process lỗi có thể kéo theo các process khác, nên không hợp với dịch vụ trực tuyến đang chia GPU với job của team khác.
  - **Time-slicing không cách ly bộ nhớ hay độ trễ.** Job của team khác có thể làm p95 của mình tăng. Bảo vệ bằng 2 cách: (1) dùng Kueue cho mỗi team một `ClusterQueue` với `nominalQuota` GPU riêng, `logix-sorting` có quota 1 GPU không cho mượn trong giờ ca; (2) job của team khác dùng `PriorityClass` thấp hơn và chỉ được chạy ở khung đêm. Nếu p95 vượt 100 ms thì dừng chia sẻ (xem mục 7).

## 6. Manifest (đặt trong `manifests/`)

| File | Nội dung | Điểm cần chú ý |
|---|---|---|
| `classifier.yaml` | Deployment + Service tầng GPU | `nvidia.com/gpu: 1` (số nguyên); `startupProbe` chờ tới 120 s (5 s × 24) cho cold start ~30 s; `readinessProbe /ready` chỉ đạt khi trọng số đã lên GPU **và** đã chạy xong một batch khởi động (để lần nạp kernel và chọn thuật toán cuDNN đầu tiên không rơi vào request thật, như forward đầu tiên ở S1); `maxUnavailable: 0` để pod mới Ready trước khi pod cũ bị gỡ |
| `classifier-autoscale.yaml` | KEDA `ScaledObject` | trigger Prometheus `classifier_queue_depth` (ngưỡng 200); cron scale trước 10 phút mỗi ca; `cooldownPeriod: 300` vì trả thêm một lần cold start 30 s đắt hơn để T4 rảnh 5 phút (S2: scale-down vội thì phải trả cold start lần nữa) |
| `ingest.yaml` | Deployment + Service + HPA | trải trên nhiều node; HPA theo `http_requests_in_flight`, min 2, max 6; readiness chỉ đạt khi gọi được classifier |

## 7. Khi nó hỏng

| # | Tình huống (riêng của ứng dụng này) | Phát hiện bằng metric | Phản ứng |
|---|---|---|---|
| 1 | **Ánh sáng hoặc camera ở một trạm thay đổi** (đèn hỏng, ống kính bẩn, đổi góc). Model vẫn trả lời nhưng sai class, không có lỗi HTTP nào | độ tin cậy softmax trung bình và histogram class **theo từng trạm**, so với nền 7 ngày; cảnh báo khi độ tin cậy giảm > 15 % hoặc tỉ lệ một class lệch > 2× | kiện có độ tin cậy < 0.6 ở trạm đó đi làn thủ công; báo cho người phụ trách trạm; lấy mẫu ảnh để gán nhãn lại. Chỉ ảnh hưởng 1/100 trạm, không làm hỏng các trạm khác |
| 2 | **Cả 100 trạm vào ca cùng một phút** và replica GPU duy nhất đang khởi động lại hoặc đang rolling update đúng lúc đó; pod mới cần ~30 s nên 200 × 30 = 6 000 kiện tới trước khi nó Ready | `classifier_queue_depth`, p95 chờ, số pod Ready của classifier (S2: CPU vẫn thấp trong khi hàng đợi phình, nên không dùng CPU để báo) | cron chạy trước 10 phút mỗi ca để có một replica dự phòng đã sẵn sàng; chặn rollout trong khung ±15 phút quanh giờ vào ca; readiness có batch khởi động nên pod chỉ nhận request khi đã chạy nhanh |
| 3 | **Mất node GPU** (lỗi Xid, driver crash, node bị thu hồi), trong khi tầng GPU thường chỉ có 1 replica | readinessProbe lỗi; metric sức khoẻ GPU / Xid từ DCGM exporter; tỉ lệ 5xx ở ingest | ingest tự chuyển sang fallback CPU ResNet-18 (~300 img/s mỗi 2 vCPU, đủ 200 req/s với 2 pod; latency ~30 ms vẫn trong SLO); phần vượt quá đi làn thủ công; cordon node, schedule pod GPU mới |
| 4 | **Model mới (fp16, channels_last) âm thầm dự đoán khác bản fp32** (S1: agreement chỉ 0.995–0.999, không phải 1.000) | canary so dự đoán với bản fp32 tham chiếu trên tập giữ lại; agreement ≥ 98 % (cùng ngưỡng với bench S1); shadow traffic trên dữ liệu thật | chặn rollout và giữ bản cũ; tự động rollback nếu agreement trên shadow traffic giảm |

## 8. Chi phí và một phương án rẻ hơn

Giá giả định: AWS g4dn.xlarge (1 × T4) on-demand **$0.526/giờ**, tính nguyên node. Giá có thể đã đổi; cần kiểm lại trước khi dùng.

| | GPU-giờ/ngày | $/ngày | $ / 1 000 request |
|---|---:|---:|---:|
| tối thiểu (1 T4 cả ngày) | 24 | 12.62 GPU + ~2.9 CPU ingest = 15.5 | **0.0027** (15.5 / 5 760) |
| ở peak (vẫn 1 T4) | 24 | như trên | 0.0027 |
| + dự phòng nóng quanh giờ vào ca | +2 | +1.05 | ~0.0029 |

Peak không làm tăng GPU-giờ, vì đỉnh 200 req/s vẫn nằm gọn trong một T4. Chi phí gần như cố định, bất kể tải.

**Phương án rẻ hơn: chạy ResNet-18 trên CPU, không dùng GPU.** Mình đo thêm trên laptop (Ryzen 5 5600H, fp32, torch CPU, ảnh 64×64, mỗi cấu hình đo 3 s): 2 thread, batch 8 đạt **~280–310 ảnh/s, ~28 ms mỗi batch**. Số đo dao động nhiều giữa các lần chạy, nên chỉ là mức tham khảo.

- Sizing: X ≈ 300, ρ = 0.6 → 180 req/s mỗi pod 2 vCPU → ⌈200 / 180⌉ = **2 pod = 4 vCPU**.
- Chi phí: một node 4 vCPU cỡ c6i.xlarge khoảng **$0.17/giờ** (giả định, cần kiểm giá) → ~$4.1/ngày thay vì $12.6 → **~$0.0012 / 1 000 request, rẻ hơn ~2.2 lần** tính cả ingest.
- **Cái giá phải trả:**
  - Gần như không còn dư công suất (180 so với 200 req/s mỗi pod, so với 2 125 của T4), nên một đợt tải tăng đột ngột phải scale ngay.
  - Latency tăng từ ~5 lên ~28 ms (vẫn trong SLO 200 ms, nhưng sát hơn nếu SLO chặt lại).
  - Bù lại, pod CPU khởi động nhanh hơn (không có CUDA context, image nhỏ hơn) và không sợ hết GPU trong khu vực.
- **Điểm hoà vốn:** CPU tốn ⌈λ / 180⌉ × $0.085/giờ (mỗi pod 2 vCPU), GPU tốn $0.526/giờ cố định tới 2 125 req/s (nếu T4 đạt X như RTX 3050 Laptop; với T4 thật vẫn đúng chừng nào ngưỡng này còn trên ~1 100 req/s). Hai đường cắt nhau khi ⌈λ / 180⌉ > 0.526 / 0.085 ≈ 6.2, tức **λ ≈ 1 100 req/s** (~5.5× tải hiện tại). Dưới mức đó CPU rẻ hơn; trên mức đó T4 rẻ hơn và còn dư nhiều công suất.

Hai hướng khác, rẻ hơn mà vẫn giữ GPU:

- **Giữ T4 nhưng chia time-slicing với team khác** (mục 5). Nếu chia đôi chi phí node thì GPU còn ~$6.3/ngày, gần bằng phương án CPU, mà vẫn dư công suất. Cái giá: p95 phụ thuộc vào job của người khác, nên cần quota và priority.
- **Spot cho T4** (thường rẻ hơn nhiều so với on-demand) cùng với fallback CPU ở mục 7 hỏng #3. Bị thu hồi thì chạy CPU trong lúc chờ node mới. Cái giá: thêm một lần chuyển sang fallback mỗi khi bị thu hồi.

**Lựa chọn của mình: giữ T4 + time-slicing** (như `design.yaml` và manifest), trả thêm ~$8.5/ngày so với phương án CPU. Lý do:

- dư công suất gấp ~10 lần cho lúc vào ca và cho tăng trưởng;
- latency thấp hơn;
- phần thừa của GPU có thể nhường cho team khác.

Image CPU vẫn được giữ làm fallback (hỏng #3). Nếu sau 1–2 tháng số đo thật cho thấy tải ổn định dưới ~1 100 req/s và không ai dùng chung T4, thì chuyển sang chạy chính trên CPU: kiến trúc giữ nguyên, chỉ đổi tầng classifier.
