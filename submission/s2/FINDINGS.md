# S2 · FINDINGS

Máy: 6 nhân vật lý / 12 luồng (SMT), Windows 11 (`spawn`), Python 3.14.10 có GIL.
Bằng chứng: `results/s2/matrix.json` (n = 8), `results/s2/scale_w1_processes.json`, `results/s2/autoscale_{cpu,queue}_sim.json`.
Dự đoán commit ở `1a12513` (`S2: predictions`) trước lần đo `47a1870`.

## 1. Dự đoán so với số đo (speed-up so với sequential, n = 8)

| Ô | Dự đoán | Đo được | Thời gian (seq → mode) |
|---|---:|---:|---|
| w1 threads | 1.0 | 0.98 | 1.96 → 2.00 s |
| **w1 processes** | **3.5** | **2.28** | 1.96 → 0.86 s |
| w1 async | 1.0 | 0.93 | 1.96 → 2.12 s |
| **w2 threads** | **4.5** | **7.43** | 1.32 → 0.18 s |
| **w2 processes** | **3.0** | **1.95** | 1.32 → 0.68 s |
| w2 async | 1.0 | 1.00 | 1.32 → 1.32 s |
| w3 threads | 7.5 | 8.71 | 7.09 → 0.81 s |
| **w3 processes** | **4.5** | **5.45** | 7.09 → 1.30 s |
| w3 async | 7.5 | 8.52 | 7.09 → 0.83 s |

Đoán đúng hướng ở cả 9 ô: GIL chặn thread ở W1, async không giúp gì cho việc tính trên CPU, IO-bound thì thread và async gần như đạt n. Các ô lệch nhiều (in đậm) đều lệch vì mình ước lượng sai **chi phí cố định** của process và **phần cứng** (SMT).

**w1 processes: 2.28 thay vì 3.5.**
Tổng việc tuần tự chỉ ~2 s, nên chi phí khởi động pool chiếm một phần lớn.
Theo mô hình fit ở mục 2, pool 8 process tốn ~0.18 + 0.061 × 8 ≈ 0.67 s chỉ để spawn: mỗi process mới phải khởi động interpreter, import `lab.s2.workloads`, nhận task qua pickle.
Phần tính thật, nếu chia đều, còn ~2.0 / 8 ≈ 0.25 s.
0.67 + 0.25 ≈ 0.9 s, khớp với 0.86 s đo được. (8 process chạy trên 6 nhân vật lý, nên process thứ 7–8 chỉ có luồng SMT. Trong mô hình T(n) này, ảnh hưởng đó bị gộp vào hệ số b chứ không tách riêng; xem mục 2.) Dự đoán của mình (~0.5 s spawn) thấp hơn thực tế.

**w2 threads: 7.43 thay vì 4.5, vượt cả 6 nhân vật lý.**
Mình đã nghĩ SMT không giúp cho SHA-256, nhưng thực tế ngược lại.
Mỗi khối SHA-256 là một chuỗi phép tính phụ thuộc nhau, nên một luồng bị giới hạn bởi độ trễ chứ không phải băng thông, và để trống nhiều cổng thực thi. Luồng SMT anh em lấp đúng những chỗ trống đó, nên 8 thread trên 12 luồng logic gần như song song hoàn toàn.
Hai điều kiện khác cũng thuận lợi: hashlib nhả GIL trong suốt `update()` của khối 1 MB, và `_BLOCK` (1 MB, chỉ đọc) nằm gọn trong cache nên không bị nghẽn băng thông RAM.
Đây là giả thuyết khớp với số đo; mình chưa kiểm bằng cách cố định thread vào nhân (affinity).

**w2 processes: 1.95 thay vì 3.0.**
Cùng chi phí spawn như W1 (~0.5–0.67 s), nhưng phần tính của W2 còn ngắn hơn: song song hoá tốt (theo w2 threads) chỉ còn ~0.18 s.
0.18 + ~0.5 ≈ 0.68 s, nghĩa là ~3/4 thời gian là chi phí khởi động pool. Với task ngắn và có nhả GIL, thread thắng process gần 4 lần (7.43 so với 1.95).

**w3 processes: 5.45 thay vì 4.5.**
Dự đoán 4.5× tương ứng tổng ~1.58 s, tức mình đã ngầm tính ~0.8 s chi phí cho process. Thực tế 1.30 − 0.81 (threads) ≈ 0.49 s.
Ở W3, process chủ yếu nằm chờ socket chứ không tranh nhân CPU, nên chỉ còn chi phí spawn, không có thêm phần "8 process trên 6 nhân" như W1. Lệch vừa, và lệch theo hướng ngược với W1/W2.

**w3 threads / async vượt n = 8 (8.71 và 8.52).**
Tuần tự mất 7.09 / 96 ≈ 74 ms mỗi lời gọi: 60 ms chờ server, ~14 ms còn lại là connect TCP, đóng socket và Python.
Khi chạy 8 lời gọi cùng lúc, phần 14 ms đó cũng chồng lên thời gian chờ của các lời gọi khác, nên thời gian mỗi lượt ~68 ms chứ không phải 74 ms. Kết quả là speed-up nhỉnh hơn 8 một chút.
Đây là suy luận từ số đo, mình chưa đo riêng thời gian connect.

**w1 async 0.93 (chậm hơn tuần tự 8 %).** `_cpu_in_loop` vẫn chạy tuần tự, chỉ thêm chi phí tạo event loop và coroutine, vốn rất nhỏ. Phần lệch còn lại nhiều khả năng là nhiễu giữa các lần chạy (turbo/nhiệt của laptop), vì mình chỉ đo một lần.

## 2. Amdahl cho W1 processes

| n | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| thời gian (s) | 2.23 | 1.30 | 0.91 | 0.91 |
| S(n) đo được | 1.00 | 1.71 | 2.45 | 2.44 |
| hiệu suất S(n)/n | 100 % | 86 % | 61 % | 30 % |
| Amdahl, s = 0.29 | 1.00 | 1.55 | 2.14 | 2.64 |

Fit bình phương tối thiểu cho **s ≈ 0.29**. Hiểu theo Amdahl: ~29 % công việc không song song được, nên speed-up tối đa là 1/s ≈ 3.4× dù có bao nhiêu process.

Nhưng fit kém, và cái sai có hệ thống: Amdahl dự đoán thấp hơn ở n = 2 và 4 (1.55, 2.14 so với 1.71, 2.45), lại dự đoán cao hơn ở n = 8 (2.64 so với 2.44). Từ 4 lên 8 process, thời gian không giảm chút nào (0.910 → 0.914 s).
Amdahl giả định phần tuần tự là **một tỉ lệ cố định** của công việc và không phụ thuộc n. Ở đây phần "không song song" lại **tăng theo n**, vì mỗi process thêm vào lại phải trả chi phí spawn của nó.

Mô hình khớp hơn nhiều là T(n) = a + b·n + W/n. Fit theo bình phương tối thiểu:

T(n) ≈ 0.18 s + 0.061 s · n + 1.99 s / n  → dự đoán 2.23 / 1.29 / 0.92 / 0.91 s, sai lệch < 0.01 s ở cả 4 điểm.

- a ≈ 0.18 s: chi phí cố định của pool (tạo/đóng `ProcessPoolExecutor`, gom kết quả).
- b ≈ 0.06 s mỗi process: spawn một interpreter trên Windows, import module, pickle task. Hệ số này cũng gộp luôn việc process thứ 7–8 chỉ có luồng SMT nên tính chậm hơn.
- W ≈ 2.0 s: phần tính thật, chia đều cho các process (khớp với 1.96 s tuần tự trong matrix).

Hệ quả: T(n) nhỏ nhất ở n = √(W/b) ≈ 5.7, nên thêm process quá ~6 thì phần spawn tăng thêm bù hết phần tính giảm đi.
Điểm tối ưu này trùng với 6 nhân vật lý, cũng là giới hạn thứ hai: với Python thuần, process thứ 7 và 8 chỉ chạy trên luồng SMT nên gần như không tính nhanh thêm. Với 2 s việc thì không tách được hai nguyên nhân này; muốn tách thì phải tăng `W1_STEPS` (W lớn hơn thì chi phí spawn chiếm tỉ lệ nhỏ hơn) rồi xem đường cong có tiếp tục lên tới 6 hay không.

Bài học: s = 0.29 không phải "29 % code là tuần tự". Nó là chi phí khởi động bị ép vào một tỉ lệ cố định. Job càng ngắn thì s càng lớn, nên với tác vụ ngắn phải giữ pool sống (tái sử dụng worker) thay vì spawn mỗi lần. Đây cũng là lý do T_cold quan trọng ở phần autoscale.

## 3. Policy CPU (HPA) so với policy queue

Mô phỏng mặc định: seed 1475, 90 s trace, 1692 task (đỉnh 52 task/s), capacity 8 task/s mỗi worker, `cold_s` = 0.18 s (T_cold từ S1).

| | cpu (HPA, target 60 %) | queue |
|---|---:|---:|
| p95 thời gian chờ | 128 s | 1 s |
| tỉ lệ vi phạm SLO 2 s | 91.8 % | 0 % |
| task-giây trễ quá SLO | 106 095 | 0 |
| worker-giây | 213 | 290 |
| **cost** (worker-s + 0.2 × trễ) | **21 432** | **290** |
| số worker tối đa | 1 | 7 |
| số lần scale | 0 | 10 |
| hàng đợi dài nhất | 1 067 task | 65 task |
| thời gian đến khi phục vụ xong | 213 s | 90 s |

**Vì sao policy CPU không scale lần nào:** worker IO-bound bận 100 % cũng chỉ dùng ~15 % CPU (`CPU_PER_BUSY = 0.15`). CPU cao nhất trong trace đúng bằng 0.15.
Với target 0.6, tỉ lệ 0.15 / 0.6 = 0.25 nên HPA luôn muốn **giảm** worker, và bị kẹp ở `MIN_WORKERS = 1`.
Một worker phục vụ 8 task/s trong khi tải lên tới 52 task/s, nên hàng đợi phình tới 1 067 task và phải mất thêm 123 s sau khi trace kết thúc mới xử lý hết. Worker-giây thấp (213) chỉ vì nó không chịu thêm máy; cái giá là 106 095 task-giây trễ.

**Policy queue** nhìn vào chính tín hiệu tải: ước lượng tốc độ đến λ (task được phục vụ + phần hàng đợi tăng thêm, làm mượt), cần λ / (capacity × 0.8) worker cho tải hiện tại, cộng thêm worker để xả backlog trong một khoảng cold start.
Nó đếm cả worker đang khởi động vào `current` nên không gọi trùng, và chỉ scale-down khi đề xuất thấp hơn đã giữ trong một khoảng `cold_s`.
Kết quả: tối đa 7 worker, hàng đợi không quá 65 task, p95 1 s và không vi phạm SLO. Nó trả thêm 36 % worker-giây (290 so với 213) nhưng **cost thấp hơn ~74 lần**.

Trong mô phỏng mặc định, cửa sổ chống scale-down thực tế không có tác dụng. `cold_s` = 0.18 s trong khi policy ra quyết định mỗi 5 s, nên "giữ trong một khoảng `cold_s`" chỉ gồm đúng lần quyết định hiện tại, tức là scale-down ngay. Đó là lý do policy queue scale tới 10 lần trong 90 s.
Cửa sổ giữ chỉ thật sự có tác dụng khi T_cold dài (10–40 s): khi đó nó gồm 2–8 lần quyết định gần nhất, nên một lần tải giảm ngắn không làm mất worker mà sau đó lại phải trả cold start để có lại.

Lưu ý: mô phỏng mặc định dùng T_cold = 0.18 s của S1, nhẹ hơn nhiều so với một pod thật (xem `submission/s1/OPTIMISE.md`, mục Cold start). `python run.py grade` replay policy trên 6 seed công khai trong `grader/reference_costs.json` (seed 11–13, cold 10 s và 40 s): policy queue đạt cả 6, cost bằng ×0.83–1.05 so với tham chiếu. Kết quả trên seed ẩn chỉ có ở lượt chấm chính thức và hiện chưa biết. Khi T_cold dài, `horizon = max(DECIDE_EVERY, cold_s)` làm policy xả backlog chậm hơn nhưng bớt scale thừa, và cửa sổ giữ scale-down dài ra để không phải trả cold start lần nữa.
Bài học: autoscale theo CPU chỉ đúng khi CPU là tài nguyên nghẽn; với dịch vụ chờ IO hoặc GPU ở phía sau, phải scale theo hàng đợi hoặc độ trễ.
