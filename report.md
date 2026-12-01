# Báo cáo Day 17 · MLP, CNN và cải tiến chịu dịch

Tất cả số đo lấy từ `results.csv` (CPU, `n_train = 55000`, 2 epoch). Accuracy ghi theo tỉ lệ 0–1.

**Cấu hình chọn: `cnn` · `w8-flatten-aug2`** (CNN gốc + random shift ±2 px lúc train).

## 1. MLP và CNN: số tham số và `val_acc`

| Model | params | val_acc (3 seed) | test_acc (3 seed) |
|---|---|---|---|
| raw_mlp `default` | 50,890 | 0.9523 ± 0.0041 | 0.9583 ± 0.0034 |
| cnn `w8-flatten` | 9,098 | 0.9809 ± 0.0012 | 0.9847 ± 0.0011 |

CNN có ít hơn MLP khoảng 5.6 lần số tham số nhưng `val_acc` cao hơn khoảng 2.9 điểm phần trăm. Lý do là CNN dùng chung kernel: mỗi kernel 3×3 chỉ có 9 trọng số cho mỗi cặp kênh vào/ra, và cùng kernel đó được nhân với mọi ô 3×3 của ảnh (với `unfold`, mọi cột dùng chung một ma trận `w`). Một nét cong hay nét thẳng học ở góc trái được nhận ra ở mọi vị trí khác mà không tốn thêm tham số. MLP phải học riêng một trọng số cho từng cặp (pixel, nơ-ron) nên tốn tham số và không tận dụng được tính cục bộ của ảnh.

## 2. Xáo pixel (seed 0)

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Thay đổi |
|---|---|---|---|
| raw_mlp | 0.9482 | 0.9528 | +0.46 điểm |
| cnn w8-flatten | 0.9818 | 0.9456 | −3.62 điểm |

MLP gần như không đổi (chênh lệch nhỏ hơn độ lệch chuẩn giữa các seed, 0.0041): với MLP, một hoán vị cố định chỉ là đánh lại thứ tự hàng của `W1`, nên MLP học được y hệt. MLP không hề dùng thông tin "pixel nào nằm cạnh pixel nào". CNN mất 3.6 điểm vì kernel 3×3 và max-pool giả định các pixel gần nhau có liên quan; sau khi xáo, một ô 3×3 chứa các pixel ngẫu nhiên khắp ảnh, nên ưu thế cục bộ biến mất và CNN còn thấp hơn MLP. Vậy lợi thế của CNN đến từ cấu trúc không gian (vị trí tương đối giữa các pixel), không phải từ việc có thêm sức chứa.

## 3. Các thay đổi ở seed 0

CNN gốc seed 0: `val_acc = 0.9818` → ngưỡng giữ lại là **0.9768** (giảm tối đa 0,5 điểm).

| Model · config | Thay đổi | params | val_acc | val_shift4 | p95_ms | train_s | Đạt ngưỡng? |
|---|---|---|---|---|---|---|---|
| cnn · w8-flatten (gốc) | — | 9,098 | 0.9818 | 0.6140 | 2.414 | 67.1 | mốc |
| cnn · w8-flatten-aug2 | augment ±2 px | 9,098 | 0.9788 | **0.9152** | 1.545 | 65.4 | ✔ |
| cnn · w8-flatten-bn | BatchNorm | 9,146 | 0.9816 | 0.6416 | 2.029 | 70.6 | ✔ |
| cnn · w8-gap | head GAP | 1,418 | 0.6614 | 0.6486 | 1.846 | 61.2 | ✘ |
| lstm · default | kiến trúc RNN | 24,714 | 0.9698 | 0.4982 | 1.734 | 19.5 | ✘ |
| cnn_attn · default | CNN + self-attention | 15,306 | 0.9782 | 0.8680 | 3.436 | 88.0 | ✔ |

So với CNN gốc:

- **LSTM** đọc 28 hàng, mỗi bước một hàng. Train nhanh nhất (19.5 s, do mỗi bước chỉ là phép nhân ma trận nhỏ) nhưng có 24,714 tham số (gấp 2.7 lần CNN), `val_acc` thấp hơn 1.2 điểm và `val_shift4` chỉ 0.4982. Dịch ngang 4 px làm đổi nội dung từng hàng mà LSTM không có cơ chế dùng chung trọng số theo chiều ngang, nên khả năng chịu dịch kém hơn cả CNN gốc.
- **cnn_attn** (conv stem + 1 block self-attention trên 49 vị trí) chịu dịch tốt hơn hẳn CNN gốc (0.8680 so với 0.6140) vì attention trộn thông tin giữa các vị trí theo nội dung, không theo một trọng số cố định cho từng vị trí như head flatten. Cái giá là thêm 68% tham số, p95 cao gấp khoảng 1.4 lần (3.436 ms) và train lâu hơn 31%.
- **GAP** bỏ vị trí nên gần như bất biến với phép dịch (val 0.6614 ≈ shift 0.6486), nhưng chỉ còn 1,418 tham số và 16 kênh trung bình hoá mất quá nhiều thông tin, nên rớt mạnh. Thực nghiệm này loại ngay.
- **BatchNorm** giữ nguyên độ chính xác và cải thiện nhẹ `val_shift4` (+2.8 điểm), không đủ để giải quyết vấn đề dịch.
- **Augment ±2 px** không đổi kiến trúc, số tham số hay độ trễ, nhưng cho model thấy chữ số lệch ngay lúc train. `val_shift4` tăng từ 0.6140 lên 0.9152 (+30 điểm) dù chỉ dịch tối đa 2 px lúc train, đổi lại `val_acc` giảm 0.3 điểm (vẫn trong ngưỡng).

Trong ba cấu hình đạt ngưỡng (aug2, bn, cnn_attn), **aug2 có `val_shift4` cao nhất (0.9152)** nên được chọn. Việc chọn chỉ dựa trên `val_acc` và `val_shift4`, không dùng cột test.

## 4. Cấu hình chọn và kết quả qua ba seed

**Chọn `cnn w8-flatten-aug2`**: cùng kiến trúc 9,098 tham số với CNN gốc, đạt ngưỡng `val_acc` và có `val_shift4` cao nhất trên val, không tăng chi phí suy luận.

| Chỉ số (seed 0, 1, 2) | CNN gốc `w8-flatten` | Chọn `w8-flatten-aug2` |
|---|---|---|
| val_acc | 0.9809 ± 0.0012 | 0.9791 ± 0.0010 |
| val_shift4 | 0.6033 ± 0.0140 | 0.9040 ± 0.0121 |
| **test_acc** | 0.9847 ± 0.0011 | **0.9845 ± 0.0018** |
| **shift2_acc** (test) | 0.9529 ± 0.0066 | **0.9774 ± 0.0008** |
| **shift4_acc** (test) | 0.6282 ± 0.0145 | **0.9145 ± 0.0101** |
| p95_ms | 2.164 ± 0.231 | 1.562 ± 0.130 |
| train_s | 63.9 ± 2.9 | 64.2 ± 1.0 |

Trên test, độ chính xác ảnh gốc gần như giữ nguyên (0.9845 so với 0.9847, chênh nhỏ hơn độ lệch chuẩn), còn độ chính xác khi chữ số lệch 4 px tăng từ 0.6282 lên 0.9145 ổn định qua cả ba seed (độ lệch chuẩn khoảng 1 điểm, rất nhỏ so với mức chênh 29 điểm). Thời gian train và số tham số không đổi; p95 thấp hơn chỉ là nhiễu đo trên CPU vì kiến trúc giống hệt nhau.

**Rủi ro khi dùng thực tế:** model chỉ được dạy chịu dịch tịnh tiến trong khoảng ±2 px (và tổng quát được tới 4 px theo chiều ngang). Chữ số thật có thể bị xoay, nghiêng, đổi tỉ lệ, nét dày/mỏng khác, nền không sạch hoặc lệch xa hơn khung 28×28; `shift4_acc` vẫn kém ảnh gốc khoảng 7 điểm. Cần đo thêm trên dữ liệu thật (ví dụ ảnh chụp từ biểu mẫu) và cân nhắc augmentation rộng hơn (xoay, scale) hoặc bước căn giữa chữ số trước khi đưa vào model.

## Bonus · Diffusion

(Đang chạy `diffuse.py --epochs 3`, sẽ cập nhật kết quả.)
