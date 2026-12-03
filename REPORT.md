# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (YOLO26n pretrained COCO), giữ nguyên qua cả ba vòng để chênh lệch chỉ đến từ dữ liệu gán. Ở mỗi vòng, đầu phân loại COCO được thay bằng 3 lớp của lab (`car`, `truck`, `pedestrian`) bằng cách giữ lại đúng các hàng tương ứng `car`/`truck`/`person` của COCO, nên model khởi đầu đã "biết" phân biệt xe hơi và người.
- **Số ảnh test và số box theo từng lớp**: 30 ảnh, tổng 103 box — `car` 79, `truck` 13, `pedestrian` 11. Bốn ảnh không có vật nào đạt tiêu chí: `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg`. Bộ test được chốt bằng `labels/test.sha256` và không sửa sau đó.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: chạy `python3 tools/al.py init --seed 42`. Công cụ chia pool theo đoạn ghi rồi lấy ngẫu nhiên đều từng đoạn (R01 3, R03 3, R07 3, R08 3, R02 3, R09 3, R10 2 ảnh) để 20 ảnh không dồn vào một cảnh quay. Tôi giữ nguyên danh sách này vì nó đã phủ đều 7/10 đoạn ghi của pool.
- **Quy ước tôi tự thêm khi gán nhãn**:
  - Áo khoác/đồ tối trên người được tính vào box `pedestrian` khi sát người, nhưng không kéo dài box theo mép vật dạng dù.
  - Ở vòng 2 tôi xóa nhiều box `car` có chiều cao dưới ~20 px vì sát ngưỡng 16 px và trông như chấm nhiễu; các xe đó thực tế quá xa để nhận ra dạng xe.
  - Với ảnh có nhiều xe dồn cột ở góc phải, tôi gán từng xe còn tách được và bỏ khối hòa chung, theo đúng mục "Dãy xe đỗ chồng nhau" của guideline.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.837 | 0.857 | 0.816 | 0.836 | 0.921 | 0.768 | 0.823 |
| round0 | 20 | 0.803 | 0.822 | 0.806 | 0.814 | 0.926 | 0.616 | 0.867 |
| round1 | 35 | 0.867 | 0.843 | 0.835 | 0.839 | 0.961 | 0.778 | 0.862 |
| round2 | 50 | 0.858 | 0.838 | 0.854 | 0.846 | 0.945 | 0.762 | 0.866 |

Cấu hình train giống nhau ở mọi vòng: 50 epoch, imgsz 640, batch 8, `freeze=23`, AdamW, `lr0=0.001`, `seed=19`, `deterministic=True`. Môi trường: ultralytics 8.4.215, torch 2.14.1+cu130, chạy trên GPU Kaggle.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round0 | 20 / 20 | N/A (không có pre-label vòng 0, tôi tự gán từ đầu) | N/A — vòng 0 tôi tự chọn ảnh theo `al.py init --seed 42`, không theo điểm bất định của model |
| round1 | 15 / 15 | 57 / 6 / 1 / 6 / 12 | `d19_288.jpg` (bất định 0.786), `d19_210.jpg` (0.763), `d19_093.jpg` (0.736). Cả ba là ảnh đông xe ở xa, mỗi xe chỉ vài chục px nên model đổi confidence liên tục quanh 0,5 |
| round2 | 15 / 15 | 35 / 4 / 3 / 4 / 8 | `d19_206.jpg` (0.569), `d19_277.jpg` (0.558), `d19_202.jpg` (0.550). Ba ảnh này có nhiều xe nhỏ sát nhau, model không chắc đâu là `car` và đâu là `truck` |

Cả hai vòng do model chọn đều gán đủ số ảnh được chọn (15/15), không có ảnh nào bị bỏ sót.

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: vòng 2 đạt mAP50 0.858, cao hơn baseline COCO 0.837 khoảng +0.021. Cải thiện rõ ở `car` (0.921 → 0.945) và `pedestrian` (0.823 → 0.866). Lớp `truck` gần như không đổi so với baseline (0.768 → 0.762). Đáng chú ý là vòng 0 làm `truck` tụt mạnh (0.616), rồi vòng 1 hồi phục lại 0.778 — đó là hiệu ứng của việc chỉ có 8 box `truck` ở vòng 0 khiến model nghiêng hẳn về `car`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao**: `car` cải thiện nhiều nhất so với baseline (+0.024) vì đây là lớp chiếm đa số dữ liệu (138/171 box train) và có mặt ở cả ba vòng. Lớp kém nhất là `pedestrian`: AP50 0.866 nhưng recall chỉ 0.545 (6/11 TP), vì trong 50 ảnh train chỉ có **13 box `pedestrian`** — vòng 2 chỉ đóng góp 1 box, thấp hơn hẳn 7 box của vòng 0 và 5 box của vòng 1. Model có 20 box `truck` và 13 box `pedestrian` để học trong khi `car` có 138, nên `pedestrian` và `truck` luôn là hai lớp bị bỏ sót nhiều nhất (FN lần lượt 5 và 3 ở vòng 2).
- **Lỗi theo ID ảnh**:
  - **Bỏ sót — `d19_266.jpg`**: nhãn test có 5 vật (2 `car`, 2 `pedestrian`), model chỉ đoán được 1 `car` và 1 `truck`, bỏ sót cả 2 người. Giả thuyết: đây là cảnh tối có nhiều người đứng sát nhau ở vùng sâu, mỗi người chỉ ~12–26 px, model không có box nào đủ tin cậy ở ngưỡng 0,25 nên cả cụm bị bỏ. Tương tự, `d19_042.jpg` bỏ sót một `pedestrian` 32 px ở mép phải (IoU tối đa 0,00 với mọi dự đoán).
  - **Nhận nhầm — `d19_280.jpg`**: model dự đoán một `car` cao 120 px ở mép trái với confidence 0,76, trong khi nhãn test gọi vật đó là `truck` cao 117 px; và dự đoán `truck` cùng vị trí với confidence 0,36 cũng trùng lên nhãn. IoU giữa dự đoán `car` và nhãn `truck` chỉ 0,04 vì model box rộng hơn (x từ 1 đến 67, cao tới 233) bao cả phần không thuộc vật. Giả thuyết: đây là một chiếc xe tải lớn cắt ở mép ảnh, model nhận vỏ ngoài là `car` của COCO và khung box lệch, đồng thời vật bị che nên model không chắc là xe tải hay xe con.
  - **Nhận nhầm — `d19_084.jpg`**: model đoán 1 `truck` (conf 0,37) và 1 `car` (conf 0,49) cho 2 vật, trong khi nhãn test là 1 `truck` lớn (165 px) cộng 1 `car` nhỏ (26 px) và 1 `pedestrian` (26 px). Model đã bỏ sót cả `car` nhỏ lẫn `pedestrian`, đồng thời thêm 1 `car` ở vị trí không có vật. Giả thuyết: một chiếc xe tải lớn chiếm góc trái làm model "sinh" thêm box trên vùng nền trống, đồng thời các vật nhỏ bị chìm trong vùng tối.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0**: vòng 0 tôi chọn theo phân bố đều 7 đoạn ghi (3 ảnh/đoạn, trừ R10 2 ảnh). Ngay sau đó, vòng 1 do model chọn chỉ rơi vào 4 đoạn ghi (R03 5, R07 5, R08 4, R10 1) — tức model tập trung vào các đoạn ghi có nhiều hoạt động hơn thay vì trải đều. Vòng 2 lại quay về phủ 7 đoạn ghi (R01 4, R02 1, R03 2, R07 2, R08 3, R09 2, R10 1). Không có ảnh nào bị model chọn trùng với ảnh đã chọn ở vòng trước (giao r1∩r2 = 0), và 15 ảnh vòng 1 hoàn toàn khác 20 ảnh vòng 0. Nói cách khác, model ưu tiên **ảnh có nhiều vật nhỏ và confidence chạm vùng 0,5** chứ không ưu tiên ảnh "dễ"; điều này hợp lý vì đó là nơi nhãn mới mang lại thông tin nhiều nhất.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả thế nào**: mỗi đoạn ghi chỉ 10 ảnh, nên các con số khác biệt nhỏ có thể do một vài ảnh quyết định. Cụ thể, toàn bộ 5 lần bỏ sót `pedestrian` ở vòng 2 tập trung ở 4 ảnh (`d19_024`, `d19_042`, `d19_253`, `d19_266`), và AP50 `truck` đi từ 0,778 (vòng 1) xuống 0,762 (vòng 2) chỉ vì đổi lớp một vật ở `d19_272.jpg`. Với 11 box `pedestrian` trong test, mỗi TP đổi = 9 điểm phần trăm recall, nên chỉ số của lớp nhỏ rất dễ biến động. Ngoài ra cả ba đoạn ghi đều là cùng loại camera góc thấp trên đường, nên kết quả không khái quát được cho cảnh khác. Mặt khác, test đã được chốt bằng SHA-256 trước khi train và mọi vòng đều dùng chung bộ test đó, nên phần so sánh giữa các vòng là công bằng.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ**: tôi dừng ở **vòng 2** (50 ảnh train). Lý do: mAP50 đã đạt 0,858, vượt baseline COCO 0,837, và vòng 2 cho thấy xu hướng đã ngang — recall tăng (0,835 → 0,854) nhưng precision giảm (0,843 → 0,838) và mAP50 lùi nhẹ so với đỉnh ở vòng 1 (0,867). Model đã chọn sẵn 15 ảnh vòng 3 (`selections/round3.txt`) với điểm bất định cao nhất `d19_206.jpg` 0,569 và `d19_277.jpg` 0,558. Nếu có thêm hai giờ, tôi sẽ gán vòng 3 với ưu tiên bù cho `pedestrian` và `truck` thay vì chỉ theo điểm bất định của model — trong đó có 17 ảnh pool mà model hiện không đoán ra vật nào (ví dụ `d19_069.jpg`, `d19_080.jpg` với điểm bất định đúng bằng 0,5), vì nếu không gán ảnh có vật, chúng ta chỉ thu thêm nhãn âm và không giúp lớp yếu. Sau đó tôi sẽ thử lại cấu hình `freeze=23` với `epochs=100` trên tập 65 ảnh để xem vòng 3 có vượt được đỉnh vòng 1 hay không.
