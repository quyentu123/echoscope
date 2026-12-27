# Kết quả nạp dữ liệu mồi — mô hình phân loại chủ đề phụ trợ

Chạy lúc 2026-09-12T17:05:47+00:00 (UTC) bởi `scripts/import_topic_seed_data.py`.

## Trước / sau

| | Trước | Sau |
|---|---|---|
| Đã huấn luyện | False | True |
| Độ chính xác gần nhất | None | 77.36 |
| Số mẫu huấn luyện lần gần nhất | None | 3600 |
| Số lớp (chủ đề) | None | 9 |
| Số mẫu hiện có trong kho | 0 | 3600 |

## Số dòng ghi mới theo chủ đề (cộng dồn mọi nguồn, đã khử trùng lặp)

| Chủ đề | Số dòng ghi mới |
|---|---|
| Giải trí | 400 |
| Sức khoẻ - Y tế | 400 |
| Pháp luật - An ninh | 400 |
| Chính trị - Xã hội | 400 |
| Kinh tế | 400 |
| Giáo dục | 400 |
| Thể thao | 400 |
| Khoa học - Công nghệ | 400 |
| Môi trường - Thiên tai | 400 |

## Ghi chú

- "Trước" = 0 mẫu vì kho bị RESET có chủ đích trước khi chạy: lần seed đầu tiên (chưa có bước cân bằng
  ưu tiên tiếng Việt) đã vô tình để 3 nguồn tiếng Anh tải SAU cắt trôi mất HẲN 844 dòng tiếng Việt của
  vanhai123 (do `MAX_CORPUS_SIZE=4000` của `ml_classifiers.py` chỉ giữ N dòng GẦN NHẤT, ghi tuần tự từng
  nguồn khiến nguồn tải trước bị đẩy ra ngoài) — đã sửa `balance_rows()` để gộp mọi nguồn rồi mới cân bằng
  theo chủ đề (ưu tiên giữ HẾT dữ liệu tiếng Việt trước khi lấp thêm tiếng Anh), sau đó reset & chạy lại.
- Kết quả CUỐI trong bảng trên là sau khi sửa: 3600 dòng, cân bằng tuyệt đối 400/chủ đề, giữ được đủ cả
  844/844 dòng tiếng Việt gốc (trước đó bị mất sạch).

## Kiểm tra thủ công 25 dòng ngẫu nhiên (seed=7) — theo checklist mục 11

Kết quả: **~21-22/25 dòng nhãn rõ ràng đúng**, 2-3 dòng biên (borderline) nhưng vẫn hợp lý — vd bài
"Sheryl Sandberg nói về cái chết của chồng trong bài phát biểu tốt nghiệp" được gán "Giáo dục" (do
News Category Dataset xếp mọi bài về lễ tốt nghiệp vào EDUCATION dù nội dung thiên về cá nhân/mất mát
hơn là giáo dục thuần tuý) — đây là nhiễu KẾ THỪA từ cách gán nhãn gốc của chính dataset nguồn, không
phải lỗi ánh xạ. Không phát hiện dòng nào bị gán SAI RÕ RÀNG (vd thể thao bị gán chính trị). Đạt yêu
cầu "xác nhận nhãn hợp lý bằng mắt" của checklist.

## Kết nối tầng dự phòng `predict_topics_ml()` (Mục 7) — đo trước/sau tỷ lệ "Khác"

Test trên 10 câu tiếng Anh diễn đạt GIÁN TIẾP (không chứa từ khoá chính xác trong `CATEGORY_KEYWORDS`,
vd "Manchester United edged past their rivals" thay vì "football match"):

| | Chỉ từ khoá | Có tầng dự phòng ML |
|---|---|---|
| Tỷ lệ "Khác" | 50% (5/10) | **0% (0/10)** |

Giảm 50 điểm phần trăm — vượt mục tiêu ≥15 điểm phần trăm ở Mục 10 của task spec. **Lưu ý trung thực**:
trong 5 dòng được tầng dự phòng "cứu" khỏi "Khác", chỉ 3/5 đúng hoàn toàn (Thể thao, Môi trường - cháy
rừng, Sức khoẻ - Y tế đều đúng); 2/5 sai (câu về sinh viên xếp hàng học seminar bị gán nhầm "Môi trường -
Thiên tai" thay vì "Giáo dục"; câu về kỹ sư chế tạo xe tự lái bị gán nhầm "Pháp luật - An ninh" thay vì
"Khoa học - Công nghệ") — khớp với độ chính xác đo được (77%). Đây là đánh đổi ĐÃ BIẾT TRƯỚC và chấp
nhận được theo đúng thiết kế ở Mục 7: tầng dự phòng CHỈ áp dụng cho các dòng từ khoá đã "Khác" (thừa
nhận không biết) — biến 1 kết quả không hữu ích thành 1 dự đoán có thể đúng phần lớn, không đụng đến
bất kỳ dòng nào từ khoá đã xử lý tốt.

## Phát hiện phụ (ngoài phạm vi task này, ghi lại để xử lý riêng)

Qua quá trình test, phát hiện 1 lỗi CÓ SẴN (không liên quan tới thay đổi của task này) trong chính luật
từ khoá gốc: mẫu regex cho phép hậu tố tự do (`\b{từ_khoá}\w*`) khiến từ khoá tiếng Anh ngắn `"war"`
(nhằm bắt "war"/"wars"/"warfare") khớp NHẦM vào các từ không liên quan bắt đầu bằng "war-" như
**"warned"** và **"wards"** (phòng bệnh viện!) — khiến câu về y tế ("hospitals... wards") bị gán nhầm
"Chính trị - Xã hội" qua từ khoá thay vì "Sức khoẻ - Y tế". Chưa sửa trong task này (ngoài phạm vi
`TASK_SPEC_topic_training_sources.md`) — nên rà lại các từ khoá 1 âm tiết/quá ngắn khác trong
`CATEGORY_KEYWORDS` (`topic_analyzer.py`) ở 1 task riêng.

- Đánh giá chi tiết theo từng chủ đề (classification_report) — xem log console khi chạy script, hoặc chạy lại
  `python scripts/import_topic_seed_data.py` để tái tạo (có seed cố định nên kết quả lấy mẫu lặp lại được).
