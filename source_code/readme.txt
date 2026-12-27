ECHOSCOPE - PHÁT HIỆN BUỒNG ÂM VANG TIN GIẢ TRÊN MẠNG XÃ HỘI
BẰNG PHÂN TÍCH CẤU TRÚC ĐỒ THỊ ĐỊNH HƯỚNG

Sinh viên: Nguyễn Thị Tú Anh - 52300175
           Ngô Thị Thu Quyên - 52300249
GVHD:      ThS. Võ Thị Kim Anh

1. YÊU CẦU
- Windows 10/11, Python 3.10 trở lên (khi cài nhớ chọn "Add python.exe to PATH").
- RAM 8 GB trở lên, có Internet trong lần cài đầu tiên.
- Ổ đĩa còn trống khoảng 5 GB cho thư viện và dữ liệu tạm.

2. CHẠY NHANH
Bấm đúp chay_echoscope.bat. Lần đầu tệp này tự tạo môi trường Python và cài thư viện
(mất vài phút hoặc lâu hơn tuỳ mạng), các lần sau chạy ngay.
Mở trình duyệt tại http://127.0.0.1:5000. Đóng cửa sổ đen hoặc bấm Ctrl+C để dừng.

3. CHẠY THỦ CÔNG
Mở PowerShell tại thư mục Source:
    python -m venv venv
    venv\Scripts\python -m pip install -r requirements.txt
    venv\Scripts\python -m pip install infomap
    venv\Scripts\python app\app.py
Gói infomap chỉ dùng cho phương pháp INF ở trang So sánh phương pháp. Thiếu gói này web vẫn chạy.

4. DÙNG THỬ
- Bấm "Thử với dữ liệu mẫu" ở trang Nạp dữ liệu, rồi sang trang Sơ đồ mạng bấm "Chạy phân tích".
- Web có sẵn 10 bộ dữ liệu (mục Tệp đã nạp, nhãn "dùng chung"): bộ mẫu, bộ minh hoạ
  và 8 kịch bản S1-S8.
- Phần Mô phỏng mạng xã hội dùng 495 bài đã kiểm chứng trong Source\app\seed. Kho 21 255 bài của các bộ dữ liệu
  bên thứ ba không kèm trong bản này, nguồn tải ghi ở đầu tệp app\core\external_corpus.py.
- Các bộ dữ liệu thực nghiệm không kèm trong bản này, nguồn ghi ở Bảng PL.14 của báo cáo.
- Muốn dùng bộ khác: chọn thư mục chứa dữ liệu trên máy ở trang Nạp dữ liệu.

5. CẤU TRÚC THƯ MỤC SOURCE
app\            Ứng dụng Flask (app.py), thuật toán (core), giao diện (templates, static)
app\seed\       Kho bài viết, bộ dữ liệu và mô hình đi kèm web
data\           Tham số đã hiệu chỉnh (echo_params.json), kết quả kiểm chứng E1-E10
scripts\        Chạy lại kiểm chứng và xử lý dữ liệu
tests\          Kiểm thử tự động

6. KIỂM THỬ VÀ KIỂM CHỨNG LẠI (mở PowerShell tại thư mục Source)
    venv\Scripts\python -m pip install -r requirements-dev.txt
    venv\Scripts\python -m pytest -q
    venv\Scripts\python scripts\run_validation.py --root "..\..\dataset\3_du_lieu_goc_cho_trang_mo_phong"

7. LƯU Ý
- Dịch máy và tra nghĩa thuật ngữ cần khoá Gemini API riêng, nhập ở trang Thông tin, thẻ Cài đặt.
  Các chức năng còn lại không cần khoá.
- Trang quản trị (lịch sử, khôi phục tệp) chỉ hiện khi đặt biến môi trường ECHOSCOPE_CHU_MAY=1.
- Nếu cổng 5000 đang bận, đặt PORT=5001 trước khi chạy.
