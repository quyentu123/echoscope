# EchoScope

Phát hiện buồng âm vang tin giả trên mạng xã hội bằng phân tích cấu trúc đồ thị định hướng.

Đồ án tốt nghiệp ngành Mạng máy tính và Truyền thông dữ liệu, Khoa Công nghệ Thông tin, Trường Đại học Tôn Đức Thắng, 2026.

- **Sinh viên:** Nguyễn Thị Tú Anh, Ngô Thị Thu Quyên
- **Giảng viên hướng dẫn:** ThS. Võ Thị Kim Anh
- **Báo cáo đầy đủ:** [baocao.pdf](baocao.pdf)

## Giới thiệu

EchoScope là ứng dụng web phân tích đồ thị tương tác có hướng để tìm các nhóm người dùng khép kín, nơi thông tin quay vòng và được củng cố lẫn nhau. Phương pháp kết hợp phân cụm Louvain với Directed Path Homology và kết luận theo hai tầng:

- **Tầng cộng đồng:** năm điều kiện (mật độ, đóng kín, liên thông mạnh, số Betti β₁, đồng nhất nội dung hoặc lập trường).
- **Tầng người dùng:** sáu chỉ số cô lập P1-P6, điều kiện 6 và sáu nhãn cá nhân.

## Kết quả chính

| Chỉ số | Giá trị |
|---|---|
| F1 trung bình trên kịch bản có buồng (E2) | 0,945 |
| Người bị báo nhầm ở bốn kịch bản bẫy | 0 |
| F1 so với năm phương pháp khác (E9) | 0,964, cao nhất |

Trên năm bộ dữ liệu thật, hệ thống không phát hiện buồng nào theo định nghĩa chặt và giải thích được lý do theo từng bộ. Các hạn chế được nêu ở Mục 6.12 của báo cáo.

## Cài đặt và chạy

Cần Python 3.10 trở lên, RAM 8 GB trở lên.

Trên Windows, bấm đúp `source_code\chay_echoscope.bat`. Lần đầu tệp này tự tạo môi trường và cài thư viện.

Chạy thủ công:

```
cd source_code/Source
python -m venv venv
venv\Scripts\python -m pip install -r requirements.txt
venv\Scripts\python -m pip install infomap
venv\Scripts\python app\app.py
```

Mở http://127.0.0.1:5000, bấm **Thử với dữ liệu mẫu** ở trang Nạp dữ liệu, rồi sang trang Sơ đồ mạng bấm **Chạy phân tích**.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `source_code/Source/app` | Ứng dụng Flask, thuật toán (`core`), giao diện |
| `source_code/Source/data` | Tham số đã hiệu chỉnh, kết quả kiểm chứng |
| `source_code/Source/scripts` | Chạy lại kiểm chứng, xử lý dữ liệu |
| `source_code/Source/tests` | Kiểm thử tự động |

Kiểm thử: `pip install -r requirements-dev.txt` rồi `pytest -q` trong `source_code/Source`.

## Dữ liệu

Kho này không kèm bài viết của các bộ dữ liệu bên thứ ba (ReINTEL, ViFN, VFND, ViFactCheck, ViClickbait-2025, DS102) và các bộ mô phỏng tạo từ chúng. Muốn dùng, tải từ nguồn ghi ở đầu tệp `app/core/external_corpus.py`, theo giấy phép của từng bộ, rồi dựng lại bằng hàm `build_corpus`. Khi chưa có kho này, phần Mô phỏng mạng xã hội chỉ dùng các bài đã kiểm chứng đi kèm và một số kiểm thử được bỏ qua, nên kết quả E10 sẽ khác báo cáo. Nguồn các bộ dữ liệu thực nghiệm nằm ở Bảng PL.14 của báo cáo.
