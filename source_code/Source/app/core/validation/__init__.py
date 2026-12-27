"""
Bộ kiểm chứng và đánh giá phần phát hiện buồng. Chỉ gọi core.pipeline_core rồi đo kết quả, không thay đổi thuật toán.

Module:
  scenarios       sinh kịch bản S1–S8 có đáp án
  baselines       B0–B3, M1, M2, M2−P5 với cùng giao diện predict
  method_bench    so M2 với các phương pháp trong nghiên cứu (CON, MPR, CIN, RWC, INF)
  metrics         P/R/F1, ARI, Jaccard, Spearman, Mann–Whitney, Cliff's δ, BH, bootstrap
  null_models     mô hình null bảo toàn bậc / bảo toàn cộng đồng
  stability       độ ổn định theo seed Louvain (E5)
  temporal        hiệu lực dự đoán theo thời gian (E6)
  polarization    so với điểm phân cực kiểu Garimella (E7)
  dataset_report  tổng hợp từng bộ dữ liệu thật
  runner          chạy các thí nghiệm, ghi data/validation/<run_id>/
"""
