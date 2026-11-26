# Việc tiếp theo (v2)

- [ ] **Chỉ tính loss trên câu trả lời**: dữ liệu dạng prompt / completion
- [ ] **Dữ liệu thật**: UIT-VSFC (do người gán nhãn), tách train / val / test cố định
- [ ] **Chỉ số đúng**: precision / recall / **macro-F1**, confusion matrix trên tập test
- [ ] **Baseline trên cùng tập test**: TF-IDF + logistic regression, và Qwen zero-shot (không fine-tune)
- [ ] **Theo dõi**: log từng run vào MLflow, đăng ký adapter tốt nhất vào **Model Registry**
- [ ] **Đổi bài toán sang kiểm duyệt nội dung** (độc hại / bình thường) với dữ liệu thật
- [x] **API cho demo**: `src/serve.py`, trả nhãn + xác suất 2 nhãn (25/11, chưa chạy với adapter thật)
- [ ] **Serve nhanh hơn**: merge adapter vào model gốc, hoặc dùng vLLM
