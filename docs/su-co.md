# Sự cố & bài học

| Ngày | Vấn đề | Nguyên nhân gốc | Cách xử lý |
|---|---|---|---|
| 30/10 | Lỗi GradScaler / bf16 khi train | GPU Turing (RTX 2080 Ti) không có bf16 | Nạp fp16, tắt cờ mixed precision, `prepare_model_for_kbit_training` |
| 30/10 | Cài thư viện fine-tune (PyTorch CUDA, peft, trl, bitsandbytes) có thể làm hỏng môi trường RAG đang chạy | Hai dự án dùng chung một venv | Tạo venv riêng `venv-finetune` |
| 30/10 | Ổ `/home` của server đầy | Model và cache Hugging Face nặng vài GB | `HF_HOME` và venv đặt trên ổ dữ liệu |
| 12/11 | Token accuracy 0.93 trông rất cao | Loss tính trên cả câu lệnh lặp lại ở mọi mẫu | Ghi rõ giới hạn trong README (`01cc2e0`); v2 chỉ tính loss trên câu trả lời |
| 12/11 | 5/5 câu đúng nhưng chưa nói lên điều gì | Câu thử giống template dùng để sinh dữ liệu | Không ghi 5/5 như kết quả đánh giá; v2 dùng tập test người gán nhãn |

## Bài học

1. **Số đẹp ≠ model tốt.** Phải hỏi con số đó được tính trên token nào, trên tập nào.
2. **Phần cứng quyết định cấu hình.** Biết GPU thuộc kiến trúc nào (Turing, Ampere…) trước khi chọn dtype.
3. **Cần baseline.** Phân loại 2 nhãn với dữ liệu dễ thì TF-IDF + logistic regression có thể làm tốt ngang. Không so với baseline thì không biết fine-tune có đáng không.
