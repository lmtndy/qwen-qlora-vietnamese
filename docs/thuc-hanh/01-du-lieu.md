# 1 · Sinh dữ liệu tổng hợp

<p class="pj-meta">30/10/2026 · ✅ · code: <code>src/gen_data.py</code> · chạy: <code>python -m src.gen_data</code></p>

## Mục tiêu

Có ngay một bộ dữ liệu cân bằng 2 nhãn để kiểm tra pipeline QLoRA từ đầu đến cuối, trước khi dùng dữ liệu thật. Đây cũng là bài tập **synthetic data generation** mà nhiều JD yêu cầu.

## Cách sinh

```mermaid
flowchart LR
  T["8 template / nhãn<br/>'Sản phẩm {a}, tôi rất hài lòng.'"] --> F["điền {a}<br/>10 cụm / nhãn"]
  F --> SH["trộn<br/>random.seed(42)"] --> DD["khử trùng<br/>(text, label)"] --> SP["chia<br/>108 train · 11 val"]
```

| Bước | Chi tiết |
|---|---|
| Template | 8 câu khung cho mỗi nhãn, ví dụ *"Giao hàng nhanh, đóng gói cẩn thận, {a}."* và *"Đặt một đằng giao một nẻo, {a}."* |
| Cụm cảm xúc | 10 cụm tích cực (*tuyệt vời, đáng tiền, vượt mong đợi…*) và 10 cụm tiêu cực (*thất vọng, phí tiền, kém chất lượng…*) |
| Cân bằng | Mỗi vòng sinh 1 câu tích cực + 1 câu tiêu cực |
| Tái lập | `random.seed(42)` |
| Khử trùng | Bỏ cặp `(text, label)` đã có → **119 mẫu duy nhất** |
| Định dạng | JSON Lines: `{"text": "...", "label": "tích cực"}` → `data/train.jsonl`, `data/val.jsonl` |

## Hạn chế (đã ghi rõ trong README)

- Mỗi nhãn chỉ có tối đa 8 × 10 = 80 câu khác nhau, nên dữ liệu **hẹp và dễ**. Model chỉ cần học "cụm nào thuộc nhãn nào".
- Câu thử ở bước suy luận giống template, nên kết quả 5/5 **không phải đánh giá**.
- Bản v2 dự định dùng **UIT-VSFC** (phản hồi sinh viên tiếng Việt do người gán nhãn) với tập test tách riêng.
