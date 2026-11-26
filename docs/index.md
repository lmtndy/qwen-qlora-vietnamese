# Qwen2.5 QLoRA tiếng Việt

Fine-tune **Qwen2.5-1.5B-Instruct** bằng **QLoRA** (model gốc nén 4-bit NF4, đóng băng, cộng thêm LoRA adapter nhỏ) để phân loại đánh giá sản phẩm tiếng Việt thành *tích cực* / *tiêu cực*. Toàn bộ chạy trên **một card RTX 2080 Ti 11 GB**. Đổi nhãn và dữ liệu là dùng được cho kiểm duyệt nội dung (độc hại / bình thường).

▶ **[Trang Demo](demo.md)**: gõ một câu, xem nhãn và xác suất của cả 2 nhãn (API chạy trên máy có GPU, mở qua SSH tunnel).

<div class="pj-stats">
  <div class="pj-stat"><b>1.5B</b><span>tham số model gốc, nạp 4-bit</span></div>
  <div class="pj-stat"><b>≈ 4.4M</b><span>tham số LoRA được train (~0.3%)</span></div>
  <div class="pj-stat"><b>20 MB</b><span>adapter, so với ~3 GB model fp16</span></div>
  <div class="pj-stat"><b>3.38 → 0.47</b><span>training loss sau 3 epoch</span></div>
  <div class="pj-stat"><b>5 / 5</b><span>câu thử tay phân loại đúng (chưa phải đánh giá)</span></div>
</div>

!!! warning "Trạng thái: bản demo (v1)"
    Dữ liệu được sinh từ template nên hẹp và dễ. Loss và token accuracy tính trên **cả chuỗi chat**, gồm cả câu lệnh lặp lại ở mọi mẫu, nên chỉ cho thấy training hội tụ, chưa cho biết model phân loại tốt đến đâu. Kế hoạch v2 ở [Việc tiếp theo](tiep-theo.md).

## Pipeline

```mermaid
flowchart LR
  A["gen_data.py<br/>119 câu tổng hợp"] --> B["train.py<br/>QLoRA SFT · 3 epoch"]
  M[("Qwen2.5-1.5B<br/>4-bit NF4 · đóng băng")] --> B
  B --> C["adapter/<br/>LoRA 20 MB"]
  M --> D["infer.py<br/>model gốc + adapter"]
  C --> D
```

## 3 bước thực hành

<div class="grid cards" markdown>

-   **1 · Sinh dữ liệu**

    Slot-filling 8 template × 10 cụm cảm xúc cho mỗi nhãn, seed 42, khử trùng → 108 train / 11 val.

    [:octicons-arrow-right-24: Chi tiết](thuc-hanh/01-du-lieu.md)

-   **2 · Train QLoRA**

    bitsandbytes NF4 + double quant, LoRA r=16 trên q/k/v/o, TRL `SFTTrainer`; sửa lỗi bf16 trên GPU Turing.

    [:octicons-arrow-right-24: Chi tiết](thuc-hanh/02-train-qlora.md)

-   **3 · Suy luận với adapter**

    `PeftModel.from_pretrained` trên model 4-bit, greedy decode tối đa 8 token, thử 5 câu.

    [:octicons-arrow-right-24: Chi tiết](thuc-hanh/03-infer.md)

</div>

## Dòng thời gian

| Ngày | Việc đã làm | Commit |
|---|---|---|
| 30/10 | Sinh dữ liệu, train QLoRA, suy luận thử 5/5 | — |
| 31/10 | Đưa lên GitHub | `e6887a3` |
| 12/11 | Phát hiện loss tính cả phần câu lệnh; viết rõ giới hạn của số liệu | `01cc2e0` |
| 25/11 | `src/serve.py` (`POST /classify` + xác suất từng nhãn) và trang Demo | (push 26/11) |

## Mở UI này

```bash
bash docs.sh          # → http://localhost:8102
```
