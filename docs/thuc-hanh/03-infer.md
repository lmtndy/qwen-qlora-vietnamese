# 3 · Suy luận với adapter

<p class="pj-meta">30/10/2026 · ✅ 5/5 câu thử · code: <code>src/infer.py</code> · chạy: <code>python -m src.infer</code></p>

## Cách nạp

```python
base  = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")
model = PeftModel.from_pretrained(base, "adapter")      # ghép 20 MB LoRA lên model 4-bit
model.eval()
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
out = model.generate(**inputs, max_new_tokens=8, do_sample=False)   # greedy, đủ cho 1 nhãn
```

- `add_generation_prompt=True` thêm `<|im_start|>assistant` để model bắt đầu viết câu trả lời.
- Chỉ decode phần token **mới sinh**: `out[0][input_len:]`.
- Model gốc được nạp lại ở 4-bit, adapter nằm riêng. Chưa merge nên vẫn cần cả hai.

## Kết quả

| Câu thử | Nhãn trả về |
|---|---|
| Hàng đẹp, giao nhanh, mình rất ưng! | tích cực ✅ |
| Sản phẩm dở tệ, phí tiền, không mua nữa. | tiêu cực ✅ |
| Shop tư vấn nhiệt tình, chất lượng ổn áp. | tích cực ✅ |
| Đặt một đằng giao một nẻo, quá thất vọng. | tiêu cực ✅ |
| Giao đúng hẹn, đóng gói kỹ, sẽ ủng hộ tiếp. | tích cực ✅ |

Đây chỉ là **kiểm tra nhanh**: vài câu gần như trùng template (*"Đặt một đằng giao một nẻo"*, *"Shop tư vấn nhiệt tình"*). Để đánh giá thật, cần tập test người gán nhãn và các chỉ số precision / recall / F1.
