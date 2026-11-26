# 2 · Train QLoRA

<p class="pj-meta">30/10/2026 · ✅ hội tụ · code: <code>src/train.py</code>, <code>src/config.py</code> · chạy: <code>python -m src.train</code> (cần GPU)</p>

## 5 bước trong `train.py`

```mermaid
flowchart LR
  A["1 · nạp<br/>4-bit NF4"] --> B["2 · prepare<br/>kbit training"] --> C["3 · chat<br/>template"] --> D["4 · SFTTrainer<br/>+ LoRA r16"] --> E["5 · lưu<br/>adapter/"]
```

### 1. Nạp model 4-bit

```python
bnb = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,          # nén cả hằng số lượng tử
    bnb_4bit_compute_dtype=torch.float16,    # Turing không có bf16
)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb,
                                             device_map="auto", dtype=torch.float16)
model.config.use_cache = False               # KV cache không dùng khi train
model = prepare_model_for_kbit_training(model)
```

### 2. Định dạng dữ liệu

Mỗi mẫu được render bằng **chat template của chính Qwen**, nên lúc suy luận model thấy đúng định dạng đã học. Không truyền system message thì template tự chèn câu mặc định của Qwen:

```text
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Bạn là bộ phân loại cảm xúc. Phân loại câu đánh giá sau, CHỈ trả lời đúng một trong hai nhãn: 'tích cực' hoặc 'tiêu cực'.
Câu: Giao hàng nhanh, đóng gói cẩn thận, đáng tiền.<|im_end|>
<|im_start|>assistant
tích cực<|im_end|>
```

### 3. LoRA + SFTTrainer

```python
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                  task_type="CAUSAL_LM", bias="none")
args = SFTConfig(output_dir="adapter", num_train_epochs=3, per_device_train_batch_size=8,
                 learning_rate=2e-4, logging_steps=5, save_strategy="no",
                 report_to="none", dataset_text_field="text")
SFTTrainer(model=model, args=args, train_dataset=ds["train"],
           peft_config=lora, processing_class=tok).train()
```

## Kết quả

| Chỉ số (tập train) | Đầu | Cuối |
|---|---:|---:|
| Training loss | 3.38 | 0.47 |
| Token accuracy | 0.46 | 0.93 |

Kết quả là adapter **20 MB** trong `adapter/`, cùng với tokenizer.

!!! note "Vì sao con số này bị thổi phồng"
    `dataset_text_field="text"` tính loss trên **toàn bộ chuỗi**, gồm cả câu lệnh dài giống hệt nhau ở mọi mẫu. Model học thuộc phần đó rất nhanh nên loss giảm mạnh, còn phần thật sự cần học chỉ là 2–3 token nhãn. Mình phát hiện điều này ngày 12/11. Cách sửa ở v2: dùng dữ liệu dạng **prompt / completion** để chỉ tính loss trên câu trả lời, và đo trên tập test riêng.

## Sự cố trên GPU Turing

| Triệu chứng | Nguyên nhân | Cách sửa |
|---|---|---|
| Lỗi GradScaler / bf16 khi bắt đầu train | RTX 20-series **không hỗ trợ bf16**; một phần model vẫn nạp ở bf16 | Ép `dtype=torch.float16` khi nạp, **không bật** cờ `fp16`/`bf16` trong `SFTConfig`, và gọi `prepare_model_for_kbit_training` |

Kaggle T4 cũng là kiến trúc Turing, nên khi chạy trên Kaggle cũng phải giữ cấu hình này.
