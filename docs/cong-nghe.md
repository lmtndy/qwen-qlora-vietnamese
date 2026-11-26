# Công nghệ đã dùng

Mọi tham số nằm trong `src/config.py`.

## Model và phần cứng

| | Cụ thể |
|---|---|
| Model gốc | `Qwen/Qwen2.5-1.5B-Instruct`: decoder-only, 28 lớp, hidden 1536, GQA (12 head Q, 2 head K/V) |
| Lượng tử hoá | 4-bit **NF4**, double quantization, tính toán fp16 (bitsandbytes) |
| GPU | NVIDIA **RTX 2080 Ti 11 GB** (kiến trúc Turing: **không có bf16**) |
| Môi trường | venv riêng `venv-finetune` (PyTorch CUDA + peft + trl + bitsandbytes), tách khỏi venv của dự án RAG; cache model trên ổ dữ liệu (`HF_HOME`) |

## Thư viện

| Thư viện | Dùng để | Ở đâu |
|---|---|---|
| `torch` (CUDA) | Tensor, GPU | toàn bộ |
| `transformers` | `AutoModelForCausalLM`, `AutoTokenizer`, `BitsAndBytesConfig`, `apply_chat_template` | `train.py`, `infer.py` |
| `bitsandbytes` | Kernel 4-bit NF4 | qua `BitsAndBytesConfig` |
| `peft` | `LoraConfig`, `prepare_model_for_kbit_training`, `PeftModel` | `train.py`, `infer.py` |
| `trl` | `SFTConfig`, `SFTTrainer` (vòng train SFT, tự gắn LoRA qua `peft_config`) | `train.py` |
| `accelerate` | `device_map="auto"` | khi nạp model |
| `datasets` | `load_dataset("json", …)` đọc `train.jsonl` / `val.jsonl` | `train.py` |
| `fastapi` + `uvicorn` | API cho trang Demo: `POST /classify`, CORS cho cổng 8102 | `serve.py` |

## Siêu tham số

| Nhóm | Tham số | Giá trị | Ý nghĩa |
|---|---|---|---|
| LoRA | `r` | 16 | Rank của 2 ma trận A, B |
| | `lora_alpha` | 32 | Hệ số scale (alpha / r = 2) |
| | `lora_dropout` | 0.05 | Dropout trên nhánh LoRA |
| | `target_modules` | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Chỉ gắn vào attention |
| Train | `num_train_epochs` | 3 | ≈ 42 bước (14 bước / epoch với batch 8) |
| | `per_device_train_batch_size` | 8 | |
| | `learning_rate` | 2e-4 | Mức thường dùng cho LoRA (cao hơn full fine-tune) |
| | `MAX_SEQ_LEN` | 256 | Câu ngắn nên đủ |
| | `logging_steps` | 5 | |
| | `save_strategy` | `"no"` | Chỉ lưu adapter ở cuối |
| | fp16 / bf16 | **tắt** | Tránh lỗi GradScaler với bf16 trên Turing |

## Số tham số được train

Tính từ cấu hình (r = 16, 28 lớp). Mỗi module LoRA thêm `r × (d_in + d_out)` tham số:

| Module | d_in → d_out | Tham số LoRA / lớp |
|---|---|---:|
| `q_proj` | 1536 → 1536 | 49,152 |
| `k_proj` | 1536 → 256 | 28,672 |
| `v_proj` | 1536 → 256 | 28,672 |
| `o_proj` | 1536 → 1536 | 49,152 |
| **Một lớp** | | **155,648** |
| **28 lớp** | | **≈ 4.36M** (~0.28% của 1.54B) |

4.36M tham số × 4 byte (fp32) ≈ 17.4 MB. Cộng thêm file tokenizer thì khớp với adapter **20 MB** đo được.
