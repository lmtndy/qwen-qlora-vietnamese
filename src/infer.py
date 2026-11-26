"""
Test model đã fine-tune: load model gốc (4-bit) + LoRA adapter rồi phân loại vài câu.
Chạy:  python -m src.infer
(src/serve.py dùng lại load_model / classify để làm API cho trang Demo.)
"""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src import config

TESTS = [
    "Hàng đẹp, giao nhanh, mình rất ưng!",
    "Sản phẩm dở tệ, phí tiền, không mua nữa.",
    "Shop tư vấn nhiệt tình, chất lượng ổn áp.",
    "Đặt một đằng giao một nẻo, quá thất vọng.",
    "Giao đúng hẹn, đóng gói kỹ, sẽ ủng hộ tiếp.",
]


def load_model(quantize: bool = True):
    """Model gốc + adapter. quantize=False: nạp đủ độ chính xác (dùng khi không có GPU, chậm)."""
    tok = AutoTokenizer.from_pretrained(str(config.ADAPTER_DIR))
    kwargs = {"device_map": "auto"}
    if quantize:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        )
    base = AutoModelForCausalLM.from_pretrained(config.MODEL_ID, **kwargs)
    model = PeftModel.from_pretrained(base, str(config.ADAPTER_DIR))
    model.eval()
    return tok, model


def build_prompt(tok, text: str) -> str:
    """Đúng định dạng lúc train: lệnh + câu, rồi mở lượt assistant để model viết nhãn."""
    messages = [{"role": "user", "content": f"{config.INSTRUCTION}\nCâu: {text}"}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def classify(tok, model, text: str) -> str:
    inputs = tok(build_prompt(tok, text), return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    print("Nạp model gốc (4-bit) + adapter đã fine-tune ...")
    tok, model = load_model()

    print("\n=== KẾT QUẢ PHÂN LOẠI (sau fine-tune) ===")
    for text in TESTS:
        print(f"  '{text}'\n      -> {classify(tok, model, text)}\n")


if __name__ == "__main__":
    main()
