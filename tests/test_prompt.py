"""Prompt lúc chạy (infer.py) phải giống hệt phần đầu của chuỗi lúc train (train.py).
Lệch một ký tự là chất lượng giảm mà không có lỗi nào báo. Chỉ tải tokenizer, không tải model.
"""
import pytest
from transformers import AutoTokenizer

from src import config
from src.infer import build_prompt
from src.train import build_text

SENTENCES = [
    "Hàng đẹp, giao nhanh, mình rất ưng!",
    "Đặt một đằng giao một nẻo, quá thất vọng.",
    "Dùng ổn 👍\nsẽ mua lại",          # emoji + xuống dòng
    "  thừa khoảng trắng  ",
]


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(config.MODEL_ID)


@pytest.mark.parametrize("label", config.LABELS)
@pytest.mark.parametrize("text", SENTENCES)
def test_infer_prompt_is_prefix_of_training_text(tok, text, label):
    full = build_text(tok, {"text": text, "label": label})["text"]
    prompt = build_prompt(tok, text)

    assert full.startswith(prompt)
    # Phần model phải học viết tiếp: đúng nhãn, rồi token kết thúc lượt
    assert full[len(prompt):].strip() == f"{label}<|im_end|>"


@pytest.mark.parametrize("label", config.LABELS)
@pytest.mark.parametrize("text", SENTENCES)
def test_token_ids_also_match(tok, text, label):
    """Chuỗi giống nhau chưa đủ: model nhìn token, và chỗ nối prompt/nhãn có thể bị gộp token khác đi."""
    full_ids = tok(build_text(tok, {"text": text, "label": label})["text"])["input_ids"]
    prompt_ids = tok(build_prompt(tok, text))["input_ids"]

    assert full_ids[:len(prompt_ids)] == prompt_ids
