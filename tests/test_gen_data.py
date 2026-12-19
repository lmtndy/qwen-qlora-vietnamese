"""Dữ liệu sinh ra: hai nhãn cân bằng, không câu nào nằm ở cả train và val."""
import json
import random
from collections import Counter

import pytest

from src import config, gen_data


@pytest.fixture
def splits(tmp_path, monkeypatch):
    """Chạy đúng gen_data.main() với seed của dự án, ghi vào thư mục tạm (không đụng data/)."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    random.seed(42)
    gen_data.main()
    return {name: [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
            for name in ("train", "val")}


def test_no_sentence_in_both_splits(splits):
    train, val = ({r["text"] for r in splits[name]} for name in ("train", "val"))
    assert train and val
    assert not train & val


def test_no_duplicates(splits):
    texts = [r["text"] for rows in splits.values() for r in rows]
    assert len(texts) == len(set(texts))


def test_labels_are_balanced(splits):
    """Khử trùng lặp bỏ số câu khác nhau ở mỗi nhãn, nên cho phép lệch nhẹ: mỗi nhãn 45-55%."""
    counts = Counter(r["label"] for rows in splits.values() for r in rows)
    assert set(counts) == set(config.LABELS)
    for n in counts.values():
        assert 0.45 <= n / sum(counts.values()) <= 0.55
