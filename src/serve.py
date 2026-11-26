"""
API cho trang Demo: phân loại 1 câu bằng model gốc + LoRA adapter.

Chạy trên máy có GPU, sau khi đã train (cần thư mục adapter/):
    uvicorn src.serve:app --host 127.0.0.1 --port 8001
Từ máy khác: ssh -L 8001:127.0.0.1:8001 <user>@<gpu-server>, rồi mở trang Demo (bash docs.sh -> :8102).
Không có GPU: QLORA_CPU=1 nạp model không lượng tử trên CPU (chậm, cần ~7 GB RAM).
"""
import os
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src import config
from src.infer import build_prompt, classify, load_model

CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "http://localhost:8102,http://127.0.0.1:8102").split(",")
_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Đang nạp model gốc + adapter ...")
    _state["tok"], _state["model"] = load_model(quantize=os.environ.get("QLORA_CPU") != "1")
    print("✅ Sẵn sàng.")
    yield
    _state.clear()


app = FastAPI(title="Qwen2.5 QLoRA — phân loại cảm xúc tiếng Việt", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500, examples=["Hàng đẹp, giao nhanh, mình rất ưng!"])


class ClassifyResponse(BaseModel):
    generated: str = Field(..., description="Chữ model tự sinh ra (greedy, tối đa 8 token)")
    label: str = Field(..., description="Nhãn có xác suất cao hơn")
    probs: dict[str, float] = Field(..., description="Xác suất tương đối giữa các nhãn")
    latency_ms: float


@torch.no_grad()
def label_probs(tok, model, text: str) -> dict:
    """Chấm từng nhãn: tổng log-xác suất các token của nhãn khi đứng sau prompt, rồi softmax giữa các nhãn."""
    prompt_ids = tok(build_prompt(tok, text), return_tensors="pt").input_ids.to(model.device)
    scores = []
    for label in config.LABELS:
        label_ids = tok(label, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
        ids = torch.cat([prompt_ids, label_ids], dim=1)
        logits = model(ids).logits[0, prompt_ids.shape[1] - 1:-1].float()   # dự đoán cho từng token của nhãn
        logp = torch.log_softmax(logits, dim=-1).gather(1, label_ids[0].unsqueeze(1)).sum()
        scores.append(logp)
    probs = torch.softmax(torch.stack(scores), dim=0).tolist()
    return {label: round(p, 4) for label, p in zip(config.LABELS, probs)}


@app.get("/health")
def health():
    model = _state["model"]
    return {"status": "ok", "model": config.MODEL_ID, "device": str(model.device)}


@app.post("/classify", response_model=ClassifyResponse)
def classify_text(req: ClassifyRequest):
    tok, model = _state["tok"], _state["model"]
    t0 = time.perf_counter()
    generated = classify(tok, model, req.text)
    probs = label_probs(tok, model, req.text)
    return ClassifyResponse(generated=generated, label=max(probs, key=probs.get), probs=probs,
                            latency_ms=round((time.perf_counter() - t0) * 1000, 1))
