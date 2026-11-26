# Demo

Gõ một câu đánh giá, model đã fine-tune trả về nhãn và **xác suất của cả 2 nhãn**. Model cần GPU, nên API demo (`src/serve.py`) chạy trên máy có GPU, còn trang này gọi tới nó qua SSH tunnel.

<div id="qlora-demo" class="dm" markdown="0">
  <div class="dm-bar">
    <span class="dm-dot" data-state="wait"></span>
    <span class="dm-status">Đang kiểm tra API…</span>
    <label class="dm-url-l">API <input class="dm-url" value="http://localhost:8001" spellcheck="false"></label>
    <button type="button" class="dm-btn dm-recheck">Kiểm tra lại</button>
  </div>
  <form class="dm-form">
    <textarea class="dm-q" rows="2" aria-label="Câu đánh giá">Hàng đẹp, giao nhanh, mình rất ưng!</textarea>
    <div class="dm-chips" data-group="Giống dữ liệu train">
      <button type="button">Hàng đẹp, giao nhanh, mình rất ưng!</button>
      <button type="button">Sản phẩm dở tệ, phí tiền, không mua nữa.</button>
      <button type="button">Đặt một đằng giao một nẻo, quá thất vọng.</button>
    </div>
    <div class="dm-chips" data-group="Khó hơn (ngoài template)">
      <button type="button">Giao nhanh thật, nhanh đến mức 3 tuần mới tới.</button>
      <button type="button">Không tệ như mình nghĩ.</button>
      <button type="button">Áo đẹp nhưng size hơi nhỏ, chắc đổi lại.</button>
      <button type="button">Pin trâu, camera hơi kém, giá vậy là ổn.</button>
    </div>
    <div class="dm-row">
      <span>Nhóm câu thứ hai dùng để thử điểm yếu: mỉa mai, phủ định, khen chê lẫn lộn.</span>
      <button type="submit" class="md-button md-button--primary dm-send">Phân loại</button>
    </div>
  </form>
  <div class="dm-out" aria-live="polite"></div>
</div>

## Bật API (trên máy có GPU)

```bash
# trên server GPU, trong thư mục dự án, đã có adapter/ (sau python -m src.train)
pip install -r requirements.txt
uvicorn src.serve:app --host 127.0.0.1 --port 8001

# trên máy đang mở trang này
ssh -L 8001:127.0.0.1:8001 <user>@<gpu-server>
```

| Endpoint | Trả về |
|---|---|
| `POST /classify {"text": "..."}` | `generated` (chữ model tự sinh, greedy, tối đa 8 token), `label`, `probs` (xác suất giữa 2 nhãn), `latency_ms` |
| `GET /health` | Model, thiết bị đang chạy (`cuda:0` / `cpu`) |

**Cách tính xác suất:** với mỗi nhãn, model chấm tổng log-xác suất các token của nhãn đó khi đứng ngay sau prompt, rồi softmax giữa 2 nhãn. Cách này cho biết model *chắc* đến đâu, chứ không chỉ chữ nó sinh ra. Một câu khó mà ra 0.55 / 0.45 là tín hiệu model đang đoán.

Không có GPU thì đặt `QLORA_CPU=1` để nạp model không lượng tử trên CPU. Cách này chậm và cần khoảng 7 GB RAM.

!!! note "Đã kiểm tra những gì"
    `serve.py` mới viết ngày 25/11 và **chưa chạy với adapter thật**: máy viết code không có GPU, còn adapter nằm trên server GPU. Mình đã kiểm tra toàn bộ đường đi trên CPU với một model Qwen2 tí hon và một adapter LoRA ngẫu nhiên:

    - nạp model + adapter;
    - prompt đúng chat template, kết thúc bằng `<|im_start|>assistant`;
    - `/classify` trả 200, hai xác suất cộng lại bằng 1;
    - câu rỗng bị trả 422;
    - CORS cho cổng 8102.

## Bản ghi chạy thật

Kết quả chạy `python -m src.infer` trên RTX 2080 Ti ngày 30/10/2026, model gốc 4-bit + adapter:

| Câu | Nhãn model sinh ra |
|---|---|
| Hàng đẹp, giao nhanh, mình rất ưng! | tích cực ✅ |
| Sản phẩm dở tệ, phí tiền, không mua nữa. | tiêu cực ✅ |
| Shop tư vấn nhiệt tình, chất lượng ổn áp. | tích cực ✅ |
| Đặt một đằng giao một nẻo, quá thất vọng. | tiêu cực ✅ |
| Giao đúng hẹn, đóng gói kỹ, sẽ ủng hộ tiếp. | tích cực ✅ |

Lúc đó chưa có `serve.py`, nên chưa có xác suất. Khi bật API trên server, hãy thử nhóm câu "khó hơn": đó mới là chỗ thấy được giới hạn của dữ liệu template. Kết quả là đầu vào tốt cho [v2](tiep-theo.md).
