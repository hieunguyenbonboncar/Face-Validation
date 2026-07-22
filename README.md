# Face Validation

Đánh giá chất lượng gương mặt real-time cho việc enrollment hành khách. Đích cuối: **RK3576**.

Tài liệu: [PROJECT.md](PROJECT.md) (ngữ cảnh & thiết kế) · [ROADMAP.md](ROADMAP.md) (tiến độ)

## Cài đặt

```bash
uv venv --python 3.13
uv pip install -e ".[dev]"
python tools/download_models.py        # tải SCRFD + ArcFace vào models/
```

## Chạy

```bash
python tools/smoke_test.py             # kiểm tra toolchain, không cần camera
python -m face_validation.demo         # webcam + overlay đầy đủ (debug metric/pose/bucket)
python -m face_validation.demo --enroll             # chạy luồng enroll có hướng dẫn (Phase 3)
python -m face_validation.demo --enroll --save-enrolled   # lưu các frame được chọn khi xong
python -m face_validation.demo --video path/to/clip.mp4 --loop
python -m face_validation.demo --headless --max-frames 300   # benchmark
```

Phím trong cửa sổ demo: `q`/`ESC` thoát · `space` tạm dừng · `s` lưu frame hiện tại ·
`r` bắt đầu lại phiên enroll (khi dùng `--enroll`).

Ở chế độ `--enroll`: đưa mặt vào vòng tròn, làm theo hướng dẫn trên đầu màn hình
("Slowly turn left"...), thanh dưới đáy hiện tiến trình từng bucket. Xong sẽ báo "Enrollment complete".

## Thu dữ liệu để tinh chỉnh ngưỡng (Phase 5)

```bash
python tools/record_dataset.py --label backlit-window --seconds 20
```

Ghi ra `recordings/<timestamp>_<label>/` gồm video gốc, `metrics.jsonl` từng frame và `meta.json`.

> ⚠️ Recordings chứa **dữ liệu sinh trắc học**. Đã bị `.gitignore` loại trừ.
> Xin phép trước khi quay người khác, và xoá khi tinh chỉnh xong.

## Kiểm thử

```bash
python -m pytest -q
python -m ruff check . && python -m ruff format --check .
```

## Cấu trúc

| Đường dẫn | Vai trò |
|---|---|
| `config/default.yaml` | **Mọi** ngưỡng và trọng số. Không hardcode ở nơi khác. |
| `src/face_validation/capture/` | Nguồn frame: webcam, file video. Phase 6 thêm shared memory. |
| `src/face_validation/detect/` | SCRFD trên onnxruntime. Phase 6 đổi sang RKNN. |
| `src/face_validation/quality/` | Metrics → hard gates → score tổng hợp. |
| `src/face_validation/pipeline.py` | Đường đi của một frame. Không biết gì về UI. |
| `src/face_validation/ui/` | Overlay debug. Lõi không được import package này. |
| `tools/` | Tải model, smoke test, thu dataset. |
