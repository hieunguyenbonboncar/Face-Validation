# Face Validation

Đánh giá chất lượng gương mặt real-time cho việc enrollment hành khách. Đích cuối: **RK3576**.

Tài liệu: [PROJECT.md](PROJECT.md) (ngữ cảnh & thiết kế) · [ROADMAP.md](ROADMAP.md) (tiến độ)

## Cài đặt

```bash
uv venv --python 3.13
uv pip install -e ".[dev]"
uv pip install -e ".[api,dev]"        # thêm FastAPI upload service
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

## FastAPI video upload service

```bash
uvicorn face_validation.api.main:app --host 0.0.0.0 --port 8000
```

Endpoint:

```http
POST /api/v1/face-video/validate
Content-Type: multipart/form-data
```

Form fields:

| Field | Required | Meaning |
|---|---:|---|
| `video` | yes | Uploaded enrollment video (`.mp4`, `.mov`, `.m4v`, `.avi`, `.mkv`, `.webm`) |
| `student_id` | no | Client-side student identifier, echoed in the response |
| `capture_purpose` | no | Defaults to `bus_attendance`, echoed in the response |

Selected frames are written under `data/validated_frames/<requestId>/`, which is ignored by git because the images contain biometric data.

Pose capture thresholds are configurable in `config/default.yaml`:

```yaml
video_validation:
  pose_capture:
    side_min_abs_yaw_deg: 40.0
    side_min_nose_offset_ratio: 0.08
    vertical_min_abs_pitch_deg: 23.0
```

## Multi-vector embedding template

Enrollment should keep multiple normalized embeddings per student instead of a
single averaged vector:

```text
selected frames -> align 112x112 -> MobileFaceNet/ArcFace embedder -> FaceTemplate
```

Runtime matching uses max cosine similarity across a student's vectors, plus an
optional top-1/top-2 margin check. The current code provides the model-agnostic
template and matcher; ONNX/RKNN MobileFaceNet adapters only need to implement
`FaceEmbedder.embed(aligned_face)`.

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
