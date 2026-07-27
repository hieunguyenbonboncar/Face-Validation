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

## Nhận diện live camera

Nhận diện nhiều mặt real-time, đối chiếu template đã enroll trong store:

```bash
python tools/recognize_live.py                 # webcam
python tools/recognize_live.py --video clip.mp4 --loop
```

Box xanh + tên = đã xác nhận danh tính (sau vài frame bỏ phiếu); vàng "unknown" = có embed nhưng
không khớp ai; xám = mặt quá nhỏ, bỏ qua. Cần enroll người trước (qua API video hoặc
`verify_enrollment.py`) để store có template.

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

Khi video đạt chuẩn và có `student_id`, service embed các frame đã chọn thành **multi-vector template**
và lưu vào store (SQLite). Response có thêm trường `enrolledTemplate`.

### Enroll bằng ảnh (1 hoặc nhiều hình)

**Trang chọn file cho người dùng:** mở `http://localhost:8000/enroll` trên trình duyệt — có sẵn ô
`student_id`, nút chọn nhiều ảnh (kéo-thả được), và hiện kết quả từng ảnh sau khi submit. Không cần curl.

Hoặc gọi API trực tiếp:

```http
POST /api/v1/face-image/enroll
Content-Type: multipart/form-data
```

| Field | Required | Meaning |
|---|---:|---|
| `images` | yes | Một hoặc nhiều ảnh (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`) |
| `student_id` | yes | Định danh học sinh; template được lưu theo id này |

```bash
curl -X POST http://localhost:8000/api/v1/face-image/enroll \
  -F "images=@a.jpg" -F "images=@b.jpg" -F "student_id=student_42"
```

Mỗi ảnh qua đúng bộ quality gate như frame video. Response `images[]` báo từng ảnh accepted hay lý do
bị loại (`NO_FACE` / `MULTIPLE_FACES` / `LOW_QUALITY:<gate>` / `UNREADABLE`); template chỉ lưu khi đủ
số ảnh đạt (mặc định ≥ 1) và không bao giờ ghi đè bằng batch hỏng.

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
