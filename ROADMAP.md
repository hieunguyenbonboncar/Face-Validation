# Roadmap — Face Validation

> Đọc [PROJECT.md](PROJECT.md) trước để nắm ngữ cảnh.
> File này theo dõi **tiến độ**. Tick `[x]` khi xong. Mỗi phase có **Definition of Done** rõ ràng —
> đừng sang phase sau khi phase trước chưa đạt DoD.

**Trạng thái hiện tại:** Phase 0 và 1 đã code xong, **chờ user xác nhận DoD bằng webcam**.

---

## Phase 0 — Nền móng & spike detector

**Mục tiêu:** thấy được mặt mình được detect real-time trên webcam. Xác nhận toàn bộ toolchain chạy.

- [x] Khởi tạo project Python (uv, `pyproject.toml`, `.gitignore`)
- [ ] `git init` — repo vẫn chưa phải git repo
- [x] Script tải model: `tools/download_models.py` → `det_500m.onnx` + `w600k_mbf.onnx`
- [x] `capture/`: `FrameSource` interface + `WebcamSource` + `VideoFileSource`
- [x] `detect/`: SCRFD ONNX runner → trả về `list[Face]` (bbox, 5 landmarks, det_score)
- [x] `types.py`: dataclass `Face`, `Frame`, `BBox`
- [x] Demo: cửa sổ OpenCV vẽ bbox + landmarks, hiện FPS

**DoD:** chạy `python -m face_validation.demo`, thấy bbox bám mặt, FPS hiển thị ≥ 15 trên laptop.

**Đã đo được:** detector 10.4 ms/frame trên CPU (≈96 FPS trần), decode đã kiểm chứng trên ảnh
thật — landmark nằm trong bbox và đúng thứ tự giải phẫu. **Chưa xác nhận trên webcam thật.**

---

## Phase 1 — Quality metrics & scoring

**Mục tiêu:** mỗi frame có một điểm chất lượng có thể tin được, nhìn thấy được real-time.

- [x] `quality/metrics.py`: sharpness (chuẩn hoá theo size), brightness, contrast, face size, centering, stability
- [x] `quality/gates.py`: hard gates theo §5 của PROJECT.md, chia 2 stage (rẻ → đắt)
- [x] `quality/scorer.py`: weighted score, đọc trọng số từ `config/default.yaml`
- [x] `config/default.yaml`: toàn bộ ngưỡng + trọng số
- [x] UI overlay: hiện từng metric + score tổng + gate nào đang fail
- [x] `tools/record_dataset.py`: ghi video + metrics ra đĩa để phân tích lại
- [x] 59 unit test, trong đó có test bất biến theo kích thước mặt và theo frame rate

**DoD:** cầm webcam đi lại — score phản ánh đúng cảm nhận (rung → tụt điểm, ngược sáng → tụt điểm,
lùi xa → tụt điểm). Không có metric nào bị lệch do kích thước mặt.

**Trạng thái DoD:** phần "không lệch theo kích thước mặt" đã được khoá bằng test tự động.
Phần "phản ánh đúng cảm nhận" **chỉ user xác nhận được** — cần chạy demo và tự đánh giá.

---

## Phase 2 — Pose estimation & bucket

**Mục tiêu:** biết mặt đang quay hướng nào, ổn định.

- [x] `pose/estimator.py`: `solvePnP` (EPNP) từ 5 landmarks → yaw/pitch/roll
- [x] Làm mượt pose theo thời gian: median (mặc định) hoặc EMA, chọn trong config
- [x] `enroll/buckets.py`: định nghĩa bucket + hàm gán, có kiểm tra bucket không chồng lấn
- [x] UI: panel yaw/pitch/roll + bucket hiện tại + thanh tất cả bucket (bucket active sáng lên)
- [x] Test round-trip pin dấu trục + test sweep bucket đi qua đúng vùng chết
- [ ] Kiểm chứng thủ công: quay đầu ±30°, xác nhận bucket đổi đúng và không nhấp nháy

**DoD:** quay đầu chậm từ trái sang phải, bucket chuyển LEFT → (chết) → FRONTAL → (chết) → RIGHT
mà không dao động qua lại ở ranh giới.

**Trạng thái DoD:** logic sweep LEFT→(chết)→FRONTAL→(chết)→RIGHT đã khoá bằng test tự động.
Dấu trục pin bằng round-trip xác định. Nhưng **dấu yaw thực tế trên webcam có gương** chỉ user
xác nhận được — nếu quay đầu mà bucket ra ngược, đổi `pose.axis_signs.yaw` trong config (1 dòng).
pose ~0.2 ms/frame sau warmup.

---

## Phase 3 — Guided enrollment state machine

**Mục tiêu:** trải nghiệm giống Face ID.

- [x] `events.py`: EnrollState, Guidance, các event rời rạc (flat dataclass cho C++)
- [x] `enroll/session.py`: state machine theo §6, có timeout; nâng `evaluate_alignment` (Phase 2) thành cổng ALIGNING
- [x] `enroll/collector.py`: giữ top-K frame mỗi bucket + chống trùng lặp (khoảng thời gian + khoảng cách landmark)
- [x] `enroll/selector.py`: chọn N frame cuối — đa dạng pose trước, rồi lấp theo điểm
- [x] UI: banner hướng dẫn ("Slowly turn left"), thanh tiến trình bucket (đã bắt/mục tiêu), thông báo hoàn tất
- [x] Xử lý case biên: mất mặt → quay lại ALIGNING (giữ frame đã bắt); >1 người → chặn; timeout (fail hoặc ân hạn)
- [x] 44 test cho collector/selector/session, gồm happy-path đầy đủ tới DONE
- [ ] Kiểm chứng thủ công: người lạ tự enroll xong bằng webcam, không cần hướng dẫn miệng

**DoD:** một người lạ chưa từng dùng hệ thống có thể hoàn tất enroll trong < 15 giây mà không cần
ai hướng dẫn miệng.

**Trạng thái DoD:** toàn bộ logic state machine + happy-path đã khoá bằng test tự động (chạy
`python -m face_validation.demo --enroll`). Phần "người lạ tự làm được trong <15s" **chỉ user
xác nhận được** bằng webcam thật — đặc biệt là dấu yaw/guidance có khớp trực giác không.

---

## Phase 4 — Embedding & nhận diện

**Mục tiêu:** ra được embedding, match đúng người, có margin rõ.

> ⚠️ **Hướng đã đổi so với bản gốc.** Branch `api` chọn **multi-vector template** (giữ N embedding
> mỗi người, match theo cosine tốt nhất + margin, serialize JSON cho API upload video) **thay cho**
> Qdrant single-vector + consistency check. Xem DECISIONS 2026-07-23.

- [x] `embed/align.py`: align 5 landmarks → 112×112 (đã có từ trước; **đã thêm test kiểm chứng hình học**)
- [x] `embed/onnx_embedder.py`: `OnnxFaceEmbedder` chạy `w600k_mbf.onnx` → 512-D (implement `FaceEmbedder`)
- [x] `embed/template.py`: multi-vector template + `match_templates` (margin) — **thay cho** `consistency.py`
- [x] `tools/verify_enrollment.py`: enroll theo thư mục/người, query, in match + score + margin
- [x] Ngưỡng match trong config (`embed.match_min_similarity`, `match_min_margin`)
- [x] **Storage**: `store/` — `TemplateStore` (ABC) + `SqliteTemplateStore` + `open_store`; config `store` (sqlite/memory)
- [x] **Nối embedder vào video upload API**: `video_validation._enroll` build multi-vector template từ frame đã chọn, upsert vào SQLite khi video pass + có student_id; `api/main.py` dựng embedder+store
- [ ] `enroll.session` (live webcam) PROCESSING chưa nối embedder — *chỉ video API enroll, live demo vẫn chỉ chọn frame*
- [ ] Qdrant backend (Docker đã bật) — *để sau, khi cần scale nhiều xe*

**DoD:** enroll nhiều người, query ảnh mới trả về đúng người với margin rõ.

**Trạng thái DoD:** đã chứng minh với 2 người (lena/messi) + ảnh query xoay 12°: match đúng,
score ~0.92-0.95, margin ~0.88-0.95 so với người thứ nhì. Kiểm chứng embedder: cùng ảnh 1.0000,
xoay 15° 0.9484 (align chuẩn hoá xoay), khác người 0.0323. **Đủ 3+ người trên dataset thật** cần
user cung cấp ảnh.

> ⚠️ Bước **align mặt** là chỗ dễ sai nhất và sai âm thầm — đã khoá bằng test đánh dấu điểm
> (`test_landmarks_map_onto_template`) và test pin preprocessing (BGR→RGB, (v-127.5)/127.5).

---

## Phase 5 — Tuning trên dữ liệu thật

**Mục tiêu:** ngưỡng đúng với thực tế trên xe, không phải đúng với phòng làm việc.

- [ ] Thu dataset bằng **đúng camera + đúng vị trí lắp** dự kiến trên xe
- [ ] Thu ở nhiều điều kiện: sáng, tối, ngược sáng cửa kính, xe rung, đeo kính, khẩu trang
- [ ] `tools/tune_thresholds.py`: replay dataset, quét ngưỡng, xuất biểu đồ
- [ ] Chỉnh lại toàn bộ hard gate + trọng số trong `config/default.yaml`
- [ ] Đo: tỉ lệ enroll thành công, thời gian trung bình, tỉ lệ hủy do consistency
- [ ] Quyết định: có cần landmark 106 điểm (mắt nhắm / che mặt) không?
- [ ] Ghi kết quả và các quyết định vào `DECISIONS.md`

**DoD:** tỉ lệ enroll thành công ≥ 90% trên dataset thật, không có ngưỡng nào còn là giá trị mặc định chưa xác minh.

---

## Phase 6 — Port sang C++ trên RK3576

**Mục tiêu:** chạy trên board thật, real-time, đọc frame qua shared memory.

### 6a — Model conversion (làm trước, vì đây là rủi ro lớn nhất)
- [ ] Cài `rknn-toolkit2` trên PC, convert SCRFD → `.rknn`
- [ ] Convert ArcFace → `.rknn`
- [ ] **Kiểm chứng độ chính xác:** so cosine similarity giữa embedding ONNX-FP32 và RKNN trên ≥ 100 ảnh.
      Nếu suy giảm đáng kể → thử FP16, hoặc chỉnh dataset hiệu chuẩn quantization
- [ ] Benchmark trên board: ms/frame cho từng model

### 6b — C++ pipeline
- [ ] Dựng project CMake, cross-compile aarch64 (hoặc build trên board)
- [ ] Port từng module 1-1 theo cấu trúc Python, port đến đâu test đến đó
- [ ] `FrameSource` đọc shared memory (GStreamer `shmsrc`)
- [ ] Dùng **RGA** cho resize/color-convert thay vì CPU
- [ ] Qdrant client C++ (REST hoặc gRPC)
- [ ] Kiểm chứng chéo: cùng một video đưa vào Python và C++ → cùng frame được chọn

**DoD:** trên board đạt ≥ 20 FPS end-to-end, và bộ frame được chọn khớp với bản Python trên cùng
video đầu vào.

---

## Backlog (chưa lên lịch)

- Đóng gói `config/default.yaml` vào bên trong package để `load_config()` chạy được khi cài
  bằng wheel thường (hiện chỉ chạy với editable install). Chưa cấp thiết vì chưa build wheel.
- Anti-spoofing / liveness — **bắt buộc trước production**
- Landmark 106 điểm để phát hiện nhắm mắt / che mặt
- Camera IR cho điều kiện ban đêm
- Enroll lại / cập nhật gương mặt theo thời gian
- Đồng bộ vector DB nhiều xe ↔ server trung tâm
- Xóa dữ liệu sinh trắc học theo yêu cầu (nghĩa vụ pháp lý về quyền riêng tư)
