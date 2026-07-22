# Face Validation — Project Definition

> File này là **nguồn ngữ cảnh chính**. Đọc file này trước khi làm bất cứ việc gì trong repo.
> Tiến độ và các bước thực thi nằm ở [ROADMAP.md](ROADMAP.md).

---

## 1. Bối cảnh

- **Dự án lớn:** Điểm danh hành khách lên/xuống xe bằng nhận diện gương mặt (Passenger Management).
- **Module này:** *Face Validation* — module đầu tiên, chịu trách nhiệm **enrollment** (nạp dữ liệu gương mặt).
- **Thiết bị đích:** SoC **Rockchip RK3576** (NPU ~6 TOPS, aarch64, Linux).
- **Mental model:** Giống luồng tạo Face ID trên iPhone — hướng dẫn người dùng xoay mặt, chỉ ghi nhận khi ảnh đủ tốt, kết thúc khi đã phủ đủ các góc.

### Vì sao module này quan trọng

Chất lượng của toàn bộ hệ thống nhận diện bị chặn trên bởi chất lượng dữ liệu enrollment.
Một embedding gốc tồi (mờ, ngược sáng, lệch mặt) sẽ gây false-reject vĩnh viễn cho hành khách đó,
và không thể sửa bằng cách tinh chỉnh ở bước recognize. **Rác vào = rác ra.**

---

## 2. Mục tiêu

| # | Mục tiêu | Tiêu chí đo |
|---|----------|-------------|
| G1 | Nạp được dữ liệu gương mặt **tốt nhất có thể** | Frame được chọn đạt score chất lượng ≥ ngưỡng; embedding giữa các frame cùng người có cosine similarity cao |
| G2 | Xử lý **real-time** | Prototype trên laptop: ≥ 15 FPS. Trên RK3576: ≥ 20 FPS end-to-end, độ trễ phản hồi UI < 100 ms |
| G3 | Chọn ra **N frame tốt nhất** đa dạng góc mặt | Phủ đủ các pose bucket đã định nghĩa, các frame chọn ra không trùng lặp |
| G4 | Ghi embedding vào **vector database** | Embedding + metadata vào Qdrant, truy vấn lại được |
| G5 | Trải nghiệm enroll mượt | Hành khách hoàn tất enroll trong < 15 giây, có phản hồi rõ ràng từng bước |

### Ngoài phạm vi (giai đoạn này)

- Face **recognition** lúc lên/xuống xe (module riêng, dùng lại vector DB của module này).
- **Anti-spoofing / liveness** — *chưa làm ở giai đoạn đầu*, nhưng kiến trúc phải chừa chỗ cắm vào
  (xem §6, `LivenessChecker` là interface no-op ở v1). Bắt buộc phải có trước khi lên production.
- Quản lý hành khách, giao diện nghiệp vụ, đồng bộ server.

---

## 3. Quyết định kỹ thuật đã chốt

| Hạng mục | Quyết định | Ghi chú |
|----------|-----------|---------|
| **Chiến lược dev** | Hybrid: **Python prototype → port C++** | Phase 0–5 Python trên laptop, Phase 6 port C++ lên board |
| **Input (Phase 0–5)** | Webcam laptop (OpenCV/V4L2/DirectShow) | Có thêm chế độ đọc file video để test lặp lại được |
| **Input (Phase 6)** | Đọc frame qua **shared memory** (GStreamer `shmsink`/`shmsrc` hoặc tương đương) | Tách tiến trình camera khỏi tiến trình AI |
| **Detector** | **SCRFD** (InsightFace) — bbox + 5 landmarks | Có ONNX sẵn, đã có tiền lệ convert RKNN thành công trên RK35xx |
| **Embedding** | **ArcFace** (InsightFace), 512-D | Bắt đầu với R50; nếu chậm trên board thì hạ xuống MobileFaceNet |
| **Vector DB** | **Qdrant** | Filter metadata tốt (passenger_id, tuyến, thời gian) |
| **UI** | Phase 0–5: overlay trên cửa sổ OpenCV. UI thật quyết định sau | Logic UI phải tách khỏi logic pipeline |
| **Ngôn ngữ code/comment** | Code + comment tiếng Anh, tài liệu tiếng Việt | Để port C++ và chia sẻ về sau dễ hơn |

---

## 4. Kiến trúc pipeline

```
                    ┌─────────────┐
   Camera ────────► │  FrameSource│  (webcam | video file | shm)
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │  Detector   │  SCRFD → [bbox, 5 landmarks, det_score]
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │  FaceGate   │  chọn 1 mặt chính (lớn nhất/gần tâm)
                    └──────┬──────┘   reject nếu 0 mặt hoặc >1 mặt
                           ▼
                    ┌─────────────┐
                    │ PoseEstimator│ 5 landmarks → yaw / pitch / roll
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │QualityScorer│  hard gates + weighted score ∈ [0,1]
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │EnrollSession│  state machine + pose buckets
                    │             │  giữ top-K frame mỗi bucket
                    └──────┬──────┘
                           │  (khi đủ bucket)
                           ▼
                    ┌─────────────┐
                    │FrameSelector│  chọn N frame cuối, ép đa dạng
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │  Embedder   │  ArcFace → 512-D, L2 normalize
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │ Consistency │  cosine giữa các embedding phải cao
                    │   Check     │  → phát hiện lẫn người khác
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │ VectorStore │  Qdrant upsert
                    └─────────────┘

   Song song: EventBus ──► UI (overlay OpenCV / sau này là UI thật)
```

**Nguyên tắc:** pipeline **không** biết gì về UI. Nó chỉ phát event (`FaceTooFar`, `TurnLeft`,
`BucketFilled`, `EnrollDone`...). UI subscribe và tự vẽ. Nhờ vậy đổi UI không đụng vào pipeline,
và port C++ chỉ cần port phần pipeline.

---

## 5. Quality scoring — thiết kế

Hai tầng, thứ tự bắt buộc:

### Tầng 1 — Hard gates (reject ngay, không tính điểm)

Rẻ trước, đắt sau — để bỏ frame xấu càng sớm càng tốt.

| Gate | Điều kiện | Lý do |
|------|-----------|-------|
| `det_score` | ≥ 0.7 | Detector không chắc thì bỏ |
| `face_count` | == 1 | Nhiều mặt → không biết enroll ai |
| `face_size` | bbox_width / frame_width ≥ 0.20 | Mặt quá nhỏ → thiếu chi tiết, embedding kém |
| `in_frame` | bbox nằm trọn trong khung, có margin | Mặt bị cắt → align sai |
| `roll` | \|roll\| ≤ 20° | Nghiêng đầu quá nhiều |
| `sharpness` | var(Laplacian) trên vùng mặt ≥ ngưỡng | Mờ do chuyển động hoặc mất nét |
| `brightness` | mean luma ∈ [50, 200] | Chống thiếu sáng / cháy sáng |
| `stability` | dịch chuyển landmark giữa 2 frame liên tiếp < ngưỡng | Đang chuyển động → chắc chắn mờ |

> Ngưỡng trong bảng là **giá trị khởi điểm để chỉnh**, không phải chân lý. Phase 5 sẽ hiệu chỉnh bằng dữ liệu thật.

### Tầng 2 — Weighted score

Mỗi metric chuẩn hoá về `[0, 1]`, rồi tổng có trọng số:

```
score = 0.30 * sharpness_norm
      + 0.20 * pose_norm        (càng gần pose mục tiêu của bucket càng cao)
      + 0.20 * size_norm
      + 0.15 * illumination_norm (mean gần 128 + std đủ lớn = tương phản tốt)
      + 0.10 * centering_norm
      + 0.05 * det_score
```

Trọng số nằm trong file config, **không hardcode**.

### Ghi chú kỹ thuật quan trọng

- **Sharpness phải chuẩn hoá theo kích thước mặt.** Variance-of-Laplacian tăng theo số pixel;
  không chuẩn hoá thì mặt gần luôn "nét hơn" mặt xa dù thực tế ngược lại. Resize crop mặt về
  kích thước cố định (vd 112×112) rồi mới đo.
- **Chỉ có 5 landmarks** → không tính được EAR (eye aspect ratio) để kiểm tra mắt mở, và không
  phát hiện được che mặt tốt. Nếu Phase 5 cho thấy đây là vấn đề thật, cân nhắc thêm model
  landmark 106 điểm. Ghi vào backlog, đừng làm sớm.
- **Pose từ 5 điểm** dùng `solvePnP` với mô hình 3D 5 điểm chuẩn. Độ chính xác đủ để chia bucket,
  **không** đủ để dùng như số đo chính xác.

---

## 6. Guided enrollment — state machine & pose buckets

### Pose buckets (khởi điểm — 5 ô)

| Bucket | Yaw | Pitch | Số frame giữ |
|--------|-----|-------|--------------|
| `FRONTAL` | −10°..+10° | −10°..+10° | 3 |
| `LEFT`    | −35°..−15° | −15°..+15° | 2 |
| `RIGHT`   | +15°..+35° | −15°..+15° | 2 |
| `UP`      | −15°..+15° | +12°..+30° | 2 |
| `DOWN`    | −15°..+15° | −30°..−12° | 2 |

Tổng mục tiêu: **11 frame**, chọn ra **N = 5–7** frame cuối để trích embedding.

> Vùng "chết" giữa các bucket là cố ý — frame ở ranh giới bị bỏ, tránh gán nhầm bucket khi
> pose estimate nhiễu.

### State machine

```
IDLE ──(phát hiện mặt ổn định)──► ALIGNING
ALIGNING ──(vào đúng khung + qua hard gates)──► CAPTURING
CAPTURING ──(mất mặt > 2s)──► ALIGNING
CAPTURING ──(đủ mọi bucket)──► PROCESSING
CAPTURING ──(quá timeout 30s)──► FAILED
PROCESSING ──(embedding + consistency OK)──► DONE
PROCESSING ──(consistency thất bại)──► FAILED
```

Mỗi state phát event hướng dẫn tương ứng cho UI ("Đưa mặt vào khung", "Quay sang trái"...).

### Chống trùng lặp

Trong một bucket, hai frame cách nhau < 300 ms hoặc có landmark gần như trùng thì chỉ giữ frame
điểm cao hơn. Mục tiêu là **đa dạng**, không phải 11 bản sao của cùng một khoảnh khắc.

### Consistency check (rất quan trọng)

Sau khi có N embedding, tính ma trận cosine similarity giữa chúng.
Nếu bất kỳ cặp nào < ngưỡng (khởi điểm 0.6) → nghi ngờ đã bắt nhầm sang người khác giữa chừng
→ **hủy toàn bộ session**, yêu cầu enroll lại. Thà bắt làm lại còn hơn đầu độc vector DB.

---

## 7. Cấu trúc thư mục dự kiến

```
FaceValidation/
├── PROJECT.md              # file này
├── ROADMAP.md              # tiến độ step-by-step
├── CLAUDE.md               # hướng dẫn ngắn cho AI assistant
├── DECISIONS.md            # nhật ký quyết định (tạo khi có quyết định đầu tiên cần ghi)
├── config/
│   └── default.yaml        # mọi ngưỡng, trọng số, tham số
├── models/                 # file .onnx (gitignore, có script tải)
├── src/face_validation/
│   ├── capture/            # FrameSource: webcam | file | shm
│   ├── detect/             # SCRFD runner
│   ├── pose/               # yaw/pitch/roll từ landmarks
│   ├── quality/            # metrics + scorer
│   ├── enroll/             # state machine, buckets, frame selector
│   ├── embed/              # ArcFace runner
│   ├── store/              # Qdrant client
│   ├── ui/                 # overlay OpenCV — CHỈ đọc, không quyết định gì
│   ├── events.py           # định nghĩa event
│   ├── types.py            # dataclass dùng chung (Face, QualityReport, ...)
│   ├── pipeline.py         # ghép mọi thứ
│   └── demo.py             # entrypoint nối pipeline với ui
├── tools/                  # benchmark, record dataset, replay, tuning
└── tests/
```

> `ui/` nằm trong package thay vì ngang hàng `src/` (khác với bản phác đầu) để
> `python -m face_validation.demo` chạy được mà không cần thêm thư mục vào PYTHONPATH.
> Ràng buộc về hướng phụ thuộc vẫn giữ nguyên: **không module nào trong lõi được import `ui`**.
> Chỉ `demo.py` và `tools/` — tức các entrypoint — được phép.

**Ràng buộc cho việc port C++ về sau:** mọi struct đi qua ranh giới module phải là dataclass
"phẳng" (số, mảng, không dùng đặc sản Python). Đừng dùng generator, duck typing, hay decorator
động ở lõi pipeline. Cứ hình dung mỗi module là một class C++.

---

## 8. Rủi ro đã lường trước

| Rủi ro | Ảnh hưởng | Hướng xử lý |
|--------|-----------|-------------|
| Quantize INT8 khi convert RKNN làm giảm độ chính xác embedding | Cao | Phase 6 phải đo cosine similarity ONNX-FP32 vs RKNN-INT8 trên cùng bộ ảnh; giữ FP16 cho ArcFace nếu cần |
| Ngưỡng chỉnh trên laptop không đúng với camera trên xe | Cao | Phase 5 thu dataset bằng **đúng camera sẽ dùng**, chỉnh lại ngưỡng |
| Trong xe điều kiện sáng khắc nghiệt (ngược sáng cửa kính, đêm) | Cao | Cần dataset thật ở nhiều điều kiện; cân nhắc camera IR ở giai đoạn sau |
| Chưa có anti-spoofing | Cao (bảo mật) | Bắt buộc phải có trước production. Chừa sẵn interface. |
| Hành khách không hợp tác quay mặt | Trung bình | Có chế độ dự phòng: chỉ cần FRONTAL + timeout ngắn hơn |
| 5 landmarks không đủ phát hiện nhắm mắt / che mặt | Trung bình | Đánh giá ở Phase 5, thêm model 106 điểm nếu cần |

---

## 9. Thuật ngữ

- **Frame tốt / best frame:** frame vượt mọi hard gate và có score cao trong bucket của nó.
- **Bucket:** một ô góc mặt (yaw, pitch) cần được lấp đầy trong quá trình enroll.
- **Session:** một lượt enroll của một hành khách, từ IDLE đến DONE/FAILED.
- **Embedding:** vector 512-D đã L2-normalize, đại diện cho gương mặt.
