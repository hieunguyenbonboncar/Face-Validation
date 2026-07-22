# Nhật ký quyết định

Ghi lại các quyết định kỹ thuật **khác với** hoặc **bổ sung cho** [PROJECT.md](PROJECT.md),
kèm lý do và số liệu. Mới nhất ở trên.

---

## 2026-07-22 — Phase 3: state machine, event, và review Codex

**Kiến trúc event — trả về value, không callback.** PROJECT.md nói "pipeline phát event, UI subscribe".
Thay vì observer/callback (khó port C++), `EnrollSession.update(frame_result)` trả về một
`SessionUpdate` mỗi frame (state + guidance + progress + list event rời rạc). UI đọc và vẽ. Đây là
value-return thuần, map thẳng sang C++ (`struct SessionUpdate` + `std::vector<Event>`).

**Guidance gắn theo TÊN bucket, không theo dấu yaw thô.** `BUCKET_GUIDANCE` ánh xạ
LEFT→"turn left", UP→"look up"... Nhờ vậy nếu dấu yaw thực tế trên webcam bị lật, chỉ cần đổi
`pose.axis_signs.yaw` là cả bucket assignment lẫn guidance tự khớp lại — không có chỗ nào hardcode
"yaw<0 thì turn left".

**PROCESSING tách riêng dù Phase 3 chưa embedding.** Phase 3 `PROCESSING` chỉ chạy selector rồi
sang DONE. Tách nó thành state riêng (thay vì gộp vào CAPTURING) để Phase 4 chèn embedding +
consistency check vào đúng đây mà không phải sửa state machine — consistency fail sẽ đẩy
PROCESSING→FAILED.

**Timeout có ân hạn.** §6 nói timeout → FAILED. Nhưng tôi cho: nếu hết giờ mà các bucket **bắt buộc**
(`required_buckets`, mặc định [FRONTAL]) đã đầy → vẫn PROCESSING (thành công). Khớp với "chế độ dự
phòng: chỉ cần FRONTAL" ở phần rủi ro PROJECT.md — hành khách không hợp tác vẫn enroll được nếu ít
nhất có ảnh chính diện.

### Review Codex — 2 bug thật, đã sửa + có test hồi quy

| # | Bug | Sửa |
|---|-----|-----|
| 1 | Session chặn capture khi bucket đã đầy → frame tốt đến sau không thay được frame kém (top-K của collector bị vô hiệu) | Bỏ guard `not filled` trong `_step_capturing`; luôn đưa frame accepted cho collector, để chính collector quyết định top-K |
| 2 | Selector round-robin không lấp slot còn lại theo điểm toàn cục → frame thứ 2 của bucket mạnh được chọn trước frame tốt hơn của bucket khác (trái docstring) | Viết lại: 1 pass đa dạng (tốt nhất mỗi bucket) → rồi sort phần còn lại theo điểm toàn cục |

Bài học: cả 2 bug đều là "logic đúng ở module con nhưng bị module cha vô hiệu hoá". Collector có top-K
đúng nhưng session không gọi tới; selector có docstring đúng nhưng code không làm theo. Test đơn vị
từng module pass hết mà tích hợp vẫn sai — cần test ở tầng session (đã thêm).

---

## 2026-07-22 — Vòng dẫn hướng đặt mặt (guide)

**Yêu cầu:** vẽ một vòng để người dùng đưa mặt vào, "cố định khung hình cho dễ tính toán".

**Làm rõ quan trọng:** các metric **đã** bất biến theo vị trí + kích thước mặt (sharpness chuẩn hoá
112×112, motion chia theo khoảng cách mắt). Nên vòng **không** làm phép tính downstream đơn giản hơn.
Giá trị thật của nó là **UX + tính nhất quán khung**: mặt vào giữa, đúng khoảng cách → pose ổn định,
ánh sáng đều, và hướng dẫn người dùng (giống vòng Face ID).

**Thiết kế — tách 2 lớp, tránh nhét logic vào UI:**
- `config.guide`: hình học (tâm, bán kính theo tỉ lệ) + ngưỡng căn (fill_min/max, center_tolerance).
  Bán kính theo **cạnh ngắn** của khung nên `radius_x == radius_y` ra hình tròn thật, không bị 16:9 kéo méo.
- `enroll/guide.py`: `GuideRegion` (hình học px) + `evaluate_alignment` → trạng thái
  (NO_FACE / OFF_CENTER / TOO_FAR / TOO_CLOSE / ALIGNED) + hint. **Pure geometry**, có test.
- `ui/overlay.py`: chỉ vẽ (xanh khi căn, vàng + hint khi chưa). UI không quyết định gì.

**Ranh giới phase:** Phase 2 dùng kết quả căn chỉnh **chỉ để tô màu + hiện hint**. Nó **chưa** là
hard gate. Phase 3 sẽ nâng chính `evaluate_alignment` này thành cổng của trạng thái ALIGNING (§6) —
đặt logic ở `enroll/` từ đầu chính là để lần nâng đó không phải chuyển code qua ranh giới UI.

**Thứ tự kiểm tra căn chỉnh cố ý:** lệch tâm trước, khoảng cách sau — khớp cách người dùng đọc hint
(định vị trước, chỉnh xa/gần sau). `fill` dùng cạnh **nhỏ** của bbox để mặt nghiêng (bbox rộng) không
bị hiểu nhầm là đứng gần.

---

## 2026-07-22 — Phase 2: quy ước dấu head-pose (`pose.axis_signs`)

**Vấn đề:** `cv2.decomposeProjectionMatrix` trả góc Euler có dấu phụ thuộc quy ước camera,
việc lật Y (model Y-up ↔ ảnh Y-down) và việc lật gương của preview. Không thể suy ra dấu đúng
chỉ bằng lý luận, và tôi không test webcam trực tiếp được.

**Cách chốt:** đưa dấu mỗi trục vào config (`pose.axis_signs`) và pin bằng **test round-trip xác định**:
lấy mô hình 3D, xoay một góc (yaw,pitch,roll) đã biết, chiếu ra 2D bằng đúng camera của estimator,
đưa landmark 2D ngược lại vào estimator, khẳng định nó khôi phục đúng góc.

**Kết quả hiệu chỉnh:**
- `yaw: -1` — raw ngược so với quy ước "quay phải = dương".
- `pitch: +1` — raw đã đúng.
- `roll: +1` — **không** chọn theo round-trip mà chọn để **khớp dấu với `metrics.roll_degrees`**
  (định nghĩa theo ảnh: mắt-phải thấp hơn → roll dương). Lý do: roll hiển thị ở 2 chỗ (metrics panel
  và pose panel); nếu hai chỗ ngược dấu thì gây rối. Quy ước round-trip của roll là tuỳ ý (do phép
  lật Y trong generator), nên metrics roll là "nguồn chân lý" cho dấu roll.

**Còn phải xác nhận:** dấu **yaw thực tế trên webcam có gương** — nếu quay đầu mà bucket LEFT/RIGHT
ra ngược, đổi `pose.axis_signs.yaw` (1 dòng config), không sửa code. Đây đúng là lý do dấu nằm ở config.

**Quyết định khác:**
- Smoother mặc định **median** (window 5) thay vì EMA: pose từ 5 điểm nhiễu, median khử outlier
  một-frame tốt hơn nên ít làm bucket nhấp nháy. EMA vẫn có sẵn, chọn trong config.
- Bucket **chạm cạnh** (LEFT.yaw_max = UP.yaw_min = −15) được phép; chỉ cấm chồng lấn có **diện tích**.
  Điểm chạm là tập đo-0, pose rơi đúng lên đó lấy bucket liệt kê trước — vô hại.
- Pose **chưa** đưa vào quality score. Score pose cần một pose *mục tiêu*, mà mục tiêu thuộc về
  session enroll (Phase 3). Trọng số `pose: 0.20` trong config vẫn nằm đó, scorer tự bỏ qua.

---

## 2026-07-21 — Kết quả code review Phase 0 + 1 (Codex)

Review độc lập bằng `/codex:review` sau khi hoàn thành Phase 0 và 1. Tìm ra 9 điểm, đã xử lý 8.

### Đã sửa

| # | Vấn đề | Cách sửa |
|---|--------|----------|
| 1 | `det_size` không chia hết cho stride → anchor grid lệch, bbox sai âm thầm | Validate `det_size` phải là bội của 32 lúc load config, cộng thêm assert số anchor khớp số prediction mỗi stride lúc chạy |
| 2 | Weight/`illumination_mix` viết sai tên → thành phần bị âm thầm loại khỏi score | Validate whitelist khoá theo `KNOWN_WEIGHTS`, bắt buộc không âm và tổng > 0 |
| 3 | Ramp/Trapezoid ngược thứ tự → metric tốt hơn lại bị chấm thấp hơn | Bắt buộc `poor <= good` và `hard_low <= low <= high <= hard_high`; `centering.max_offset > 0` |
| 4 | Khoá lạ bị bỏ qua im lặng (`score_threhsold` → dùng default 0.5) | Reject mọi khoá không nằm trong whitelist ở mọi cấp |
| 5 | `mirror: "false"` thành `True`; `providers: <string>` thành list ký tự | Kiểm tra kiểu nghiêm ngặt, không ép kiểu bằng `bool()`/`list()` |
| 6 | Đường dẫn tương đối phụ thuộc vị trí file config | `PROJECT_ROOT` suy ra từ vị trí package, độc lập với `--config` |
| 7 | Clip bbox về `width-1` nhưng dùng làm slice endpoint → mất hàng/cột cuối | Chuyển sang nửa mở, clip về `width`/`height` |
| 8 | Loop video tạo motion spike giả ở điểm nối | Reset `_index` về 0 khi loop → timestamp lùi → `StabilityTracker` coi là lần bắt mới |

### Chưa sửa (có chủ đích)

| # | Vấn đề | Lý do hoãn |
|---|--------|-----------|
| 9 | `config/default.yaml` không nằm trong wheel → `load_config()` fail nếu cài bằng wheel thường | Hiện chỉ dùng editable install. Đã đưa vào backlog ROADMAP. |

**Bài học rút ra:** Toàn bộ nhóm #2–#5 là cùng một loại lỗi — file config *tuyên bố* trong docstring
rằng typo sẽ fail lúc khởi động, nhưng thực tế chỉ đọc những khoá nó nhận ra và bỏ qua phần còn lại.
Đây đúng là loại bug nguy hiểm nhất cho dự án này: nó không gây crash, chỉ làm hệ thống chạy với
tham số khác điều mình tưởng, và hậu quả chỉ lộ ra sau nhiều tháng dưới dạng "nhận diện kém đi mà
không rõ từ lúc nào".

### Số đo tại thời điểm review

- Detector `det_500m.onnx` trên CPU laptop: **10.4 ms/frame** (~96 FPS trần), quality stage 0.6 ms
- Test suite: **87 test pass**
- Kiểm chứng decode trên ảnh thật: landmark nằm trong bbox, đúng thứ tự giải phẫu (mắt trên mũi,
  mũi trên miệng, trái/phải đúng chiều)
