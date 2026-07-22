# CLAUDE.md

## Bắt đầu phiên làm việc

1. Đọc [PROJECT.md](PROJECT.md) — ngữ cảnh, mục tiêu, kiến trúc, quyết định đã chốt.
2. Đọc [ROADMAP.md](ROADMAP.md) — đang ở phase nào, việc tiếp theo là gì.
3. Chỉ làm việc thuộc phase hiện tại. Nếu phát hiện việc thuộc phase sau, ghi vào backlog, đừng làm sớm.

## Nguyên tắc trong repo này

- **Code và comment bằng tiếng Anh. Tài liệu (.md) bằng tiếng Việt.**
- **Không hardcode ngưỡng.** Mọi con số điều chỉnh được phải nằm trong `config/default.yaml`.
- **Viết Python với tư duy C++.** Toàn bộ code sẽ được port sang C++ ở Phase 6:
  dùng dataclass phẳng cho dữ liệu qua lại giữa các module, tránh generator / duck typing /
  metaclass ở lõi pipeline. Mỗi module nên ánh xạ được thành một class C++.
- **Pipeline không biết gì về UI.** Pipeline phát event; UI subscribe. Không gọi `cv2.imshow`
  ở bất kỳ đâu trong `src/face_validation/`.
- **Mọi ngưỡng đều là giả định cho đến khi được xác minh bằng dữ liệu thật ở Phase 5.**
  Khi viết một ngưỡng mới, kèm comment nói rõ nó xuất phát từ đâu.

## Cập nhật tài liệu

- Xong một mục trong ROADMAP → tick `[x]` ngay.
- Có quyết định kỹ thuật trái với PROJECT.md (đổi model, đổi ngưỡng vì đo được, đổi kiến trúc) →
  ghi vào `DECISIONS.md` kèm **lý do** và **số liệu**, rồi cập nhật PROJECT.md.
- Đừng sửa mục tiêu trong PROJECT.md mà không hỏi.
