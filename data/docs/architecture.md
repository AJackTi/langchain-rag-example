# Kiến trúc hệ thống VelaCloud

VelaCloud là nền tảng API quản trị dữ liệu và phân tích thời gian thực dành cho đội ngũ kỹ thuật. Tài liệu này mô tả các dịch vụ cốt lõi, cam kết SLA và giới hạn lưu lượng (rate limit).

## Dịch vụ cốt lõi

### SVC-AUTH-02 — Dịch vụ xác thực và cấp phát JWT
- Mã dịch vụ nội bộ: `SVC-AUTH-02`.
- Chịu trách nhiệm xác thực OAuth 2.0, cấp phát JSON Web Token (JWT) theo thuật toán RS256 và xoay vòng khóa ký (signing key rotation) định kỳ mỗi 24 giờ.
- Thời gian sống (TTL) của access token là 15 phút; refresh token là 7 ngày và chỉ lưu qua cookie `HttpOnly` + `Secure`.

### SVC-BILL-04 — Dịch vụ thanh toán và hạn mức
- Mã dịch vụ nội bộ: `SVC-BILL-04`.
- Theo dõi mức tiêu thụ API theo thời gian thực bằng Redis sliding window và đồng bộ hóa đơn định kỳ cuối tháng với hệ thống kế toán.

## Cam kết độ ổn định và hiệu năng

### SLA-99.95 và ngưỡng độ trễ SLO
- Mức cam kết sẵn sàng cho gói Pro và Enterprise là `SLA-99.95` (tối đa khoảng 21.6 phút downtime mỗi tháng).
- Mục tiêu độ trễ p95 cho các API đọc dữ liệu là dưới **180 ms** ở khu vực Đông Nam Á (ap-southeast-1).

### Giới hạn lưu lượng (Rate Limits)
- Gói **Starter**: tối đa **30 requests/phút** cho mỗi workspace.
- Gói **Pro**: tối đa **120 requests/phút** cho mỗi workspace.
- Gói **Enterprise**: tối đa **1,000 requests/phút** và có thể nâng thêm theo hợp đồng riêng.
