# Incident Runbook — Xử lý sự cố VelaCloud

Tài liệu hướng dẫn đội vận hành (SRE / On-Call) chẩn đoán nhanh các mã lỗi phổ biến trên production và quy trình leo thang sự cố.

## Mã lỗi xác thực

### ERR-4021 — Lỗi xác thực chữ ký JWT hết hạn hoặc lệch đồng hồ
- **Mã lỗi:** `ERR-4021` (HTTP 401 Unauthorized từ dịch vụ `SVC-AUTH-02`).
- **Nguyên nhân phổ biến:**
  1. Khóa ký JWKS vừa xoay vòng nhưng gateway chưa làm mới bộ nhớ đệm (cache TTL cũ quá 5 phút).
  2. Đồng hồ hệ thống của client hoặc worker bị lệch NTP vượt quá **60 giây**.
- **Cách khắc phục:**
  1. Chạy lệnh `vela-ctl auth refresh-jwks` trên API Gateway để nạp lại khóa công khai mới nhất.
  2. Kiểm tra đồng bộ NTP (`chronyc tracking`) trên các node báo lỗi và đặt lại đồng hồ nếu độ lệch vượt 60 giây.
  3. Yêu cầu client gọi lại refresh token để nhận access token mới.

## Mã lỗi cơ sở dữ liệu và truy xuất

### ERR-5088 — Cạn kiệt kết nối Vector Store khi nạp tài liệu hàng loạt
- **Mã lỗi:** `ERR-5088` (HTTP 503 Service Unavailable).
- **Nguyên nhân phổ biến:** Job ingest đẩy quá **500 chunks/request** đồng thời làm cạn kiệt connection pool của cụm tìm kiếm vector.
- **Cách khắc phục:**
  1. Giảm kích thước batch ingest xuống tối đa **100 chunks/request** và bật exponential backoff.
  2. Tăng tạm giới hạn `VECTOR_POOL_MAX_CONN` từ 20 lên 50 trên cụm staging/prod nếu lưu lượng hợp lệ.

## Quy trình leo thang sự cố (Escalation)

### Leo thang lên On-Call Tier 2
- Nếu sự cố mức độ SEV-1 ảnh hưởng hơn 5% lưu lượng người dùng và chưa khắc phục được sau **15 phút**, kỹ sư trực Tier 1 bắt buộc phải báo cho **On-Call Tier 2** qua kênh Slack `#ops-sev1` và tạo incident ticket kèm mã lỗi cụ thể.
