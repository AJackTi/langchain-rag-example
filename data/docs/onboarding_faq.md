# Hướng dẫn Onboarding cho kỹ sư mới (FAQ)

Tài liệu trả lời các câu hỏi thường gặp trong tuần đầu tiên dành cho thành viên kỹ thuật mới gia nhập đội ngũ VelaCloud.

## Kết nối mạng nội bộ và bảo mật

### Cài đặt WireGuard VPN
- Mọi kỹ sư mới cần cài đặt **WireGuard VPN** để truy cập cụm staging và hệ thống giám sát nội bộ.
- Tải cấu hình profile từ cổng IT Portal (`vpn-vn.velacloud.example`), sau đó xác thực bằng tài khoản SSO công ty và mã OTP 2FA.

### Quản lý bí mật và biến môi trường
- Tuyệt đối **không commit file `.env` hay API key thật lên Git**.
- Toàn bộ khóa bí mật của môi trường staging và production được cấp phát qua **HashiCorp Vault**; môi trường local chỉ dùng file `.env` cá nhân được liệt kê trong `.gitignore`.

## Môi trường phát triển trên máy cá nhân

### Quy ước cổng mạng local (Loopback)
- Khi chạy thử dịch vụ trên máy cá nhân, mọi server test phải lắng nghe trên `127.0.0.1` (không bind `0.0.0.0`):
  - API chính chạy tại `http://127.0.0.1:8000`.
  - Dịch vụ Ollama local (nếu dùng model chạy nội bộ) mặc định chạy tại `http://127.0.0.1:11434`.
