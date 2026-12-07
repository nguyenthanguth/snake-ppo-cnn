# Snake AI — CNN + PPO (PyTorch)

Dự án tự xây dựng AI chơi **Rắn săn mồi (bàn cờ `10×10`)** từ đầu bằng **PyTorch** sử dụng mạng tích chập **Actor-Critic CNN** kết hợp thuật toán **Proximal Policy Optimization (PPO + GAE + Action Masking)**, chạy song song 16 môi trường và đã đạt khả năng **phá đảo 100% bàn cờ (`97/97` điểm — lấp kín cả 100 ô)**.

## Điểm nổi bật

- **Quan sát ảnh 4 kênh toàn bàn cờ (`4 × 10 × 10`):**
  1. Vị trí đầu rắn.
  2. Thân rắn theo dải độ tuổi giảm dần từ đầu đến đuôi (giúp CNN nhận biết chiều chuyển động và đốt đuôi sắp mở đường).
  3. Vị trí đốt đuôi cuối cùng.
  4. Vị trí mồi.
- **Action Masking:** Dùng 4 hướng tuyệt đối (`Lên / Phải / Xuống / Trái`) khớp trực tiếp với không gian 2D của CNN và tự động khóa hướng quay ngược 180°.
- **PPO + GAE + Vectorized Environments:** Chạy đồng thời 16 bàn cờ (`VectorizedSnakeEnv`), chuẩn hóa Advantage và cắt ngưỡng gradient giúp quá trình huấn luyện ổn định, mượt mà ngay trên CPU.
- **Đi kèm sẵn mô hình đã huấn luyện (`checkpoints/snake_ppo_cnn.pth`):** Có thể chạy xem AI tự chơi ngay sau khi cài thư viện.

## Cấu trúc thư mục

```text
snake-ppo-cnn/
├── ppo_cnn/
│   ├── __init__.py
│   ├── config.py        # Cấu hình bàn cờ 10x10, 16 môi trường song song và siêu tham số PPO
│   ├── env.py           # Môi trường lưới 4 kênh ảnh + Action Masking + VectorizedSnakeEnv
│   ├── model.py         # Mạng tích chập Actor-Critic CNN (khởi tạo trọng số trực giao)
│   ├── train_ppo.py     # Vòng lặp huấn luyện PPO + GAE + lưu checkpoint theo đỉnh Avg50 + log CSV
│   └── play_ppo.py      # Giao diện Pygame hiển thị AI tự chơi và đếm số lần phá đảo
├── checkpoints/
│   └── snake_ppo_cnn.pth  # Trọng số mô hình đã huấn luyện sẵn
├── logs/                # Thư mục lưu tệp log huấn luyện (.csv)
└── requirements.txt     # Thư viện cần thiết
```

## Cài đặt môi trường

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Cách sử dụng

### 1. Xem AI tự chơi ngay bằng mô hình có sẵn
```powershell
python -m ppo_cnn.play_ppo
```
*(Chỉnh tốc độ hiển thị FPS: `python -m ppo_cnn.play_ppo --speed 20`)*

### 2. Tiếp tục huấn luyện từ checkpoint hiện có
```powershell
python -m ppo_cnn.train_ppo
```

### 3. Huấn luyện mô hình mới hoàn toàn từ đầu
```powershell
python -m ppo_cnn.train_ppo --new
```
- Giới hạn số đợt cập nhật: `python -m ppo_cnn.train_ppo --new --max-updates 500`
- Tùy chỉnh số bàn cờ chạy song song: `python -m ppo_cnn.train_ppo --envs 16`
