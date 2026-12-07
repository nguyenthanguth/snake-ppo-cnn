"""Cấu hình tập trung cho nhánh Rắn săn mồi sử dụng CNN + PPO."""

import torch

# Thiết lập bàn cờ lưới vuông (10x10 = 100 ô, điểm tối đa phá đảo = 97)
GRID_SIZE = 10
CELL_SIZE = 48  # Kích thước mỗi ô (pixel) khi hiển thị bằng Pygame
PLAY_FPS = 15  # Tốc độ hiển thị khi xem AI tự chơi

# Thiết lập huấn luyện song song & siêu tham số PPO
NUM_ENVS = 16  # Số bàn cờ chạy song song để thu thập dữ liệu đa dạng
ROLLOUT_STEPS = 128  # Số bước thu thập mỗi môi trường trước mỗi lần cập nhật (16 * 128 = 2048 mẫu)
PPO_EPOCHS = 4  # Số vòng duyệt lại tập rollout mỗi lần cập nhật
MINI_BATCH_SIZE = 256  # Kích thước mini-batch trong mỗi vòng PPO

LEARNING_RATE = 3e-4  # Tốc độ học chuẩn cho PPO với Adam
GAMMA = 0.99  # Hệ số chiết khấu dài hạn (quan trọng để rắn biết quy hoạch đường đi phá đảo)
GAE_LAMBDA = 0.95  # Tham số GAE cân bằng giữa độ lệch và phương sai của Advantage
CLIP_EPS = 0.2  # Ngưỡng cắt tỉ lệ xác suất (PPO Clipped Objective)
VALUE_COEF = 0.5  # Trọng số hàm mất mát của Critic (Value Loss)
ENTROPY_COEF = 0.01  # Trọng số khuyến khích khám phá (Entropy Bonus)
MAX_GRAD_NORM = 0.5  # Ngưỡng cắt gradient để tránh bùng nổ trọng số

# Số kênh đầu vào cho mạng CNN: [Đầu rắn, Thân rắn theo thứ tự, Đuôi rắn, Mồi]
IN_CHANNELS = 4
NUM_ACTIONS = 4  # 4 hướng tuyệt đối: 0=Lên, 1=Phải, 2=Xuống, 3=Trái

# Mức thưởng / phạt chuẩn hóa (thang nhỏ giúp hàm giá trị Critic của PPO học mượt hơn)
REWARD_FOOD = 1.0  # Ăn được mồi
REWARD_WIN = 10.0  # Phá đảo (lấp kín 100% bàn cờ)
REWARD_DEATH = -1.0  # Đụng tường, tự cắn thân hoặc hết thời gian không ăn mồi
REWARD_CLOSER = 0.02  # Tiến gần mồi hơn
REWARD_FARTHER = -0.025  # Đi xa mồi hơn
REWARD_STEP = -0.002  # Phạt rất nhẹ mỗi bước để tránh đi lòng vòng

# Đường dẫn lưu checkpoint và log
CHECKPOINT_DIR = "checkpoints"
MODEL_FILENAME = "snake_ppo_cnn.pth"
LOG_DIR = "logs"

# Tự động chọn GPU nếu máy có CUDA, ngược lại chạy trên CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

