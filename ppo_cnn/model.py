"""Kiến trúc mạng nơ-ron tích chập Actor-Critic (CNN) cho thuật toán PPO."""

import os

import numpy as np
import torch
from torch.distributions import Categorical
import torch.nn as nn

from ppo_cnn import config


def _init_orthogonal(layer: nn.Module, gain: float = np.sqrt(2)) -> nn.Module:
    """Khởi tạo trọng số trực giao (Orthogonal Initialization) giúp PPO hội tụ ổn định."""
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        if layer.bias is not None:
            nn.init.constant_(layer.bias, 0.0)
    return layer


class SnakeActorCriticCNN(nn.Module):
    """Mạng CNN chia sẻ đặc trưng không gian 2D cho cả 2 nhánh Actor (chính sách) và Critic (giá trị)."""

    def __init__(
        self,
        grid_size: int = config.GRID_SIZE,
        in_channels: int = config.IN_CHANNELS,
        num_actions: int = config.NUM_ACTIONS,
    ) -> None:
        """Khởi tạo các lớp tích chập trích xuất bản đồ và 2 nhánh đầu ra Actor/Critic."""
        super().__init__()
        self.grid_size = grid_size

        # Nhánh tích chập giữ nguyên cấu trúc không gian của bàn cờ
        self.conv = nn.Sequential(
            _init_orthogonal(nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)),
            nn.ReLU(),
            _init_orthogonal(nn.Conv2d(32, 64, kernel_size=3, padding=1)),
            nn.ReLU(),
            _init_orthogonal(nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Tự tính kích thước đầu ra sau khối tích chập theo grid_size
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, grid_size, grid_size)
            conv_out_size = self.conv(dummy).shape[1]

        self.fc = nn.Sequential(
            _init_orthogonal(nn.Linear(conv_out_size, 256)),
            nn.ReLU(),
        )

        # Nhánh Actor: dự đoán xác suất chọn 4 hướng di chuyển
        self.actor = _init_orthogonal(nn.Linear(256, num_actions), gain=0.01)
        # Nhánh Critic: ước lượng tổng phần thưởng kỳ vọng V(s) từ trạng thái hiện tại
        self.critic = _init_orthogonal(nn.Linear(256, 1), gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Lan truyền xuôi trả về (action_logits, state_value)."""
        features = self.fc(self.conv(obs))
        logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Chọn hành động có áp dụng Action Masking và trả về log_prob, entropy, value.

        Args:
            obs: Tensor ảnh đầu vào (B, 4, H, W).
            action_mask: Tensor bool (B, 4) đánh dấu hướng hợp lệ.
            action: Nếu truyền vào thì tính log_prob của hành động đó (dùng lúc cập nhật PPO).
            deterministic: True để luôn chọn hành động có xác suất cao nhất (khi xem AI chơi).

        Returns:
            Bộ (action, log_prob, entropy, value).
        """
        logits, value = self.forward(obs)
        # Gán giá trị rất âm cho hướng không hợp lệ (quay ngược 180 độ) để xác suất bằng 0
        masked_logits = logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=masked_logits)

        if action is None:
            if deterministic:
                action = torch.argmax(masked_logits, dim=-1)
            else:
                action = dist.sample()

        return action, dist.log_prob(action), dist.entropy(), value

    def save(self, file_name: str = config.MODEL_FILENAME) -> str:
        """Lưu trọng số mô hình PPO-CNN vào thư mục checkpoints."""
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        file_path = os.path.join(config.CHECKPOINT_DIR, file_name)
        torch.save(self.state_dict(), file_path)
        return file_path

    def load(self, file_name: str = config.MODEL_FILENAME) -> bool:
        """Tải trọng số mô hình nếu tồn tại và khớp kiến trúc."""
        file_path = os.path.join(config.CHECKPOINT_DIR, file_name)
        if not os.path.exists(file_path):
            return False
        try:
            state_dict = torch.load(
                file_path, map_location=config.DEVICE, weights_only=True
            )
            self.load_state_dict(state_dict)
        except RuntimeError:
            print(
                f"Cảnh báo: Checkpoint '{file_path}' không khớp kiến trúc CNN hiện tại "
                f"(GRID_SIZE={self.grid_size}). Sẽ huấn luyện mới."
            )
            return False
        return True

