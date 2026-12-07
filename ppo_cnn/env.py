"""Môi trường Rắn săn mồi dạng lưới 2D (4 kênh ảnh) hỗ trợ chạy song song cho CNN + PPO."""

from collections import deque
import random

import numpy as np

from ppo_cnn import config

# Bảng ánh xạ 4 hướng tuyệt đối: (dx, dy) theo hệ tọa độ (cột x, hàng y)
ACTION_DELTAS = [
    (0, -1),  # 0: Lên
    (1, 0),   # 1: Phải
    (0, 1),   # 2: Xuống
    (-1, 0),  # 3: Trái
]
OPPOSITE_ACTION = {0: 2, 1: 3, 2: 0, 3: 1}


class SnakeGridEnv:
    """Môi trường Rắn săn mồi lưới vuông trả về quan sát dạng ảnh 4 kênh cho mạng CNN."""

    def __init__(self, grid_size: int = config.GRID_SIZE) -> None:
        """Khởi tạo bàn cờ kích thước grid_size x grid_size."""
        self.grid_size = grid_size
        self.max_cells = grid_size * grid_size
        self.snake: deque[tuple[int, int]] = deque()
        self.snake_set: set[tuple[int, int]] = set()
        self.direction = 1  # Mặc định đi sang phải
        self.food: tuple[int, int] | None = None
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self.reset()

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Đặt lại bàn cờ về trạng thái ban đầu cho ván mới.

        Returns:
            Bộ (observation, action_mask):
                - observation: Mảng float32 kích thước (4, grid_size, grid_size).
                - action_mask: Mảng bool kích thước (4,) đánh dấu hành động hợp lệ.
        """
        mid = self.grid_size // 2
        self.direction = 1  # Đi sang phải
        initial_body = [(mid, mid), (mid - 1, mid), (mid - 2, mid)]
        self.snake = deque(initial_body)
        self.snake_set = set(initial_body)
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self._place_food()
        return self.get_observation(), self.get_action_mask()

    def _place_food(self) -> None:
        """Đặt mồi ngẫu nhiên vào một trong các ô còn trống trên bàn cờ."""
        empty_cells = [
            (x, y)
            for x in range(self.grid_size)
            for y in range(self.grid_size)
            if (x, y) not in self.snake_set
        ]
        if not empty_cells:
            self.food = None
            return
        self.food = random.choice(empty_cells)

    def get_action_mask(self) -> np.ndarray:
        """Trả về mặt nạ hành động hợp lệ (khóa hướng quay ngược 180 độ).

        Returns:
            Mảng bool độ dài 4 (True là được phép chọn, False là bị khóa).
        """
        mask = np.ones(config.NUM_ACTIONS, dtype=bool)
        mask[OPPOSITE_ACTION[self.direction]] = False
        return mask

    def get_observation(self) -> np.ndarray:
        """Tạo tensor ảnh 4 kênh kích thước (4, grid_size, grid_size) cho mạng CNN.

        - Kênh 0: Vị trí đầu rắn (1.0).
        - Kênh 1: Thân rắn giảm dần giá trị từ gần đầu (1.0) về phía đuôi (0.1)
                  để CNN nhận biết thứ tự đốt thân và chiều di chuyển.
        - Kênh 2: Vị trí đốt đuôi cuối cùng (1.0).
        - Kênh 3: Vị trí mồi (1.0).
        """
        obs = np.zeros((config.IN_CHANNELS, self.grid_size, self.grid_size), dtype=np.float32)

        snake_len = len(self.snake)
        head_x, head_y = self.snake[0]
        obs[0, head_y, head_x] = 1.0

        # Đánh dấu thân rắn theo thang độ tuổi từ đầu tới đuôi
        for idx, (x, y) in enumerate(self.snake):
            obs[1, y, x] = 1.0 - 0.9 * (idx / max(snake_len - 1, 1))

        tail_x, tail_y = self.snake[-1]
        obs[2, tail_y, tail_x] = 1.0

        if self.food is not None:
            obs[3, self.food[1], self.food[0]] = 1.0

        return obs

    def _distance_to_food(self, pos: tuple[int, int]) -> int:
        """Tính khoảng cách Manhattan từ một ô tới mồi."""
        if self.food is None:
            return 0
        return abs(pos[0] - self.food[0]) + abs(pos[1] - self.food[1])

    def step(self, action: int) -> tuple[np.ndarray, np.ndarray, float, bool, dict]:
        """Thực hiện một bước di chuyển theo hướng tuyệt đối.

        Args:
            action: Hướng di chuyển (0=Lên, 1=Phải, 2=Xuống, 3=Trái).

        Returns:
            Bộ (obs, action_mask, reward, done, info).
        """
        # Chặn quay ngược 180 độ trong trường hợp hành động không hợp lệ
        if action == OPPOSITE_ACTION[self.direction]:
            action = self.direction

        self.direction = action
        self.steps += 1
        self.steps_since_food += 1

        head_x, head_y = self.snake[0]
        old_dist = self._distance_to_food((head_x, head_y))

        dx, dy = ACTION_DELTAS[action]
        new_head = (head_x + dx, head_y + dy)
        nx, ny = new_head

        # Kiểm tra đụng tường
        if nx < 0 or nx >= self.grid_size or ny < 0 or ny >= self.grid_size:
            return self._finish_episode(config.REWARD_DEATH, won=False, reason="wall")

        # Đốt đuôi sẽ di chuyển đi nếu bước này không ăn mồi
        will_eat = new_head == self.food
        tail = self.snake[-1]

        # Kiểm tra tự cắn vào thân (được phép bước vào vị trí đuôi cũ nếu không ăn mồi)
        if new_head in self.snake_set and (will_eat or new_head != tail):
            return self._finish_episode(config.REWARD_DEATH, won=False, reason="self")

        # Cập nhật vị trí rắn
        self.snake.appendleft(new_head)
        self.snake_set.add(new_head)

        if will_eat:
            self.score += 1
            self.steps_since_food = 0
            # Kiểm tra điều kiện phá đảo (lấp kín 100% bàn cờ)
            if len(self.snake) == self.max_cells:
                return self._finish_episode(config.REWARD_WIN, won=True, reason="win")
            self._place_food()
            reward = config.REWARD_FOOD
        else:
            removed_tail = self.snake.pop()
            if removed_tail != new_head:
                self.snake_set.discard(removed_tail)

            # Kiểm tra hết thời gian không ăn mồi (chống đi vòng lặp vô hạn)
            max_idle = max(self.max_cells, 4 * len(self.snake) + 40)
            if self.steps_since_food > max_idle:
                return self._finish_episode(config.REWARD_DEATH, won=False, reason="timeout")

            # Thưởng/phạt nhẹ theo khoảng cách tiến gần hay ra xa mồi
            new_dist = self._distance_to_food(new_head)
            reward = config.REWARD_STEP
            if new_dist < old_dist:
                reward += config.REWARD_CLOSER
            elif new_dist > old_dist:
                reward += config.REWARD_FARTHER

        return self.get_observation(), self.get_action_mask(), reward, False, {}

    def _finish_episode(
        self, reward: float, won: bool, reason: str
    ) -> tuple[np.ndarray, np.ndarray, float, bool, dict]:
        """Đóng gói thông tin kết thúc ván chơi."""
        info = {
            "score": self.score,
            "steps": self.steps,
            "won": won,
            "reason": reason,
        }
        return self.get_observation(), self.get_action_mask(), reward, True, info


class VectorizedSnakeEnv:
    """Quản lý nhiều môi trường SnakeGridEnv chạy đồng thời để tăng tốc thu thập mẫu cho PPO."""

    def __init__(
        self,
        num_envs: int = config.NUM_ENVS,
        grid_size: int = config.GRID_SIZE,
    ) -> None:
        self.num_envs = num_envs
        self.envs = [SnakeGridEnv(grid_size=grid_size) for _ in range(num_envs)]

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Đặt lại tất cả các môi trường song song."""
        obs_list = []
        mask_list = []
        for env in self.envs:
            obs, mask = env.reset()
            obs_list.append(obs)
            mask_list.append(mask)
        return np.stack(obs_list), np.stack(mask_list)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """Tiến một bước trên toàn bộ các môi trường và tự động reset các ván vừa kết thúc."""
        obs_list = []
        mask_list = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        finished_infos: list[dict] = []

        for idx, (env, act) in enumerate(zip(self.envs, actions)):
            obs, mask, reward, done, info = env.step(int(act))
            rewards[idx] = reward
            dones[idx] = done
            if done:
                finished_infos.append(info)
                obs, mask = env.reset()
            obs_list.append(obs)
            mask_list.append(mask)

        return np.stack(obs_list), np.stack(mask_list), rewards, dones, finished_infos

