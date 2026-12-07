"""Chế độ hiển thị Pygame để xem mô hình CNN + PPO tự chơi trên bàn cờ 10x10."""

import argparse

import pygame
import torch

from ppo_cnn import config
from ppo_cnn.env import SnakeGridEnv
from ppo_cnn.model import SnakeActorCriticCNN


def _draw_board(
    screen: pygame.Surface,
    font: pygame.font.Font,
    env: SnakeGridEnv,
    wins: int,
) -> None:
    """Vẽ bàn cờ lưới, thân rắn chuyển màu từ đầu tới đuôi và vị trí mồi."""
    cell = config.CELL_SIZE
    screen.fill((18, 18, 24))

    # Vẽ đường lưới mờ giúp dễ quan sát từng ô
    grid_px = env.grid_size * cell
    for i in range(env.grid_size + 1):
        pos = i * cell
        pygame.draw.line(screen, (32, 32, 42), (pos, 0), (pos, grid_px), 1)
        pygame.draw.line(screen, (32, 32, 42), (0, pos), (grid_px, pos), 1)

    # Vẽ mồi
    if env.food is not None:
        fx, fy = env.food
        pygame.draw.rect(
            screen,
            (230, 60, 60),
            pygame.Rect(fx * cell + 4, fy * cell + 4, cell - 8, cell - 8),
            border_radius=8,
        )

    # Vẽ thân rắn chuyển màu mượt từ đầu (xanh sáng) tới đuôi (xanh đậm)
    snake_len = len(env.snake)
    for idx, (x, y) in enumerate(env.snake):
        ratio = 1.0 - (idx / max(snake_len - 1, 1))
        color = (
            int(30 + 50 * ratio),
            int(120 + 130 * ratio),
            int(180 + 75 * ratio),
        )
        pad = 2 if idx == 0 else 4
        pygame.draw.rect(
            screen,
            color,
            pygame.Rect(x * cell + pad, y * cell + pad, cell - 2 * pad, cell - 2 * pad),
            border_radius=6,
        )

    max_score = env.max_cells - 3
    text = font.render(
        f"Score: {env.score}/{max_score} | Wins: {wins}", True, (240, 240, 240)
    )
    screen.blit(text, (10, 8))
    pygame.display.flip()


def play_ppo(speed: int = config.PLAY_FPS) -> None:
    """Nạp mô hình CNN + PPO đã huấn luyện và chạy trực quan bằng Pygame."""
    device = config.DEVICE
    model = SnakeActorCriticCNN(grid_size=config.GRID_SIZE).to(device)
    if not model.load():
        print(
            f"Không tìm thấy mô hình tại '{config.CHECKPOINT_DIR}/{config.MODEL_FILENAME}'. "
            "Hãy chạy 'python -m ppo_cnn.train_ppo' trước để huấn luyện."
        )
        return

    model.eval()
    env = SnakeGridEnv(grid_size=config.GRID_SIZE)
    obs, mask = env.reset()

    pygame.init()
    win_size = config.GRID_SIZE * config.CELL_SIZE
    screen = pygame.display.set_mode((win_size, win_size))
    pygame.display.set_caption(f"Snake AI - CNN + PPO ({config.GRID_SIZE}x{config.GRID_SIZE})")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", 22)

    games = 0
    wins = 0
    best_score = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return

        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        mask_t = torch.tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)

        with torch.no_grad():
            action_t, _, _, _ = model.get_action_and_value(
                obs_t, mask_t, deterministic=True
            )
        action = int(action_t.item())

        obs, mask, _, done, info = env.step(action)
        _draw_board(screen, font, env, wins)
        clock.tick(speed)

        if done:
            games += 1
            score = info["score"]
            if info["won"]:
                wins += 1
            if score > best_score:
                best_score = score
            print(
                f"Ván {games} | Điểm: {score}/{env.max_cells - 3} | "
                f"Kết quả: {info['reason']} | Phá đảo: {wins} | Kỷ lục: {best_score}"
            )
            obs, mask = env.reset()


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho chế độ xem AI CNN + PPO chơi."""
    parser = argparse.ArgumentParser(
        description="Xem AI CNN + PPO tự chơi Rắn săn mồi trên bàn cờ 10x10."
    )
    parser.add_argument(
        "--speed",
        type=int,
        default=config.PLAY_FPS,
        help="Tốc độ khung hình FPS khi hiển thị.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    play_ppo(speed=args.speed)

