"""Vòng lặp huấn luyện thuật toán PPO (Proximal Policy Optimization) kết hợp mạng CNN."""

import argparse
from collections import deque
import csv
from datetime import datetime
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ppo_cnn import config
from ppo_cnn.env import VectorizedSnakeEnv
from ppo_cnn.model import SnakeActorCriticCNN


class PPOLogger:
    """Ghi log tiến trình huấn luyện PPO sau mỗi đợt cập nhật vào tệp CSV."""

    FIELDNAMES = [
        "timestamp",
        "update",
        "total_games",
        "avg50_score",
        "record",
        "wins",
        "win_rate_50",
        "policy_loss",
        "value_loss",
        "entropy",
    ]

    def __init__(self, log_dir: str = config.LOG_DIR) -> None:
        os.makedirs(log_dir, exist_ok=True)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = os.path.join(log_dir, f"ppo_train_{run_id}.csv")
        self._file = open(self.file_path, mode="w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()
        self._file.flush()

    def log(self, row: dict) -> None:
        """Ghi một dòng thống kê và lưu ngay xuống đĩa."""
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()


def train_ppo(
    new_model: bool = False,
    max_updates: int | None = None,
    num_envs: int = config.NUM_ENVS,
) -> None:
    """Chạy vòng lặp huấn luyện PPO trên nhiều bàn cờ 10x10 song song.

    Args:
        new_model: True để bỏ qua checkpoint cũ và huấn luyện lại từ đầu.
        max_updates: Số đợt cập nhật PPO tối đa (None là chạy liên tục).
        num_envs: Số môi trường chạy song song.
    """
    device = config.DEVICE
    envs = VectorizedSnakeEnv(num_envs=num_envs, grid_size=config.GRID_SIZE)
    model = SnakeActorCriticCNN(grid_size=config.GRID_SIZE).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE, eps=1e-5)

    if new_model:
        print("Bắt đầu huấn luyện mô hình CNN + PPO mới từ đầu (--new).")
    elif model.load():
        print(
            f"Đã nạp mô hình từ '{config.CHECKPOINT_DIR}/{config.MODEL_FILENAME}' "
            "để tiếp tục huấn luyện."
        )
    else:
        print("Chưa tìm thấy checkpoint PPO cũ, bắt đầu huấn luyện mô hình mới.")

    logger = PPOLogger()
    print(
        f"Thiết bị: {device} | Bàn cờ: {config.GRID_SIZE}x{config.GRID_SIZE} | "
        f"Môi trường song song: {num_envs}"
    )
    print(f"Đang ghi log tiến trình PPO tại: {logger.file_path}")

    # Bộ đệm lưu trữ dữ liệu rollout cho 1 đợt cập nhật PPO
    rollout_steps = config.ROLLOUT_STEPS
    batch_size = num_envs * rollout_steps

    obs_buf = torch.zeros(
        (rollout_steps, num_envs, config.IN_CHANNELS, config.GRID_SIZE, config.GRID_SIZE),
        device=device,
    )
    mask_buf = torch.zeros((rollout_steps, num_envs, config.NUM_ACTIONS), dtype=torch.bool, device=device)
    actions_buf = torch.zeros((rollout_steps, num_envs), dtype=torch.long, device=device)
    logprobs_buf = torch.zeros((rollout_steps, num_envs), device=device)
    rewards_buf = torch.zeros((rollout_steps, num_envs), device=device)
    dones_buf = torch.zeros((rollout_steps, num_envs), device=device)
    values_buf = torch.zeros((rollout_steps, num_envs), device=device)

    next_obs_np, next_mask_np = envs.reset()
    next_obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
    next_mask = torch.tensor(next_mask_np, dtype=torch.bool, device=device)
    next_done = torch.zeros(num_envs, device=device)

    recent_scores: deque[int] = deque(maxlen=50)
    recent_wins: deque[int] = deque(maxlen=50)
    total_games = 0
    total_wins = 0
    record = 0
    best_avg50 = 0.0
    update = 0

    try:
        while True:
            update += 1

            # --- GIAI ĐOẠN 1: Thu thập rollout trên các môi trường song song ---
            model.eval()
            for step in range(rollout_steps):
                obs_buf[step] = next_obs
                mask_buf[step] = next_mask
                dones_buf[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = model.get_action_and_value(
                        next_obs, next_mask
                    )

                actions_buf[step] = action
                logprobs_buf[step] = logprob
                values_buf[step] = value

                next_obs_np, next_mask_np, rew_np, done_np, infos = envs.step(
                    action.cpu().numpy()
                )
                rewards_buf[step] = torch.tensor(rew_np, dtype=torch.float32, device=device)
                next_obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
                next_mask = torch.tensor(next_mask_np, dtype=torch.bool, device=device)
                next_done = torch.tensor(done_np, dtype=torch.float32, device=device)

                for info in infos:
                    total_games += 1
                    score = info["score"]
                    won = info["won"]
                    recent_scores.append(score)
                    recent_wins.append(1 if won else 0)
                    if won:
                        total_wins += 1
                    if score > record:
                        record = score

            # --- GIAI ĐOẠN 2: Tính Advantage theo GAE (Generalized Advantage Estimation) ---
            with torch.no_grad():
                _, next_value = model(next_obs)
                advantages = torch.zeros_like(rewards_buf, device=device)
                last_gae = 0.0
                for t in reversed(range(rollout_steps)):
                    if t == rollout_steps - 1:
                        next_non_terminal = 1.0 - next_done
                        next_vals = next_value
                    else:
                        next_non_terminal = 1.0 - dones_buf[t + 1]
                        next_vals = values_buf[t + 1]
                    delta = (
                        rewards_buf[t]
                        + config.GAMMA * next_vals * next_non_terminal
                        - values_buf[t]
                    )
                    last_gae = (
                        delta
                        + config.GAMMA * config.GAE_LAMBDA * next_non_terminal * last_gae
                    )
                    advantages[t] = last_gae
                returns = advantages + values_buf

            # Trải phẳng batch từ (rollout_steps, num_envs, ...) -> (batch_size, ...)
            b_obs = obs_buf.reshape((-1, config.IN_CHANNELS, config.GRID_SIZE, config.GRID_SIZE))
            b_masks = mask_buf.reshape((-1, config.NUM_ACTIONS))
            b_actions = actions_buf.reshape(-1)
            b_logprobs = logprobs_buf.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)

            # --- GIAI ĐOẠN 3: Cập nhật trọng số theo hàm mục tiêu PPO Clipped ---
            model.train()
            indices = np.arange(batch_size)
            last_pg_loss = 0.0
            last_v_loss = 0.0
            last_entropy = 0.0

            for _ in range(config.PPO_EPOCHS):
                np.random.shuffle(indices)
                for start in range(0, batch_size, config.MINI_BATCH_SIZE):
                    mb_idx = indices[start : start + config.MINI_BATCH_SIZE]

                    _, new_logprob, entropy, new_value = model.get_action_and_value(
                        b_obs[mb_idx], b_masks[mb_idx], b_actions[mb_idx]
                    )
                    log_ratio = new_logprob - b_logprobs[mb_idx]
                    ratio = torch.exp(log_ratio)

                    mb_adv = b_advantages[mb_idx]
                    # Chuẩn hóa Advantage trong từng mini-batch để ổn định gradient
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    # Policy Loss có cắt ngưỡng (Clipped Surrogate Objective)
                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(
                        ratio, 1.0 - config.CLIP_EPS, 1.0 + config.CLIP_EPS
                    )
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    # Value Loss (MSE giữa dự đoán Critic và Return thực tế)
                    v_loss = 0.5 * ((new_value - b_returns[mb_idx]) ** 2).mean()

                    entropy_loss = entropy.mean()
                    loss = (
                        pg_loss
                        + config.VALUE_COEF * v_loss
                        - config.ENTROPY_COEF * entropy_loss
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), config.MAX_GRAD_NORM)
                    optimizer.step()

                    last_pg_loss = float(pg_loss.item())
                    last_v_loss = float(v_loss.item())
                    last_entropy = float(entropy_loss.item())

            # --- GIAI ĐOẠN 4: Ghi log và lưu checkpoint tốt nhất ---
            avg50 = sum(recent_scores) / len(recent_scores) if recent_scores else 0.0
            win_rate_50 = (
                (sum(recent_wins) / len(recent_wins) * 100.0) if recent_wins else 0.0
            )

            if len(recent_scores) >= 20 and avg50 > best_avg50:
                best_avg50 = avg50
                saved_path = model.save()
                print(
                    f"Avg50 cao nhất mới ({best_avg50:.2f})! "
                    f"Đã lưu mô hình PPO tại {saved_path}"
                )

            logger.log(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "update": update,
                    "total_games": total_games,
                    "avg50_score": f"{avg50:.2f}",
                    "record": record,
                    "wins": total_wins,
                    "win_rate_50": f"{win_rate_50:.1f}",
                    "policy_loss": f"{last_pg_loss:.4f}",
                    "value_loss": f"{last_v_loss:.4f}",
                    "entropy": f"{last_entropy:.4f}",
                }
            )

            print(
                f"Update {update} | Games: {total_games} | Avg50: {avg50:.2f} | "
                f"Record: {record}/{config.GRID_SIZE * config.GRID_SIZE - 3} | "
                f"Wins: {total_wins} ({win_rate_50:.1f}%) | "
                f"PLoss: {last_pg_loss:.3f} | VLoss: {last_v_loss:.3f} | Ent: {last_entropy:.3f}"
            )

            if max_updates is not None and update >= max_updates:
                print(
                    f"\nĐã hoàn thành {update} đợt cập nhật PPO ({total_games} ván). "
                    f"Avg50 tốt nhất: {best_avg50:.2f} | Kỷ lục: {record} | Phá đảo: {total_wins}"
                )
                break
    except (KeyboardInterrupt, SystemExit):
        print(f"\nĐã dừng huấn luyện PPO. Tệp log đã lưu tại: {logger.file_path}")
    finally:
        logger.close()


def parse_args() -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho chương trình huấn luyện PPO."""
    parser = argparse.ArgumentParser(
        description="Huấn luyện Rắn săn mồi 10x10 bằng CNN + PPO."
    )
    parser.add_argument(
        "--new",
        action="store_true",
        help="Bỏ qua checkpoint cũ và huấn luyện mô hình PPO mới từ đầu.",
    )
    parser.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help="Giới hạn số đợt cập nhật PPO rồi tự dừng.",
    )
    parser.add_argument(
        "--envs",
        type=int,
        default=config.NUM_ENVS,
        help="Số môi trường bàn cờ chạy song song.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_ppo(new_model=args.new, max_updates=args.max_updates, num_envs=args.envs)

