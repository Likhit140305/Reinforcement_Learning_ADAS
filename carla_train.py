"""
carla_train.py — Full DQN Training & Evaluation in CARLA
=========================================================
A single-file entry point that trains a CNN-based DQN agent directly inside
the CARLA simulator, then evaluates the learned policy.

The agent learns from real 84×84 camera frames, obeys traffic rules
(signals, speed limits, stays on road), and navigates junctions.

Usage:
    1. Launch CARLA:   CarlaUE4.exe
    2. Train:          python carla_train.py --mode train --episodes 500
    3. Evaluate:       python carla_train.py --mode eval --model carla_dqn_best.pt --episodes 10
    4. Both:           python carla_train.py --mode both --episodes 500 --eval-episodes 10

Requirements: PyTorch, numpy, matplotlib, carla (see requirements.txt)
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import os
import random
import signal
import sys
import time
from collections import deque
from typing import Optional

import numpy as np

# ─── PyTorch ────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.optim as optim

# ─── Matplotlib (non-interactive for saving plots) ──────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─── Local imports ──────────────────────────────────────────────────────────
from carla_env import CarlaEnvironment, CarlaConnectionError

# ─── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("carla_train")


# =============================================================================
# Hyperparameters
# =============================================================================

ACTIONS = [
    "maintain_speed",     # 0
    "reduce_speed",       # 1
    "emergency_brake",    # 2
    "change_lane_left",   # 3
    "change_lane_right",  # 4
    "turn_left",          # 5
    "turn_right",         # 6
]
N_ACTIONS = len(ACTIONS)
A_IDX = {a: i for i, a in enumerate(ACTIONS)}

# DQN
GAMMA              = 0.99
LEARNING_RATE      = 3e-4
REPLAY_CAPACITY    = 50_000
BATCH_SIZE         = 64
TARGET_SYNC_STEPS  = 500
WARMUP_STEPS       = 500       # random actions before training begins
EPS_START          = 1.0
EPS_MIN            = 0.05
EPS_DECAY          = 0.997     # per-episode decay
GRAD_CLIP          = 10.0
REWARD_SCALE       = 0.1       # scale rewards so loss stays manageable

# Episode
MAX_STEPS_PER_EP   = 2000      # ~100 seconds at 20 Hz
TRAIN_EVERY        = 4         # train every N environment steps

# Checkpointing
MODEL_BEST         = "carla_dqn_best.pt"
MODEL_FINAL        = "carla_dqn_final.pt"
OUTPUT_DIR         = "carla_training_output"

# CARLA config (overrides config.py defaults)
CARLA_CONFIG = {
    "host": "localhost",
    "port": 2000,
    "timeout": 15.0,
    "image_width": 84,
    "image_height": 84,
    "camera_fov": 110,
    "camera_pos": {"x": 2.0, "y": 0.0, "z": 1.4},
    "sync_mode": True,
    "fixed_delta_seconds": 0.05,
    "ego_vehicle_bp": "vehicle.tesla.model3",
    "max_speed_kmh": 50.0,
    "pid_kp": 1.2,
    "pid_ki": 0.0,
    "pid_kd": 0.3,
}


# =============================================================================
# CNN Architecture
# =============================================================================

class DQNNet(nn.Module):
    """
    Conv-based Q-network for 84×84 RGB input.

    Architecture:
        Conv2d(3→32, 3×3) → ReLU → MaxPool2d(2)
        Conv2d(32→64, 3×3) → ReLU → MaxPool2d(2)
        Conv2d(64→64, 3×3) → ReLU
        Flatten → Linear(64*21*21 → 256) → ReLU → Linear(256 → N_ACTIONS)
    """

    def __init__(self, n_actions: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 21 * 21, 256), nn.ReLU(),
            nn.Linear(256, n_actions),
        )

    def forward(self, x):
        return self.head(self.features(x))


# =============================================================================
# Replay Buffer
# =============================================================================

class ReplayBuffer:
    """Circular replay buffer storing frames as uint8 to save memory."""

    def __init__(self, capacity: int = REPLAY_CAPACITY):
        self.capacity = capacity
        self.idx = 0
        self.size = 0
        self.frames      = np.zeros((capacity, 84, 84, 3), dtype=np.uint8)
        self.next_frames = np.zeros((capacity, 84, 84, 3), dtype=np.uint8)
        self.actions     = np.zeros(capacity, dtype=np.int32)
        self.rewards     = np.zeros(capacity, dtype=np.float32)
        self.dones       = np.zeros(capacity, dtype=np.float32)

    def push(self, frame, action_idx, reward, next_frame, done):
        self.frames[self.idx]      = self._to_uint8(frame)
        self.next_frames[self.idx] = self._to_uint8(next_frame)
        self.actions[self.idx]     = int(action_idx)
        self.rewards[self.idx]     = float(reward)
        self.dones[self.idx]       = 1.0 if done else 0.0
        self.idx  = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int = BATCH_SIZE):
        idxs = np.random.randint(0, self.size, size=batch_size)
        f  = self.frames[idxs].astype(np.float32) / 255.0
        nf = self.next_frames[idxs].astype(np.float32) / 255.0
        return f, self.actions[idxs], self.rewards[idxs], nf, self.dones[idxs]

    def __len__(self):
        return self.size

    @staticmethod
    def _to_uint8(frame):
        if frame.dtype == np.uint8:
            return frame
        return np.clip(frame * 255.0, 0, 255).astype(np.uint8)


# =============================================================================
# DQN Agent
# =============================================================================

class DQNAgent:
    """DQN agent with online/target networks, epsilon-greedy, and train_step."""

    def __init__(self, model_path: Optional[str] = None, lr: float = LEARNING_RATE):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("DQN Agent using device: %s", self.device)

        self.online = DQNNet(N_ACTIONS).to(self.device)
        self.target = DQNNet(N_ACTIONS).to(self.device)
        self.sync_target()

        self.optimizer = optim.Adam(self.online.parameters(), lr=lr)
        self.loss_fn   = nn.SmoothL1Loss()  # Huber loss for stability

        if model_path and os.path.isfile(model_path):
            state = torch.load(model_path, map_location=self.device, weights_only=True)
            self.online.load_state_dict(state)
            self.sync_target()
            logger.info("Loaded model from %s", model_path)

        self.epsilon     = EPS_START
        self.train_steps = 0
        self.last_loss   = 0.0

    def act(self, frame: np.ndarray, greedy: bool = False) -> str:
        if not greedy and random.random() < self.epsilon:
            return random.choice(ACTIONS)
        self.online.eval()
        with torch.no_grad():
            t = self._to_tensor(frame)
            q = self.online(t).cpu().numpy()[0]
        return ACTIONS[int(np.argmax(q))]

    def train_step(self, batch: tuple) -> float:
        frames, actions, rewards, next_frames, dones = batch

        frames_t      = self._to_tensor(frames)
        next_frames_t = self._to_tensor(next_frames)
        actions_t     = torch.from_numpy(actions).long().to(self.device)
        rewards_t     = torch.from_numpy(rewards * REWARD_SCALE).float().to(self.device)
        dones_t       = torch.from_numpy(dones).float().to(self.device)

        # Target Q-values
        self.target.eval()
        with torch.no_grad():
            max_q_next = self.target(next_frames_t).max(dim=1).values
            td_target  = rewards_t + GAMMA * max_q_next * (1.0 - dones_t)

        # Current Q-values
        self.online.train()
        q_all   = self.online(frames_t)
        q_taken = q_all.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        loss = self.loss_fn(q_taken, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), GRAD_CLIP)
        self.optimizer.step()

        self.last_loss    = float(loss.item())
        self.train_steps += 1
        return self.last_loss

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(EPS_MIN, self.epsilon * EPS_DECAY)

    def save(self, path: str):
        torch.save(self.online.state_dict(), path)
        logger.info("Model saved → %s", path)

    def _to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        if frame.ndim == 3:
            frame = frame[np.newaxis, ...]
        t = torch.from_numpy(frame).permute(0, 3, 1, 2).float().to(self.device)
        return t


# =============================================================================
# Reward Function
# =============================================================================

def compute_reward(env: CarlaEnvironment, action: str, prev_distance: float,
                   prev_collisions: int) -> tuple[float, bool]:
    """
    Compute step reward and done flag based on CARLA state.

    Returns (reward, done).
    """
    metrics = env.get_evaluation_metrics()
    traffic = env.get_traffic_state()

    new_collision = metrics["collisions"] > prev_collisions
    dist_delta    = metrics["distance"] - prev_distance
    speed_kmh     = traffic["current_speed_kmh"]
    speed_limit   = traffic["speed_limit_kmh"]
    is_off_road   = traffic["is_off_road"]
    stopped_red   = traffic["stopped_for_red"]

    reward = 0.0
    done   = False

    # ── Positive rewards ──
    # Reward for driving forward
    if dist_delta > 0.1:
        reward += 1.0
    elif dist_delta > 0.02:
        reward += 0.3

    # Reward for maintaining reasonable speed
    if 15.0 < speed_kmh < speed_limit:
        reward += 0.5

    # Reward for correctly stopping at red light
    if stopped_red and speed_kmh < 2.0:
        reward += 2.0

    # ── Negative rewards ──
    # Collision — large penalty and end episode
    if new_collision:
        reward -= 50.0
        done = True

    # Off-road penalty
    if is_off_road:
        reward -= 10.0
        done = True  # end episode if off road

    # Speeding penalty
    if speed_kmh > speed_limit + 5.0:
        reward -= 3.0

    # Standstill penalty (but not at red light)
    if speed_kmh < 1.0 and not stopped_red:
        reward -= 0.5

    # Emergency brake when not needed (no red light, no collision)
    if action == "emergency_brake" and not stopped_red and speed_kmh > 5.0:
        reward -= 1.0

    return reward, done


# =============================================================================
# Training Loop
# =============================================================================

def train(agent: DQNAgent, env: CarlaEnvironment, num_episodes: int,
          resume_ep: int = 0) -> dict:
    """
    Full DQN training loop inside CARLA.

    Returns a dict of per-episode metrics for plotting.
    """
    buffer = ReplayBuffer(REPLAY_CAPACITY)
    total_steps = 0
    best_avg_reward = -float("inf")

    history = {
        "episode": [],
        "reward": [],
        "steps": [],
        "collisions": [],
        "distance": [],
        "epsilon": [],
        "loss": [],
        "off_road": [],
    }

    logger.info("=" * 60)
    logger.info("  CARLA DQN TRAINING — %d episodes", num_episodes)
    logger.info("=" * 60)

    for ep in range(resume_ep, resume_ep + num_episodes):
        # Reset environment
        frame = env.reset()
        ep_reward    = 0.0
        ep_loss      = 0.0
        loss_count   = 0
        prev_dist    = 0.0
        prev_coll    = 0

        for step in range(MAX_STEPS_PER_EP):
            # Select action
            action = agent.act(frame, greedy=False)
            action_idx = A_IDX[action]

            # Apply action and tick
            env.apply_action(action)
            env.tick()

            # Get next frame
            next_frame = env.get_frame()

            # Compute reward
            reward, done = compute_reward(env, action, prev_dist, prev_coll)
            ep_reward += reward

            # Update tracking
            metrics = env.get_evaluation_metrics()
            prev_dist = metrics["distance"]
            prev_coll = metrics["collisions"]

            # Store transition
            buffer.push(frame, action_idx, reward, next_frame, done)

            # Train
            total_steps += 1
            if (total_steps > WARMUP_STEPS and
                    len(buffer) >= BATCH_SIZE and
                    total_steps % TRAIN_EVERY == 0):
                batch = buffer.sample(BATCH_SIZE)
                loss = agent.train_step(batch)
                ep_loss += loss
                loss_count += 1

                # Sync target network periodically
                if agent.train_steps % TARGET_SYNC_STEPS == 0:
                    agent.sync_target()
                    logger.info("  [Step %d] Target network synced", total_steps)

            frame = next_frame

            if done:
                break

        # End of episode
        agent.decay_epsilon()
        final_metrics = env.get_evaluation_metrics()
        avg_loss = ep_loss / max(1, loss_count)

        # Record
        history["episode"].append(ep + 1)
        history["reward"].append(ep_reward)
        history["steps"].append(step + 1)
        history["collisions"].append(final_metrics["collisions"])
        history["distance"].append(final_metrics["distance"])
        history["epsilon"].append(agent.epsilon)
        history["loss"].append(avg_loss)
        history["off_road"].append(final_metrics["off_road_ticks"])

        # Logging
        logger.info(
            "EP %4d | reward=%+7.1f | steps=%4d | dist=%6.1fm | "
            "coll=%d | eps=%.3f | loss=%.4f",
            ep + 1, ep_reward, step + 1, final_metrics["distance"],
            final_metrics["collisions"], agent.epsilon, avg_loss
        )

        # Checkpoint: save best model (rolling average over last 20 episodes)
        if len(history["reward"]) >= 20:
            recent_avg = np.mean(history["reward"][-20:])
            if recent_avg > best_avg_reward:
                best_avg_reward = recent_avg
                agent.save(os.path.join(OUTPUT_DIR, MODEL_BEST))
                logger.info("  ★ New best avg reward: %.1f", recent_avg)

        # Save every 50 episodes
        if (ep + 1) % 50 == 0:
            agent.save(os.path.join(OUTPUT_DIR, f"carla_dqn_ep{ep+1}.pt"))

    # Final save
    agent.save(os.path.join(OUTPUT_DIR, MODEL_FINAL))
    return history


# =============================================================================
# Evaluation Loop
# =============================================================================

def evaluate(agent: DQNAgent, env: CarlaEnvironment, num_episodes: int) -> dict:
    """
    Greedy evaluation — no exploration, no training.

    Returns a dict of per-episode metrics.
    """
    history = {
        "episode": [],
        "reward": [],
        "steps": [],
        "collisions": [],
        "distance": [],
        "red_lights_obeyed": [],
        "off_road": [],
    }

    logger.info("=" * 60)
    logger.info("  CARLA DQN EVALUATION — %d episodes (greedy)", num_episodes)
    logger.info("=" * 60)

    for ep in range(num_episodes):
        frame = env.reset()
        ep_reward = 0.0
        prev_dist = 0.0
        prev_coll = 0

        for step in range(MAX_STEPS_PER_EP):
            action = agent.act(frame, greedy=True)

            env.apply_action(action)
            env.tick()

            next_frame = env.get_frame()
            reward, done = compute_reward(env, action, prev_dist, prev_coll)
            ep_reward += reward

            metrics = env.get_evaluation_metrics()
            prev_dist = metrics["distance"]
            prev_coll = metrics["collisions"]

            frame = next_frame

            if done:
                break

        final_metrics = env.get_evaluation_metrics()
        history["episode"].append(ep + 1)
        history["reward"].append(ep_reward)
        history["steps"].append(step + 1)
        history["collisions"].append(final_metrics["collisions"])
        history["distance"].append(final_metrics["distance"])
        history["red_lights_obeyed"].append(final_metrics["red_lights_obeyed"])
        history["off_road"].append(final_metrics["off_road_ticks"])

        logger.info(
            "EVAL EP %2d | reward=%+7.1f | steps=%4d | dist=%6.1fm | "
            "coll=%d | reds_obeyed=%d",
            ep + 1, ep_reward, step + 1, final_metrics["distance"],
            final_metrics["collisions"], final_metrics["red_lights_obeyed"]
        )

    # Summary
    print("\n" + "=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Episodes        : {num_episodes}")
    print(f"  Avg Reward      : {np.mean(history['reward']):.1f}")
    print(f"  Avg Distance    : {np.mean(history['distance']):.1f} m")
    print(f"  Total Collisions: {sum(history['collisions'])}")
    print(f"  Avg Steps       : {np.mean(history['steps']):.0f}")
    print(f"  Red Lights Obeyed: {sum(history['red_lights_obeyed'])}")
    print("=" * 60)

    return history


# =============================================================================
# Plotting
# =============================================================================

def save_training_plots(history: dict):
    """Save training metric plots."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    eps = np.array(history["episode"])

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle("CARLA DQN Training Metrics", fontsize=14)

    # Reward
    axes[0, 0].plot(eps, history["reward"], alpha=0.4, color="blue")
    if len(eps) >= 20:
        smoothed = np.convolve(history["reward"], np.ones(20)/20, mode="valid")
        axes[0, 0].plot(eps[19:], smoothed, color="blue", linewidth=2)
    axes[0, 0].set_title("Episode Reward")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].axhline(0, color="gray", linestyle="--", linewidth=0.5)

    # Distance
    axes[0, 1].plot(eps, history["distance"], color="green")
    axes[0, 1].set_title("Distance Driven (m)")
    axes[0, 1].set_xlabel("Episode")

    # Collisions
    axes[1, 0].bar(eps, history["collisions"], color="red", width=1.0)
    axes[1, 0].set_title("Collisions per Episode")
    axes[1, 0].set_xlabel("Episode")

    # Epsilon
    axes[1, 1].plot(eps, history["epsilon"], color="orange")
    axes[1, 1].set_title("Epsilon (exploration)")
    axes[1, 1].set_xlabel("Episode")

    # Loss
    axes[2, 0].plot(eps, history["loss"], color="purple")
    axes[2, 0].set_title("Avg Training Loss")
    axes[2, 0].set_xlabel("Episode")

    # Steps per episode
    axes[2, 1].plot(eps, history["steps"], color="teal")
    axes[2, 1].set_title("Steps per Episode")
    axes[2, 1].set_xlabel("Episode")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "training_metrics.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Training plots saved → %s", path)


def save_eval_plots(history: dict):
    """Save evaluation metric plots."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    eps = np.array(history["episode"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("CARLA DQN Evaluation", fontsize=14)

    axes[0, 0].bar(eps, history["reward"], color="blue")
    axes[0, 0].set_title("Reward per Episode")

    axes[0, 1].bar(eps, history["distance"], color="green")
    axes[0, 1].set_title("Distance (m)")

    axes[1, 0].bar(eps, history["collisions"], color="red")
    axes[1, 0].set_title("Collisions")

    axes[1, 1].bar(eps, history["red_lights_obeyed"], color="orange")
    axes[1, 1].set_title("Red Lights Obeyed")

    for ax in axes.flat:
        ax.set_xlabel("Episode")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "evaluation_metrics.png")
    plt.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Evaluation plots saved → %s", path)


def save_csv(history: dict, filename: str):
    """Save metrics dict to CSV."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    keys = list(history.keys())
    rows = zip(*[history[k] for k in keys])
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        writer.writerows(rows)
    logger.info("CSV saved → %s", path)


# =============================================================================
# CLI & Main
# =============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="CARLA DQN Training & Evaluation")
    p.add_argument("--mode", choices=["train", "eval", "both"], default="both",
                   help="Run mode (default: both)")
    p.add_argument("--episodes", type=int, default=300,
                   help="Training episodes (default: 300)")
    p.add_argument("--eval-episodes", type=int, default=10,
                   help="Evaluation episodes (default: 10)")
    p.add_argument("--model", type=str, default=None,
                   help="Path to a .pt model file to load (for eval or resume)")
    p.add_argument("--host", type=str, default="localhost",
                   help="CARLA server host")
    p.add_argument("--port", type=int, default=2000,
                   help="CARLA server port")
    p.add_argument("--traffic", type=int, default=40,
                   help="Number of NPC traffic vehicles (default: 40)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Override config with CLI args
    config = dict(CARLA_CONFIG)
    config["host"] = args.host
    config["port"] = args.port

    # Initialise CARLA environment
    env = CarlaEnvironment(config)

    # Graceful shutdown
    running = True

    def signal_handler(sig, frame):
        nonlocal running
        running = False
        logger.info("Shutdown signal received")

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        env.connect()
        logger.info("Connected to CARLA at %s:%d", args.host, args.port)

        # ─── TRAINING ───
        if args.mode in ("train", "both"):
            agent = DQNAgent(model_path=args.model, lr=LEARNING_RATE)
            train_history = train(agent, env, num_episodes=args.episodes)
            save_training_plots(train_history)
            save_csv(train_history, "training_history.csv")

            # Use the best model for evaluation
            best_path = os.path.join(OUTPUT_DIR, MODEL_BEST)
            if os.path.isfile(best_path):
                eval_model_path = best_path
            else:
                eval_model_path = os.path.join(OUTPUT_DIR, MODEL_FINAL)
        else:
            eval_model_path = args.model

        # ─── EVALUATION ───
        if args.mode in ("eval", "both"):
            if eval_model_path is None:
                logger.error("No model specified for evaluation. Use --model <path>")
                sys.exit(1)
            eval_agent = DQNAgent(model_path=eval_model_path)
            eval_agent.epsilon = 0.0  # pure greedy
            eval_history = evaluate(eval_agent, env, num_episodes=args.eval_episodes)
            save_eval_plots(eval_history)
            save_csv(eval_history, "evaluation_history.csv")

    except CarlaConnectionError as exc:
        logger.error(
            "\n%s\n\nMake sure the CARLA server is running:\n"
            "  Windows: CarlaUE4.exe\n"
            "  Linux:   ./CarlaUE4.sh\n", exc
        )
        sys.exit(1)

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")

    finally:
        env.cleanup()
        logger.info("CARLA cleanup complete. Exiting.")


if __name__ == "__main__":
    main()
