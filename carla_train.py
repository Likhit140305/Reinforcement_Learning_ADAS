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
LEARNING_RATE      = 1e-4      # lower LR for stability
REPLAY_CAPACITY    = 50_000
BATCH_SIZE         = 32        # smaller batches train more often
TARGET_SYNC_STEPS  = 300
WARMUP_STEPS       = 1000      # fill buffer well before training
EPS_START          = 1.0
EPS_MIN            = 0.05
EPS_DECAY          = 0.993     # faster decay — reach ~0.10 by ep 300
GRAD_CLIP          = 5.0       # tighter clipping
REWARD_SCALE       = 0.01      # scale down large penalties so loss is stable

# Episode
MAX_STEPS_PER_EP   = 650       # decisions (each = 4 ticks → ~130s at 20Hz)
TRAIN_EVERY        = 2         # train every N decisions
ACTION_REPEAT      = 4         # simulator ticks per RL decision (5 Hz policy)

# Goal
GOAL_DISTANCE_M    = 1000.0    # reach this → success, huge reward
GOAL_REWARD        = 1000.0    # massive reward for reaching goal

# Observation
OBS_DIM            = 13        # size of get_observation_vector()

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
    "max_speed_kmh": 40.0,
    "pid_kp": 0.8,              # re-tuned for smooth tracking
    "pid_ki": 0.02,
    "pid_kd": 0.2,
    "control_smooth_alpha": 0.6,  # EMA smoothing factor
    "action_repeat": ACTION_REPEAT,
    "traffic_count": 0,         # start with NO traffic (curriculum adds it)
}


# =============================================================================
# Hybrid Q-Network: CNN (visual) + MLP (state vector) → combined head
# =============================================================================

class HybridDQNNet(nn.Module):
    """
    Hybrid Q-network combining:
      - Visual branch: CNN on 84×84×3 stacked frames → 256 features
      - State branch:  MLP on 13-dim obs vector → 64 features
      - Combined head: 320 → 128 → N_ACTIONS

    This lets the agent see both WHERE it is (camera) and HOW it is driving
    (lane offset, heading error, speed, yaw rate, etc.).
    """

    def __init__(self, n_actions: int, obs_dim: int = OBS_DIM):
        super().__init__()

        # Visual branch (input: B×3×84×84)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            # 84→42
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            # 42→21
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            # 21×21×64 = 28,224
        )
        self.cnn_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 21 * 21, 256), nn.ReLU(),
            nn.LayerNorm(256),
        )

        # State branch (input: B×obs_dim)
        self.mlp = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.ReLU(),
            nn.Linear(64, 64),     nn.ReLU(),
            nn.LayerNorm(64),
        )

        # Combined head (256 + 64 → 128 → N_ACTIONS)
        self.head = nn.Sequential(
            nn.Linear(256 + 64, 128), nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, img: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        visual  = self.cnn_head(self.cnn(img))   # B×256
        state   = self.mlp(obs)                   # B×64
        combined = torch.cat([visual, state], dim=1)  # B×320
        return self.head(combined)


# =============================================================================
# Observation Normalizer (running mean/std — stabilises MLP input)
# =============================================================================

class ObsNormalizer:
    """
    Online running-mean / running-std normalizer for the obs vector.
    Uses Welford's online algorithm.
    """

    def __init__(self, obs_dim: int = OBS_DIM, clip: float = 5.0):
        self.dim   = obs_dim
        self.clip  = clip
        self.mean  = np.zeros(obs_dim, dtype=np.float64)
        self.var   = np.ones(obs_dim,  dtype=np.float64)
        self.count = 0

    def update(self, obs: np.ndarray):
        self.count += 1
        delta      = obs - self.mean
        self.mean += delta / self.count
        delta2     = obs - self.mean
        self.var   = self.var + (delta * delta2 - self.var) / self.count

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        std = np.sqrt(self.var + 1e-8)
        return np.clip((obs - self.mean) / std, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": self.count}

    def load_state_dict(self, d: dict):
        self.mean  = d["mean"].copy()
        self.var   = d["var"].copy()
        self.count = d["count"]


# =============================================================================
# Frame Processor — encodes motion by blending recent frames
# =============================================================================

class FrameStacker:
    """
    Blends the last N frames into one 3-channel image.
    Channel R = current frame (grayscale), G = previous, B = 2 steps ago.
    This gives the CNN implicit velocity/motion information.
    """

    def __init__(self, n=3):
        self.n = n
        self.history = deque(maxlen=n)

    def reset(self, frame: np.ndarray):
        """Reset with the initial frame."""
        gray = self._to_gray(frame)
        self.history.clear()
        for _ in range(self.n):
            self.history.append(gray)
        return self._stack()

    def step(self, frame: np.ndarray) -> np.ndarray:
        """Add a new frame and return stacked output."""
        gray = self._to_gray(frame)
        self.history.append(gray)
        return self._stack()

    def _to_gray(self, frame: np.ndarray) -> np.ndarray:
        """Convert (H,W,3) float32 to (H,W) float32 grayscale."""
        return 0.299 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.114 * frame[:, :, 2]

    def _stack(self) -> np.ndarray:
        """Stack history into (H,W,3) — latest in R, older in G and B."""
        frames = list(self.history)
        return np.stack(frames, axis=-1).astype(np.float32)


# =============================================================================
# Replay Buffer
# =============================================================================

class ReplayBuffer:
    """Circular replay buffer storing frames (uint8) + obs vectors (float32)."""

    def __init__(self, capacity: int = REPLAY_CAPACITY, obs_dim: int = OBS_DIM):
        self.capacity = capacity
        self.idx      = 0
        self.size     = 0
        self.frames      = np.zeros((capacity, 84, 84, 3), dtype=np.uint8)
        self.next_frames = np.zeros((capacity, 84, 84, 3), dtype=np.uint8)
        self.obs_vecs    = np.zeros((capacity, obs_dim),   dtype=np.float32)
        self.next_obs    = np.zeros((capacity, obs_dim),   dtype=np.float32)
        self.actions     = np.zeros(capacity, dtype=np.int32)
        self.rewards     = np.zeros(capacity, dtype=np.float32)
        self.dones       = np.zeros(capacity, dtype=np.float32)

    def push(self, frame, obs_vec, action_idx, reward, next_frame, next_obs_vec, done):
        self.frames[self.idx]      = self._to_uint8(frame)
        self.next_frames[self.idx] = self._to_uint8(next_frame)
        self.obs_vecs[self.idx]    = obs_vec
        self.next_obs[self.idx]    = next_obs_vec
        self.actions[self.idx]     = int(action_idx)
        self.rewards[self.idx]     = float(reward)
        self.dones[self.idx]       = 1.0 if done else 0.0
        self.idx  = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int = BATCH_SIZE):
        idxs = np.random.randint(0, self.size, size=batch_size)
        f  = self.frames[idxs].astype(np.float32) / 255.0
        nf = self.next_frames[idxs].astype(np.float32) / 255.0
        return (f, self.obs_vecs[idxs], self.actions[idxs],
                self.rewards[idxs], nf, self.next_obs[idxs], self.dones[idxs])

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
    """Hybrid DQN agent: CNN image + MLP obs vector → Q values."""

    def __init__(self, model_path: Optional[str] = None, lr: float = LEARNING_RATE):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("DQN Agent using device: %s", self.device)

        self.online = HybridDQNNet(N_ACTIONS, OBS_DIM).to(self.device)
        self.target = HybridDQNNet(N_ACTIONS, OBS_DIM).to(self.device)
        self.sync_target()

        self.optimizer = optim.Adam(self.online.parameters(), lr=lr,
                                    weight_decay=1e-5)  # slight L2 reg
        self.loss_fn   = nn.SmoothL1Loss()  # Huber — robust to large reward spikes

        if model_path and os.path.isfile(model_path):
            ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and "model" in ckpt:
                self.online.load_state_dict(ckpt["model"])
            else:
                self.online.load_state_dict(ckpt)
            self.sync_target()
            logger.info("Loaded model from %s", model_path)

        self.epsilon     = EPS_START
        self.train_steps = 0
        self.last_loss   = 0.0

    def act(self, frame: np.ndarray, obs_vec: np.ndarray,
            greedy: bool = False) -> str:
        """Select action using epsilon-greedy (or greedy) policy."""
        if not greedy and random.random() < self.epsilon:
            return random.choice(ACTIONS)
        self.online.eval()
        with torch.no_grad():
            img_t = self._img_to_tensor(frame)
            obs_t = self._obs_to_tensor(obs_vec)
            q     = self.online(img_t, obs_t).cpu().numpy()[0]
        return ACTIONS[int(np.argmax(q))]

    def train_step(self, batch: tuple) -> float:
        """One Bellman update step."""
        frames, obs_vecs, actions, rewards, next_frames, next_obs, dones = batch

        img_t      = self._img_to_tensor(frames)
        next_img_t = self._img_to_tensor(next_frames)
        obs_t      = torch.from_numpy(obs_vecs).float().to(self.device)
        next_obs_t = torch.from_numpy(next_obs).float().to(self.device)
        actions_t  = torch.from_numpy(actions).long().to(self.device)
        rewards_t  = torch.from_numpy(rewards * REWARD_SCALE).float().to(self.device)
        dones_t    = torch.from_numpy(dones).float().to(self.device)

        # Double-DQN: online selects action, target evaluates it
        self.target.eval()
        self.online.eval()
        with torch.no_grad():
            # Online net picks best next action
            next_q_online = self.online(next_img_t, next_obs_t)
            next_actions  = next_q_online.argmax(dim=1)
            # Target net evaluates that action
            next_q_target = self.target(next_img_t, next_obs_t)
            max_q_next    = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            td_target     = rewards_t + GAMMA * max_q_next * (1.0 - dones_t)

        # Online net Q for taken actions
        self.online.train()
        q_all   = self.online(img_t, obs_t)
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

    def soft_update_target(self, tau: float = 0.005):
        """Polyak soft update: target = tau*online + (1-tau)*target."""
        for tp, op in zip(self.target.parameters(), self.online.parameters()):
            tp.data.copy_(tau * op.data + (1.0 - tau) * tp.data)

    def decay_epsilon(self):
        self.epsilon = max(EPS_MIN, self.epsilon * EPS_DECAY)

    def save(self, path: str, normalizer: Optional["ObsNormalizer"] = None):
        ckpt = {"model": self.online.state_dict()}
        if normalizer is not None:
            ckpt["normalizer"] = normalizer.state_dict()
        torch.save(ckpt, path)
        logger.info("Model saved → %s", path)

    def _img_to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        if frame.ndim == 3:
            frame = frame[np.newaxis, ...]
        return torch.from_numpy(frame).permute(0, 3, 1, 2).float().to(self.device)

    def _obs_to_tensor(self, obs: np.ndarray) -> torch.Tensor:
        if obs.ndim == 1:
            obs = obs[np.newaxis, ...]
        return torch.from_numpy(obs).float().to(self.device)


# =============================================================================
# Reward Function
# =============================================================================

def compute_reward(env: CarlaEnvironment, action: str, prev_distance: float,
                   prev_collisions: int, prev_action: str,
                   prev_steer: float = 0.0, prev_throttle: float = 0.0,
                   prev_brake: float = 0.0) -> tuple[float, bool, bool]:
    """
    Dense, shaped reward for smooth ADAS driving.

    Philosophy:
      ┌─────────────────────────────────────────────────────────────────┐
      │  GOAL (1000 m)    → +1000  ← dominant signal, agent must aim   │
      │  Terminal failures → large negative, episode ends               │
      │  Per-step         → dense shaping of lane/heading/speed/smooth  │
      │  Violations       → scaled penalties to discourage bad habits   │
      └─────────────────────────────────────────────────────────────────┘

    Returns (reward, done, success).
    """
    metrics    = env.get_evaluation_metrics()
    traffic    = env.get_traffic_state()

    new_collision    = metrics["collisions"] > prev_collisions
    current_distance = traffic["total_distance"]
    dist_delta       = current_distance - prev_distance
    speed_kmh        = traffic["current_speed_kmh"]
    speed_limit      = traffic["speed_limit_kmh"]
    target_speed     = traffic["target_speed_kmh"]
    is_off_road      = traffic["is_off_road"]
    stopped_red      = traffic["stopped_for_red"]
    running_red      = traffic["running_red_light"]
    junction_ahead   = traffic["junction_ahead"]
    dead_end_ahead   = traffic["dead_end_ahead"]
    lane_center_off  = traffic["lane_center_off"]
    heading_error    = traffic["heading_error"]   # deg
    yaw_rate         = traffic["yaw_rate"]        # deg/s
    oscillation      = traffic["steer_oscillation"]
    curr_steer       = traffic["last_steer"]
    curr_throttle    = traffic["last_throttle"]
    curr_brake       = traffic["last_brake"]

    reward  = 0.0
    done    = False
    success = False

    # ══════════════════════════════════════════════════════════════════════
    # 0.  GOAL — dominant terminal reward
    # ══════════════════════════════════════════════════════════════════════
    if current_distance >= GOAL_DISTANCE_M:
        reward += GOAL_REWARD
        done    = True
        success = True
        return reward, done, success

    # ══════════════════════════════════════════════════════════════════════
    # 1.  TERMINAL FAILURES
    # ══════════════════════════════════════════════════════════════════════
    if new_collision:
        reward -= 200.0
        done    = True
        return reward, done, success

    if is_off_road:
        reward -= 100.0
        done    = True
        return reward, done, success

    # Excessive oscillation → unstable episode
    if oscillation >= 12:
        reward -= 30.0
        done    = True
        return reward, done, success

    # ══════════════════════════════════════════════════════════════════════
    # 2.  SPEED REWARD — Gaussian peak at target speed
    # ══════════════════════════════════════════════════════════════════════
    # σ = 8 km/h; max reward = +0.8 when exactly at target
    sigma_spd   = 8.0
    speed_err   = speed_kmh - min(target_speed, speed_limit)
    speed_reward = 0.8 * math.exp(-(speed_err ** 2) / (2 * sigma_spd ** 2))
    reward += speed_reward

    # ══════════════════════════════════════════════════════════════════════
    # 3.  LANE CENTRE REWARD — Gaussian peak at offset = 0
    # ══════════════════════════════════════════════════════════════════════
    # σ = 0.8 m; max reward = +0.6 when centred
    sigma_lane  = 0.8
    lane_reward = 0.6 * math.exp(-(lane_center_off ** 2) / (2 * sigma_lane ** 2))
    reward += lane_reward

    # ══════════════════════════════════════════════════════════════════════
    # 4.  HEADING ALIGNMENT REWARD — cosine of heading error
    # ══════════════════════════════════════════════════════════════════════
    # Max +0.4 when perfectly aligned, 0 at 90°, negative beyond
    heading_rad    = math.radians(abs(heading_error))
    heading_reward = 0.4 * max(0.0, math.cos(heading_rad))
    reward += heading_reward

    # ══════════════════════════════════════════════════════════════════════
    # 5.  FORWARD PROGRESS REWARD
    # ══════════════════════════════════════════════════════════════════════
    if dist_delta > 0.05:
        reward += min(dist_delta * 0.3, 0.5)   # capped at +0.5 per decision

    # ══════════════════════════════════════════════════════════════════════
    # 6.  TRAFFIC LIGHT COMPLIANCE
    # ══════════════════════════════════════════════════════════════════════
    if stopped_red and speed_kmh < 2.0:
        reward += 1.5   # reward clean stop at red
    if running_red:
        reward -= 150.0  # major violation — nearly terminal

    # ══════════════════════════════════════════════════════════════════════
    # 7.  SMOOTHNESS PENALTIES — jerk / oscillation
    # ══════════════════════════════════════════════════════════════════════
    delta_steer    = abs(curr_steer    - prev_steer)
    delta_throttle = abs(curr_throttle - prev_throttle)
    delta_brake    = abs(curr_brake    - prev_brake)

    steer_jerk    = delta_steer    * 3.0   # max ~1.8 for full flip
    throttle_jerk = delta_throttle * 1.5
    brake_jerk    = delta_brake    * 1.5
    reward -= (steer_jerk + throttle_jerk + brake_jerk)

    # Sustained oscillation penalty
    if oscillation >= 6:
        reward -= (oscillation - 5) * 1.5

    # ══════════════════════════════════════════════════════════════════════
    # 8.  TRAFFIC VIOLATIONS
    # ══════════════════════════════════════════════════════════════════════
    # Speeding
    if speed_kmh > speed_limit + 5.0:
        reward -= (speed_kmh - speed_limit - 5.0) * 0.5   # proportional

    # Unnecessary standstill
    if speed_kmh < 1.0 and not stopped_red and not junction_ahead:
        reward -= 3.0

    # ══════════════════════════════════════════════════════════════════════
    # 9.  ERRATIC ACTION PENALTIES
    # ══════════════════════════════════════════════════════════════════════
    # Blind turn
    if action in ("turn_left", "turn_right") and not junction_ahead and not dead_end_ahead:
        reward -= 20.0

    # Unnecessary lane change
    if action in ("change_lane_left", "change_lane_right"):
        reward -= 3.0

    # Zigzag (opposite directional actions back-to-back)
    _DIRECTIONAL = {"change_lane_left", "change_lane_right", "turn_left", "turn_right"}
    if action in _DIRECTIONAL and prev_action in _DIRECTIONAL and action != prev_action:
        reward -= 15.0

    # Unnecessary hard brake
    if action == "emergency_brake" and not stopped_red and speed_kmh > 8.0:
        reward -= 10.0

    return reward, done, success


# =============================================================================
# Training Loop
# =============================================================================

def train(agent: DQNAgent, env: CarlaEnvironment, num_episodes: int,
          resume_ep: int = 0) -> dict:
    """
    Full DQN training loop inside CARLA.

    5-Phase curriculum:
      Phase 1 (ep   0– 50): straight lane only,  0 NPC — learn basics
      Phase 2 (ep  50–150): add curves,          3 NPC — stay in lane
      Phase 3 (ep 150–250): add traffic lights,  5 NPC — obey signals
      Phase 4 (ep 250–400): add lead vehicles,  10 NPC — safe following
      Phase 5 (ep 400+   ): full urban,         15 NPC — complete policy

    Returns a dict of per-episode metrics for plotting.
    """
    buffer     = ReplayBuffer(REPLAY_CAPACITY)
    stacker    = FrameStacker(n=3)
    normalizer = ObsNormalizer(OBS_DIM)
    total_steps     = 0
    best_avg_reward = -float("inf")

    history = {
        "episode":      [],
        "reward":       [],
        "steps":        [],
        "collisions":   [],
        "distance":     [],
        "epsilon":      [],
        "loss":         [],
        "off_road":     [],
        "success":      [],
        "success_rate": [],
    }

    # ── 5-Phase curriculum table ──────────────────────────────────────────
    CURRICULUM = [
        (50,  0,  "Phase 1: straight lane  — 0 NPC"),
        (150, 3,  "Phase 2: curves         — 3 NPC"),
        (250, 5,  "Phase 3: traffic lights — 5 NPC"),
        (400, 10, "Phase 4: lead vehicles  — 10 NPC"),
        (999999, 15, "Phase 5: full urban  — 15 NPC"),
    ]

    logger.info("=" * 60)
    logger.info("  CARLA DQN TRAINING — %d episodes", num_episodes)
    logger.info("  GOAL: reach %.0fm → +%.0f reward", GOAL_DISTANCE_M, GOAL_REWARD)
    logger.info("  Action repeat: %d ticks/decision (policy @ ~%d Hz)",
                ACTION_REPEAT, int(1.0 / (0.05 * ACTION_REPEAT)))
    logger.info("=" * 60)

    current_phase = ""
    for ep in range(resume_ep, resume_ep + num_episodes):

        # ── Curriculum phase selection ──
        ep_rel = ep - resume_ep
        for thresh, npc, label in CURRICULUM:
            if ep_rel < thresh:
                if label != current_phase:
                    current_phase = label
                    logger.info("  ▶  Entering %s (ep %d)", label, ep + 1)
                env.set_traffic_count(npc)
                break

        # ── Reset ──
        raw_frame = env.reset()
        frame     = stacker.reset(raw_frame)
        obs_vec   = normalizer.normalize(env.get_observation_vector())

        ep_reward   = 0.0
        ep_loss     = 0.0
        loss_count  = 0
        prev_dist   = 0.0
        prev_coll   = 0
        prev_action = "maintain_speed"
        prev_steer  = prev_throttle = prev_brake = 0.0
        ep_success  = False

        for step in range(MAX_STEPS_PER_EP):
            # ── Act ──
            action     = agent.act(frame, obs_vec, greedy=False)
            action_idx = A_IDX[action]

            # ── Action repeat: one RL decision drives N simulator ticks ──
            env.apply_action_repeat(action)

            # ── Observe after repeat ──
            raw_next   = env.get_frame()
            next_frame = stacker.step(raw_next)
            raw_obs    = env.get_observation_vector()
            normalizer.update(raw_obs)
            next_obs   = normalizer.normalize(raw_obs)

            # ── Reward ──
            reward, done, success = compute_reward(
                env, action, prev_dist, prev_coll, prev_action,
                prev_steer, prev_throttle, prev_brake)
            ep_reward += reward
            if success:
                ep_success = True

            # ── Update prev state ──
            traffic       = env.get_traffic_state()
            metrics       = env.get_evaluation_metrics()
            prev_dist     = metrics["distance"]
            prev_coll     = metrics["collisions"]
            prev_steer    = traffic["last_steer"]
            prev_throttle = traffic["last_throttle"]
            prev_brake    = traffic["last_brake"]

            # ── Store transition ──
            buffer.push(frame, obs_vec, action_idx, reward,
                        next_frame, next_obs, done)

            # ── Train ──
            total_steps += 1
            if (total_steps > WARMUP_STEPS and
                    len(buffer) >= BATCH_SIZE and
                    total_steps % TRAIN_EVERY == 0):
                batch = buffer.sample(BATCH_SIZE)
                loss  = agent.train_step(batch)
                ep_loss    += loss
                loss_count += 1
                # Soft target update every step (more stable than hard sync)
                agent.soft_update_target(tau=0.005)

            frame   = next_frame
            obs_vec = next_obs
            prev_action = action

            if done:
                break

        # ── End of episode ──
        agent.decay_epsilon()
        final_metrics = env.get_evaluation_metrics()
        avg_loss      = ep_loss / max(1, loss_count)

        history["success"].append(1 if ep_success else 0)
        recent_sr = np.mean(history["success"][-20:]) * 100.0

        history["episode"].append(ep + 1)
        history["reward"].append(ep_reward)
        history["steps"].append(step + 1)
        history["collisions"].append(final_metrics["collisions"])
        history["distance"].append(final_metrics["distance"])
        history["epsilon"].append(agent.epsilon)
        history["loss"].append(avg_loss)
        history["off_road"].append(final_metrics["off_road_ticks"])
        history["success_rate"].append(recent_sr)

        status = "✓ GOAL" if ep_success else "✗ FAIL"
        logger.info(
            "EP %4d [%s] | R=%+8.1f | dist=%6.1fm | "
            "coll=%d | eps=%.3f | loss=%.4f | SR=%.0f%%",
            ep + 1, status, ep_reward, final_metrics["distance"],
            final_metrics["collisions"], agent.epsilon, avg_loss, recent_sr
        )

        if len(history["success"]) >= 20:
            recent_avg = np.mean(history["reward"][-20:])
            if recent_avg > best_avg_reward:
                best_avg_reward = recent_avg
                agent.save(os.path.join(OUTPUT_DIR, MODEL_BEST), normalizer)
                logger.info("  ★ Best: avg_R=%.1f  SR=%.0f%%",
                            recent_avg, recent_sr)

        if (ep + 1) % 50 == 0:
            ckpt_path = os.path.join(OUTPUT_DIR, f"carla_dqn_ep{ep+1}.pt")
            agent.save(ckpt_path, normalizer)
            logger.info("  [Ckpt] ep%d saved | SR=%.0f%%", ep + 1, recent_sr)

    agent.save(os.path.join(OUTPUT_DIR, MODEL_FINAL), normalizer)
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
        "episode":           [],
        "reward":            [],
        "steps":             [],
        "collisions":        [],
        "distance":          [],
        "red_lights_obeyed": [],
        "red_violations":    [],
        "off_road":          [],
        "success":           [],
    }

    logger.info("=" * 60)
    logger.info("  CARLA DQN EVALUATION — %d episodes (greedy)", num_episodes)
    logger.info("  GOAL: reach %.0fm without collision or off-road", GOAL_DISTANCE_M)
    logger.info("=" * 60)

    stacker    = FrameStacker(n=3)
    normalizer = ObsNormalizer(OBS_DIM)
    env.set_traffic_count(15)  # full traffic for evaluation

    # Load normalizer stats if saved alongside model
    model_path = getattr(agent, "_loaded_model_path", None)
    if model_path and os.path.isfile(model_path):
        try:
            ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict) and "normalizer" in ckpt:
                normalizer.load_state_dict(ckpt["normalizer"])
                logger.info("Loaded normalizer stats from checkpoint")
        except Exception:
            pass

    for ep in range(num_episodes):
        raw_frame = env.reset()
        frame     = stacker.reset(raw_frame)
        obs_vec   = normalizer.normalize(env.get_observation_vector())
        ep_reward     = 0.0
        prev_dist     = 0.0
        prev_coll     = 0
        prev_action   = "maintain_speed"
        prev_steer    = prev_throttle = prev_brake = 0.0
        ep_success    = False

        for step in range(MAX_STEPS_PER_EP):
            action = agent.act(frame, obs_vec, greedy=True)

            env.apply_action_repeat(action)

            raw_next   = env.get_frame()
            next_frame = stacker.step(raw_next)
            raw_obs    = env.get_observation_vector()
            next_obs   = normalizer.normalize(raw_obs)

            reward, done, success = compute_reward(
                env, action, prev_dist, prev_coll, prev_action,
                prev_steer, prev_throttle, prev_brake)
            ep_reward += reward
            if success:
                ep_success = True

            traffic       = env.get_traffic_state()
            metrics       = env.get_evaluation_metrics()
            prev_dist     = metrics["distance"]
            prev_coll     = metrics["collisions"]
            prev_steer    = traffic["last_steer"]
            prev_throttle = traffic["last_throttle"]
            prev_brake    = traffic["last_brake"]

            frame   = next_frame
            obs_vec = next_obs
            prev_action = action

            if done:
                break

        final_metrics = env.get_evaluation_metrics()
        status = "✓ GOAL" if ep_success else "✗ FAIL"
        history["episode"].append(ep + 1)
        history["reward"].append(ep_reward)
        history["steps"].append(step + 1)
        history["collisions"].append(final_metrics["collisions"])
        history["distance"].append(final_metrics["distance"])
        history["red_lights_obeyed"].append(final_metrics["red_lights_obeyed"])
        history["red_violations"].append(final_metrics["red_light_violations"])
        history["off_road"].append(final_metrics["off_road_ticks"])
        history["success"].append(1 if ep_success else 0)

        logger.info(
            "EVAL EP %2d [%s] | reward=%+8.1f | dist=%6.1fm | "
            "coll=%d | rl_viol=%d | reds_ok=%d",
            ep + 1, status, ep_reward, final_metrics["distance"],
            final_metrics["collisions"], final_metrics["red_light_violations"],
            final_metrics["red_lights_obeyed"]
        )

    # Summary
    success_rate = np.mean(history["success"]) * 100.0
    print("\n" + "=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Episodes         : {num_episodes}")
    print(f"  SUCCESS RATE     : {success_rate:.1f}%  "
          f"({sum(history['success'])}/{num_episodes} reached {GOAL_DISTANCE_M:.0f}m)")
    print(f"  Avg Reward       : {np.mean(history['reward']):.1f}")
    print(f"  Avg Distance     : {np.mean(history['distance']):.1f} m")
    print(f"  Total Collisions : {sum(history['collisions'])}")
    print(f"  Red Light Viols  : {sum(history['red_violations'])}")
    print(f"  Red Lights Obeyed: {sum(history['red_lights_obeyed'])}")
    print(f"  Avg Steps        : {np.mean(history['steps']):.0f}")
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
    axes[0, 0].axhline(GOAL_REWARD, color="gold", linestyle="--",
                       linewidth=1, label=f"Goal (+{GOAL_REWARD:.0f})")
    axes[0, 0].set_title("Episode Reward")
    axes[0, 0].set_xlabel("Episode")
    axes[0, 0].legend(fontsize=8)

    # Success Rate
    if history["success_rate"]:
        axes[0, 1].plot(eps, history["success_rate"], color="limegreen", linewidth=2)
        axes[0, 1].axhline(100, color="gray", linestyle="--", linewidth=0.5)
        axes[0, 1].set_ylim(0, 105)
        axes[0, 1].set_title("Rolling Success Rate (%) — last 20 ep")
        axes[0, 1].set_xlabel("Episode")
        axes[0, 1].set_ylabel("%")

    # Collisions
    axes[1, 0].bar(eps, history["collisions"], color="red", width=1.0)
    axes[1, 0].set_title("Collisions per Episode")
    axes[1, 0].set_xlabel("Episode")

    # Distance
    axes[1, 1].plot(eps, history["distance"], color="green")
    axes[1, 1].axhline(GOAL_DISTANCE_M, color="gold", linestyle="--",
                       linewidth=1, label=f"Goal ({GOAL_DISTANCE_M:.0f}m)")
    axes[1, 1].set_title("Distance Driven (m)")
    axes[1, 1].set_xlabel("Episode")
    axes[1, 1].legend(fontsize=8)

    # Loss
    axes[2, 0].plot(eps, history["loss"], color="purple")
    axes[2, 0].set_title("Avg Training Loss")
    axes[2, 0].set_xlabel("Episode")

    # Epsilon
    axes[2, 1].plot(eps, history["epsilon"], color="orange")
    axes[2, 1].set_title("Epsilon (exploration rate)")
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

    axes[0, 0].bar(eps, history["success"],
                   color=["limegreen" if s else "salmon" for s in history["success"]])
    axes[0, 0].set_title(f"Goal Reached (green=success)  Rate={np.mean(history['success'])*100:.1f}%")
    axes[0, 0].set_yticks([0, 1])

    axes[0, 1].bar(eps, history["distance"], color="green")
    axes[0, 1].axhline(GOAL_DISTANCE_M, color="gold", linestyle="--", linewidth=1.5)
    axes[0, 1].set_title(f"Distance (m)  — goal line={GOAL_DISTANCE_M:.0f}m")

    axes[1, 0].bar(eps, history["collisions"], color="red")
    axes[1, 0].set_title("Collisions per Episode")

    axes[1, 1].bar(eps, history["red_violations"], color="orange", label="violations")
    axes[1, 1].bar(eps, history["red_lights_obeyed"], color="steelblue",
                   bottom=history["red_violations"], label="obeyed")
    axes[1, 1].set_title("Traffic Light: Violations vs Obeyed")
    axes[1, 1].legend(fontsize=8)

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
    p.add_argument("--traffic", type=int, default=15,
                   help="Max NPC traffic vehicles (default: 15, curriculum ramps up)")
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
