"""
adas_rl_gui.py — ADAS RL Training & Demonstration GUI
======================================================
INTEGRATION CONCEPT:
  CARLA (carla_visual_main.py) = realistic evaluation environment
    - photorealistic, physics-accurate, ≥50ms/step
    - RL agent + safety-shielded PathPlanner

  This GUI = interpretable training + demonstration environment
    - Q-table on discrete states, <1ms/step
    - Ego-centric 3-lane road, traffic vehicles, collision detection
    - Live learning curve, Q-value display

Run:
    pip install pygame matplotlib numpy
    python adas_rl_gui.py [--episodes 200] [--eval]
"""

from __future__ import annotations
import argparse, csv, os, random, sys, time
from collections import defaultdict, deque, Counter
from typing import Optional

import numpy as np
import pygame
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import cv2 as _cv2
    _CV2_AVAIL = True
except ImportError:
    _cv2 = None
    _CV2_AVAIL = False

# PyTorch is imported lazily inside DQNAgent to keep the file runnable
# without it when using the default Q-table backend.
_TORCH_AVAIL: bool = False
try:
    import torch as _torch
    import torch.nn as _nn
    import torch.optim as _optim
    _TORCH_AVAIL = True
    _DEVICE = _torch.device("cuda" if _torch.cuda.is_available() else "cpu")
except ImportError:
    _torch = _nn = _optim = None
    _DEVICE = None

# RTOS modules
from rtos_shared_state import RTOSSharedState
from os_scheduler import RTOSScheduler
from rtos_tasks import build_task_set
from rtos_metrics import RTOSMetricsTracker
from config import SYSTEM_CONFIG
_RC = SYSTEM_CONFIG.get('rtos', {})

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
W, H         = 960, 680
FPS          = 60
ROAD_X0      = 200
ROAD_X1      = 760
LANE_W       = (ROAD_X1 - ROAD_X0) // 3          # 187 px
LANE_CX      = [ROAD_X0 + LANE_W*i + LANE_W//2 for i in range(3)]
EGO_Y        = H - 140
CAR_W, CAR_H = 44, 76
TFC_W, TFC_H = 44, 66
TRAFFIC_SPD  = 3          # px/frame (relative, towards ego)
SPAWN_EVERY  = 60         # was 25 — less frequent spawning reduces density
MAX_TRAFFIC  = 8          # was 20 — fewer simultaneous NPC vehicles

# Q-learning
ALPHA                    = 0.15
GAMMA                    = 0.95
EPS_START                = 1.0
EPS_MIN                  = 0.05
EPS_DECAY                = 0.9995
NUM_TRAIN_EP             = 20000
CHECKPOINT_WINDOW        = 1000   # rolling window for collision-rate check
EARLY_STOP_COLLISION_THR = 0.80   # rollback if collision rate exceeds this
CHECKPOINT_PATH          = "q_table_best.npy"
MAX_STEPS     = 800

ACTIONS = ["maintain_speed", "accelerate", "brake",
           "change_lane_left", "change_lane_right",
           "turn_left", "turn_right"]
A_IDX   = {a: i for i, a in enumerate(ACTIONS)}

# ── CNN / DQN hyper-parameters ────────────────────────────────────────────────
REPLAY_CAPACITY    = 10_000   # transitions stored in replay buffer
BATCH_SIZE         = 32       # mini-batch size per training step
TARGET_SYNC_STEPS  = 200      # steps between target-network syncs
CNN_WARMUP_STEPS   = 1_000    # random actions before training starts
CNN_EPS_DECAY      = 0.993    # faster ε-decay for CNN (reach ~0.03 by ep 500)
CNN_REWARD_SCALE   = 0.01     # scale rewards so loss stays in single digits
CNN_GRAD_CLIP      = 0.5      # tight clipping — prevents policy collapse
CNN_FRAME_H        = 84       # input frame height
CNN_FRAME_W        = 84       # input frame width
CNN_MODEL_BEST     = "cnn_model_best.pt"
CNN_MODEL_FINAL    = "cnn_model_final.pt"
# LR scheduling
CNN_LR_WARMUP_RATIO = 0.05    # first 5% of optimizer steps = linear warmup
CNN_LR_MIN_RATIO    = 0.01    # cosine decays to 1% of base LR at end
# Early stopping / rollback
CNN_EARLY_STOP_WINDOW = 1_000 # rolling window (episodes) for collision rate
CNN_EARLY_STOP_THR    = 0.80  # rollback if collision rate exceeds this

# Colours
BG     = (18,  22,  35)
ROAD   = (45,  48,  60)
LANE_L = (210, 210,  70)
EGO_C  = (60,  180, 255)
TFC_C  = (240,  60,  60)
PANEL  = (28,  32,  48)
WHITE  = (230, 230, 230)
GREY   = (120, 120, 140)
GREEN  = (70,  220, 100)
RED    = (250,  70,  70)
YELLOW = (255, 210,  50)
PURPLE = (180,  80, 255)
CYAN   = (60,  230, 220)

# ─────────────────────────────────────────────────────────────────────────────
# State encoding  →  (speed_bucket, distance_to_front_bucket, lane_offset_bucket)
# ─────────────────────────────────────────────────────────────────────────────
def _speed_bucket(spd: float) -> int:
    if spd < 30: return 0
    if spd < 60: return 1
    if spd < 90: return 2
    return 3

def _dist_bucket(d: float) -> int:
    if d > 200: return 0
    if d > 120: return 1
    if d > 70:  return 2
    if d > 30:  return 3
    return 4  # Very close

def _offset_bucket(offset: float) -> int:
    if offset < -40: return 0
    if offset < -10: return 1
    if offset <= 10: return 2
    if offset <= 40: return 3
    return 4

def _rel_speed_bucket(rs: float) -> int:
    if rs <= -15: return 0 # ego is much slower
    if rs <= 0:   return 1 # ego is slightly slower or same
    if rs <= 15:  return 2 # ego is slightly faster
    return 3               # ego is much faster

def encode_state_v2(ego_spd: float, traffic: list[dict], ego_x: float, lane_center_x: float, target_offset: float) -> tuple:
    front_dist = 9999.0
    front_spd = 40.0
    left_free = 1
    right_free = 1

    for t in traffic:
        dx = t["x"] - ego_x
        dy = t["y"] - EGO_Y       # +ve is behind ego, -ve is ahead
        
        # Check directly ahead
        if abs(dx) < CAR_W * 1.5:
            if -TFC_H < dy < 0:
                front_dist = 0
                front_spd = t.get("spd", 40.0)
            elif dy < 0 and abs(dy) < front_dist:
                front_dist = abs(dy)
                front_spd = t.get("spd", 40.0)
                
        # Check left/right lanes
        if abs(dy) < 150:
            if -LANE_W * 1.5 < dx < -LANE_W * 0.5:
                left_free = 0
            elif LANE_W * 0.5 < dx < LANE_W * 1.5:
                right_free = 0

    if target_offset <= -LANE_W:
        left_free = 0
    if target_offset >= LANE_W:
        right_free = 0

    offset = ego_x - lane_center_x
    rel_speed = ego_spd - front_spd
    return (
        _speed_bucket(ego_spd),
        _dist_bucket(front_dist),
        _offset_bucket(offset),
        _rel_speed_bucket(rel_speed),
        left_free,
        right_free
    )


def _perc_delay_bucket(d: float) -> int:
    """0=fresh<30ms  1=stale30-100ms  2=very-stale>100ms"""
    if d < 30:  return 0
    if d < 100: return 1
    return 2


def _ctrl_lag_bucket(l: float) -> int:
    """0=timely<25ms  1=delayed25-50ms  2=critical>50ms"""
    if l < 25: return 0
    if l < 50: return 1
    return 2


def encode_state_rtos(ego_spd: float, traffic: list[dict], ego_x: float, lane_center_x: float,
                      rtos: RTOSSharedState) -> tuple:
    """
    State: 3 base fields + 3 RTOS timing fields.
    Extra fields:
      perception_delay_bucket  — freshness of scene data
      control_lag_bucket       — gap since last actuator command
      deadline_miss_flag       — 0 or 1
    RL cannot change these; they are set by the scheduler.
    """
    base = encode_state_v2(ego_spd, traffic, ego_x, lane_center_x, 0.0)
    snap = rtos.snapshot()
    return base + (
        _perc_delay_bucket(snap['perception_delay_ms']),
        _ctrl_lag_bucket(snap['time_since_control_ms']),
        int(snap['deadline_miss_flag']),
    )

# ─────────────────────────────────────────────────────────────────────────────
# Q-Agent
# ─────────────────────────────────────────────────────────────────────────────
class QAgent:
    def __init__(self):
        # Small random initialisation breaks symmetry and helps early exploration
        self.q        : dict = defaultdict(lambda: np.random.uniform(-0.1, 0.1, len(ACTIONS)).astype(np.float32))
        self.epsilon  : float = EPS_START
        self.episode  : int   = 0
        self.ep_rewards: list[float] = []
        self.ep_collisions: list[int] = []
        self.ep_success: list[int] = []
        self.ep_distances: list[float] = []

        # Comprehensive metrics
        self.ep_ttc_avg: list[float] = []
        self.ep_ttc_min: list[float] = []
        self.ep_lane_dev: list[float] = []
        self.ep_avg_speed: list[float] = []
        self.action_logs: list[dict] = []
        self.last_ep_steps: list[dict] = []  # For step-level analysis

    def act(self, state: tuple, greedy: bool = False) -> str:
        if not greedy and random.random() < self.epsilon:
            return random.choice(ACTIONS)
        return ACTIONS[int(np.argmax(self.q[state]))]

    def update(self, s, a: str, r: float, s2, done: bool):
        ai  = A_IDX[a]
        mx  = 0.0 if done else float(np.max(self.q[s2]))
        td  = r + GAMMA * mx - self.q[s][ai]
        self.q[s][ai] += ALPHA * td
        # Clamp Q-values to prevent extreme divergence (but allow for terminal rewards)
        self.q[s][ai] = float(np.clip(self.q[s][ai], -1000.0, 1000.0))

    def decay(self):
        self.epsilon = max(EPS_MIN, self.epsilon * EPS_DECAY)

    def q_vals(self, state: tuple) -> np.ndarray:
        return self.q[state].copy()

# ─────────────────────────────────────────────────────────────────────────────
# Visual RL — frame capture, replay buffer, DQN agent
# ─────────────────────────────────────────────────────────────────────────────
def capture_frame(surf: "pygame.Surface") -> np.ndarray:
    """
    Capture an 84x84x3 RGB frame from a Pygame surface, mimicking the
    camera feed the CNN agent will see in CARLA.

    Pipeline:
      1. pygame.surfarray.array3d(surf)   →  (W, H, 3) uint8
      2. transpose to                     →  (H, W, 3) uint8
      3. crop to road area                →  (H, ROAD_X1-ROAD_X0, 3)
      4. cv2.resize INTER_AREA            →  (84, 84, 3)
      5. /255.0                            →  float32 in [0, 1]
    """
    arr = pygame.surfarray.array3d(surf).transpose(1, 0, 2)  # (H, W, 3)
    h_full, w_full = arr.shape[:2]
    x0 = max(0, min(ROAD_X0, w_full))
    x1 = max(x0 + 1, min(ROAD_X1, w_full))
    crop = arr[:, x0:x1, :]

    if _CV2_AVAIL:
        small = _cv2.resize(crop, (CNN_FRAME_W, CNN_FRAME_H),
                            interpolation=_cv2.INTER_AREA)
    else:
        # Fallback: nearest-neighbour stride sampling (no cv2 dependency)
        ys = np.linspace(0, crop.shape[0] - 1, CNN_FRAME_H).astype(np.int32)
        xs = np.linspace(0, crop.shape[1] - 1, CNN_FRAME_W).astype(np.int32)
        small = crop[ys][:, xs]

    return (small.astype(np.float32) / 255.0)


class ReplayBuffer:
    """
    Circular replay buffer for DQN training.

    Frames are stored as uint8 (0-255) to keep memory low (~21 KB per frame
    instead of 84 KB for float32). They are converted to float32 in [0,1]
    only at sample() time, so the network always sees normalised input.
    """

    def __init__(self, capacity: int = REPLAY_CAPACITY,
                 frame_h: int = CNN_FRAME_H, frame_w: int = CNN_FRAME_W):
        self.capacity = capacity
        self.frame_h  = frame_h
        self.frame_w  = frame_w
        self.idx      = 0
        self.size     = 0
        # Pre-allocated arrays for efficiency
        self.frames      = np.zeros((capacity, frame_h, frame_w, 3), dtype=np.uint8)
        self.next_frames = np.zeros((capacity, frame_h, frame_w, 3), dtype=np.uint8)
        self.actions     = np.zeros(capacity, dtype=np.int32)
        self.rewards     = np.zeros(capacity, dtype=np.float32)
        self.dones       = np.zeros(capacity, dtype=np.float32)

    def push(self, frame: np.ndarray, action_idx: int, reward: float,
             next_frame: np.ndarray, done: bool) -> None:
        """Store one transition. Frames may be float32 [0,1] or uint8 [0,255]."""
        self.frames[self.idx]      = self._to_uint8(frame)
        self.next_frames[self.idx] = self._to_uint8(next_frame)
        self.actions[self.idx]     = int(action_idx)
        self.rewards[self.idx]     = float(reward)
        self.dones[self.idx]       = 1.0 if done else 0.0
        self.idx  = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int = BATCH_SIZE) -> tuple:
        """
        Sample a uniform random batch.
        Returns (frames, actions, rewards, next_frames, dones) where frames
        are float32 in [0,1] of shape (B, H, W, 3).
        """
        n = min(self.size, self.capacity)
        idxs = np.random.randint(0, n, size=batch_size)
        f  = self.frames[idxs].astype(np.float32) / 255.0
        nf = self.next_frames[idxs].astype(np.float32) / 255.0
        return f, self.actions[idxs], self.rewards[idxs], nf, self.dones[idxs]

    def clear(self) -> None:
        """Flush all stored transitions (used at curriculum stage transitions)."""
        self.idx  = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    @staticmethod
    def _to_uint8(frame: np.ndarray) -> np.ndarray:
        if frame.dtype == np.uint8:
            return frame
        return np.clip(frame * 255.0, 0, 255).astype(np.uint8)


class _DQNNet(_nn.Module if _nn is not None else object):
    """
    PyTorch CNN for DQN Q-value approximation.

    Architecture:
        Input (3, 84, 84)   ← PyTorch channel-first
        → Conv2d(32, 3×3, relu, pad=1) → MaxPool2d(2)
        → Conv2d(64, 3×3, relu, pad=1) → MaxPool2d(2)
        → Conv2d(64, 3×3, relu, pad=1)
        → Flatten → Linear(128, relu)
        → Linear(5)          ← Q-values (argmax = greedy action)
    """
    def __init__(self, n_actions: int):
        super().__init__()
        self.features = _nn.Sequential(
            _nn.Conv2d(3, 32, 3, padding=1), _nn.ReLU(), _nn.MaxPool2d(2),
            _nn.Conv2d(32, 64, 3, padding=1), _nn.ReLU(), _nn.MaxPool2d(2),
            _nn.Conv2d(64, 64, 3, padding=1), _nn.ReLU(),
        )
        # Compute flat size: 64 channels × (84/4)^2 = 64 × 21 × 21 = 28224
        self.head = _nn.Sequential(
            _nn.Flatten(),
            _nn.Linear(64 * 21 * 21, 128), _nn.ReLU(),
            _nn.Linear(128, n_actions),
        )

    def forward(self, x):
        return self.head(self.features(x))


class DQNAgent:
    """
    Deep Q-Network agent that perceives the environment as raw 84×84 RGB
    pixels (the same view a camera would give in CARLA).

    Uses PyTorch with automatic GPU acceleration (CUDA) on Windows.

    Two networks are maintained:
      - online : updated every train_step()
      - target : synced from online every TARGET_SYNC_STEPS (Bellman target stability)

    The agent exposes the same metric attributes as QAgent so that the
    existing save_plots() / save_csv() routines work unchanged.
    """

    def __init__(self, model_path: Optional[str] = None,
                 learning_rate: float = 1e-4):
        if not _TORCH_AVAIL:
            raise RuntimeError(
                "PyTorch is required for DQNAgent. "
                "Install with: pip install torch torchvision --index-url "
                "https://download.pytorch.org/whl/cu121"
            )
        self.device = _DEVICE
        print(f"[ADAS-RL/DQN] Using device: {self.device}")

        self.online = _DQNNet(len(ACTIONS)).to(self.device)
        self.target = _DQNNet(len(ACTIONS)).to(self.device)
        self.sync_target()

        self.optimizer = _optim.Adam(self.online.parameters(), lr=learning_rate)
        self.loss_fn   = _nn.MSELoss()

        if model_path is not None and os.path.isfile(model_path):
            try:
                state = _torch.load(model_path, map_location=self.device,
                                    weights_only=True)
                self.online.load_state_dict(state)
                self.sync_target()
                print(f"[ADAS-RL/DQN] Loaded weights from '{model_path}'")
            except Exception as exc:
                print(f"[ADAS-RL/DQN] Could not load '{model_path}': {exc}")

        # Exploration / training book-keeping
        self.epsilon       : float = EPS_START
        self.episode       : int   = 0
        self.train_steps   : int   = 0
        self.last_q_vals   : np.ndarray = np.zeros(len(ACTIONS), dtype=np.float32)
        self.last_loss     : float = 0.0
        self.scheduler     = None   # set via set_lr_scheduler()

        # Per-episode metrics — mirror QAgent for plot/CSV compatibility
        self.ep_rewards    : list[float] = []
        self.ep_losses     : list[float] = []
        self.ep_collisions : list[int]   = []
        self.ep_success    : list[int]   = []
        self.ep_distances  : list[float] = []
        self.ep_ttc_avg    : list[float] = []
        self.ep_ttc_min    : list[float] = []
        self.ep_lane_dev   : list[float] = []
        self.ep_avg_speed  : list[float] = []
        self.action_logs   : list[dict]  = []
        self.last_ep_steps : list[dict]  = []

    # ── Helpers ───────────────────────────────────────────────────────────
    def _to_tensor(self, frame: np.ndarray) -> "_torch.Tensor":
        """Convert (B, H, W, 3) or (H, W, 3) float32 numpy → (B, 3, H, W) GPU tensor."""
        if frame.ndim == 3:
            frame = frame[np.newaxis, ...]
        # numpy (B, H, W, C) → torch (B, C, H, W)
        t = _torch.from_numpy(frame).permute(0, 3, 1, 2).float().to(self.device)
        return t

    # ── Inference ────────────────────────────────────────────────────────
    def act(self, frame: np.ndarray, greedy: bool = False) -> str:
        """Epsilon-greedy action selection. Caches q-values for HUD display."""
        if (not greedy) and random.random() < self.epsilon:
            self.last_q_vals = np.zeros(len(ACTIONS), dtype=np.float32)
            return random.choice(ACTIONS)
        self.online.eval()
        with _torch.no_grad():
            t = self._to_tensor(frame)
            q = self.online(t).cpu().numpy()[0]
        self.last_q_vals = q.astype(np.float32)
        return ACTIONS[int(np.argmax(q))]

    def q_vals(self, _state=None) -> np.ndarray:
        """Return last-computed Q-values (signature kept compatible with QAgent)."""
        return self.last_q_vals.copy()

    # ── Learning ─────────────────────────────────────────────────────────
    def train_step(self, batch: tuple) -> float:
        """One Bellman update on a sampled mini-batch. Returns scalar loss."""
        frames, actions, rewards, next_frames, dones = batch

        frames_t      = self._to_tensor(frames)
        next_frames_t = self._to_tensor(next_frames)
        actions_t     = _torch.from_numpy(actions).long().to(self.device)
        rewards_t     = _torch.from_numpy(rewards * CNN_REWARD_SCALE).float().to(self.device)
        dones_t       = _torch.from_numpy(dones).float().to(self.device)

        # Bootstrapped target: r + γ · max_a' Q_target(s', a')  if not done
        self.target.eval()
        with _torch.no_grad():
            max_q2 = self.target(next_frames_t).max(dim=1).values
            td_target = rewards_t + GAMMA * max_q2 * (1.0 - dones_t)

        # Current Q-values for the taken actions
        self.online.train()
        q_all   = self.online(frames_t)
        q_taken = q_all.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        loss = self.loss_fn(q_taken, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        _torch.nn.utils.clip_grad_norm_(self.online.parameters(), CNN_GRAD_CLIP)
        self.optimizer.step()

        # Step the LR scheduler (if one has been attached via set_lr_scheduler)
        if self.scheduler is not None:
            self.scheduler.step()

        loss_val = float(loss.item())
        self.last_loss   = loss_val
        self.train_steps += 1
        return loss_val

    def set_lr_scheduler(self, scheduler) -> None:
        """Attach a PyTorch LR scheduler; it is stepped after every optimizer update."""
        self.scheduler = scheduler

    def current_lr(self) -> float:
        """Return the current learning rate (first param group)."""
        return float(self.optimizer.param_groups[0]["lr"])

    def sync_target(self) -> None:
        """Hard-copy online → target weights."""
        self.target.load_state_dict(self.online.state_dict())

    def decay(self) -> None:
        self.epsilon = max(EPS_MIN, self.epsilon * CNN_EPS_DECAY)

    # ── Persistence ──────────────────────────────────────────────────────
    def save(self, path: str) -> None:
        """Save the online network weights as .pt file."""
        try:
            _torch.save(self.online.state_dict(), path)
            print(f"[ADAS-RL/DQN] Model saved -> {path}")
        except Exception as exc:
            print(f"[ADAS-RL/DQN] Could not save model: {exc}")

# ─────────────────────────────────────────────────────────────────────────────
# Environment
# ─────────────────────────────────────────────────────────────────────────────
class ADASEnv:
    """
    Ego-centric ADAS road environment with continuous dynamics and curriculum.
    """
    def __init__(self):
        self.stage = 1
        self.reset()

    def set_stage(self, stage: int):
        self.stage = stage

    def _get_curve_amplitude(self) -> float:
        if self.stage == 1: return 15.0   # gentle curves
        return 35.0                        # moderate curves

    def _get_lane_center(self, distance: float) -> float:
        A = self._get_curve_amplitude()
        k = 0.005 # spatial frequency
        return ROAD_X0 + (ROAD_X1 - ROAD_X0)/2.0 + A * np.sin(k * distance)

    def reset(self) -> tuple:
        self.distance_travelled = 0.0
        self.ego_x     = ROAD_X0 + (ROAD_X1 - ROAD_X0)/2.0
        self.target_offset = 0.0
        self.ego_spd   = 60.0
        self.traffic   : list[dict] = []
        self.step_n    = 0
        self.frame_n   = 0
        self.collisions = 0
        self.prev_distance = 0.0
        self.ego_spd = random.uniform(40, 60)
        
        # Pre-spawn vehicles — count is stage-gated so Stage 1 stays empty
        if self.stage == 1:
            num_start_vehicles = 0                    # no traffic in Stage 1
        elif self.stage == 2:
            num_start_vehicles = random.randint(1, 2)  # light traffic in Stage 2
        else:
            num_start_vehicles = random.randint(2, 4)  # moderate in Stage 3
        for _ in range(num_start_vehicles):
            self._spawn(initial=True)
        return encode_state_v2(self.ego_spd, self.traffic, self.ego_x, self._get_lane_center(self.distance_travelled), self.target_offset)

    def _spawn(self, initial=False):
        """Spawn a new NPC vehicle relative to the lane center."""
        lane_offset = random.choice([-LANE_W, 0, LANE_W]) # left, center, right lane
        spd  = random.uniform(30, 70)  # Random speeds 30-70 km/h
        
        if initial:
            y = EGO_Y - random.randint(150, 400)
        else:
            y = -TFC_H - random.randint(5, 30)
            
        x = self._get_lane_center(self.distance_travelled + (EGO_Y - y)*0.1) + lane_offset
        self.traffic.append({"offset": lane_offset, "y": y, "spd": spd, "x": x})

    def step(self, action: str) -> tuple[tuple, float, bool, dict]:
        dt = 0.1 # assuming 10Hz logical step
        self.step_n  += 1
        self.frame_n += 1
        reward    = 0.0

        # ── Apply action ──────────────────────────────────────────────
        if action == "accelerate":
            self.ego_spd = min(120.0, self.ego_spd + 5.0)
        elif action == "brake":
            self.ego_spd = max(0.0,  self.ego_spd - 10.0)
        elif action == "change_lane_left":
            self.target_offset = max(-LANE_W, self.target_offset - LANE_W)
        elif action == "change_lane_right":
            self.target_offset = min(LANE_W, self.target_offset + LANE_W)
        elif action == "turn_left":
            # In simplified env, treat as lane change left (no junctions)
            self.target_offset = max(-LANE_W, self.target_offset - LANE_W)
        elif action == "turn_right":
            # In simplified env, treat as lane change right (no junctions)
            self.target_offset = min(LANE_W, self.target_offset + LANE_W)

        # Distance update
        self.distance_travelled += (self.ego_spd / 3.6) * dt # km/h to m/s

        lane_center_x = self._get_lane_center(self.distance_travelled)
        # Damping towards center
        target_x = lane_center_x + self.target_offset
        self.ego_x += (target_x - self.ego_x) * 0.15

        # ── Move traffic ──────────────────────────────────────────────
        brake_prob = 0.0 if self.stage < 3 else 0.02
        
        for t in self.traffic:
            # Individual traffic speed delta vs ego
            rel_spd_px = (self.ego_spd - t["spd"]) * 0.05
            t["y"] += TRAFFIC_SPD + rel_spd_px
            # Calculate curved x position
            t["x"] = self._get_lane_center(self.distance_travelled + (EGO_Y - t["y"])*0.1) + t["offset"]
            
            if random.random() < brake_prob:
                t["spd"] = max(0.0, t["spd"] - 5.0)

        # Spawn frequency is stage-gated — Stage 1 never spawns new vehicles
        if self.stage == 1:
            spawn_freq = 9999              # effectively disabled
        elif self.stage == 2:
            spawn_freq = SPAWN_EVERY * 3   # sparse
        else:
            spawn_freq = SPAWN_EVERY       # normal density only in Stage 3
        if self.frame_n % spawn_freq == 0 and len(self.traffic) < MAX_TRAFFIC:
            self._spawn()

        # Cull off-screen
        self.traffic = [t for t in self.traffic if t["y"] < H + TFC_H + 50]

        # Guarantee at least one lead vehicle — but only from Stage 2 onward
        if len(self.traffic) == 0 and self.stage >= 2:
            lane_center = self._get_lane_center(self.distance_travelled)
            self.traffic.append({
                "offset": 0,
                "y": random.randint(-150, -80),
                "spd": random.uniform(20, 40),
                "x": lane_center
            })

        # ── Collision detection ───────────────────────────────────────
        collision = False
        front_dist = 9999.0
        front_spd = 40.0
        for t in self.traffic:
            dx = abs(t["x"] - self.ego_x)
            dy = t["y"] - EGO_Y

            hw = int((CAR_W + TFC_W) * 0.4)
            hh = int((CAR_H + TFC_H) * 0.4)
            if dx < hw and abs(dy) < hh:
                collision = True

            if dx < CAR_W * 1.5 and dy < 0:
                if abs(dy) < front_dist:
                    front_dist = abs(dy)
                    front_spd = t.get("spd", 40.0)

        if collision:
            self.collisions += 1

        lane_offset = self.ego_x - lane_center_x
        success = self.distance_travelled >= 800.0    # was 1000 — unreachable from 40 km/h start

        # ── TTC ──
        ego_speed_mps   = self.ego_spd / 3.6
        front_speed_mps = front_spd   / 3.6
        relative_speed  = ego_speed_mps - front_speed_mps
        ttc = float('inf')
        if relative_speed > 0.0:
            ttc = front_dist / max(relative_speed, 0.1)

        # ── Reward ────────────────────────────────────────────────
        reward = 0.0

        # 1. Survival (tiny, non-dominant)
        reward += 0.1

        # 2. Speed reward
        reward += (self.ego_spd / 120.0) * 0.4

        # 3. Progress reward
        progress = self.distance_travelled - getattr(self, "prev_distance", 0.0)
        reward += progress * 1.0
        self.prev_distance = self.distance_travelled

        # 4. Lane keeping — penalise drift from TARGET lane only
        lane_keeping_error = abs(self.ego_x - (lane_center_x + self.target_offset))
        reward -= lane_keeping_error * 0.05   # was 0.15 — pixel-space penalty was 200x harsher than collision

        # Hard penalty for leaving the lane
        if abs(lane_offset) > LANE_W:
            reward -= 5.0

        # 5. TTC safety
        ttc_clamped = min(ttc, 10.0) if np.isfinite(ttc) else 10.0
        if ttc_clamped < 2.0:
            reward -= 6.0
        elif ttc_clamped < 4.0:
            reward -= 2.5
        else:
            reward += 0.3

        # 5a. Proximity warning — pre-collision signal when closing fast
        if front_dist < 40 and np.isfinite(ttc):
            reward -= 3.0

        # 6. Smart lane-change shaping
        if action in ["change_lane_left", "change_lane_right"]:
            if ttc_clamped < 4.0:
                reward += 3.0   # Reward evasive lane change
            else:
                reward -= 1.5   # Penalise unnecessary lane change

        # 7. Action shaping
        if action == "maintain_speed":
            reward += 0.1
        if action == "brake" and ttc_clamped > 5.0:
            reward -= 0.8       # Penalise unnecessary braking

        # 8. Anti-stall
        if self.ego_spd < 5.0 and ttc_clamped > 5.0:
            reward -= 2.0

        # 9. Terminal rewards / penalties
        if collision:
            reward -= 50.0
        if success:
            reward += 100.0

        # ── Done ──
        done = (
            collision
            or success
            or abs(lane_offset) > LANE_W * 1.5
            or self.step_n >= MAX_STEPS
        )

        # ── Termination reason ──
        term_reason = "timeout"
        if collision:
            term_reason = "collision"
        elif success:
            term_reason = "success"
        elif abs(lane_offset) > LANE_W * 1.5:
            term_reason = "lane_departure"

        # ── Clip ──
        reward = float(np.clip(reward, -60.0, 110.0))

        return encode_state_v2(
            self.ego_spd, self.traffic, self.ego_x, lane_center_x, self.target_offset
        ), reward, done, {
            "collision":   collision,
            "success":     success,
            "term_reason": term_reason,
            "ttc":         ttc,
            "lane_offset": lane_offset,
            "speed":       self.ego_spd,
            "distance":    self.distance_travelled
        }


# ─────────────────────────────────────────────────────────────────────────────
# RTOSADASEnv — ADASEnv wrapped with RTOS scheduler
# ─────────────────────────────────────────────────────────────────────────────
class RTOSADASEnv:
    """
    Wraps ADASEnv and RTOSScheduler together.

    The RL agent does NOT call env.step() directly anymore.
    Instead, each env.rtos_step() advances the RTOS scheduler by dt_ms,
    which fires tasks in priority order. The ControlTask picks up the
    action chosen by RLDecisionTask via shared state.

    Reward shaping adds RTOS timing penalties on top of the base reward:
      -3   perception data stale (delay_bucket == 2)
      -2   control cycle lagging (lag_bucket == 2)
      -1   per deadline miss this tick
      +1   bonus if zero misses this tick
    """

    def __init__(self):
        self.env     = ADASEnv()
        self.rtos_state = RTOSSharedState(
            staleness_threshold_ms=_RC.get('staleness_threshold_ms', 150.0)
        )
        self.scheduler = RTOSScheduler(jitter_range_ms=_RC.get('jitter_range_ms', 5.0))
        self._pending_action: str = "maintain_speed"
        self._max_consec = _RC.get('max_consecutive_deadline_misses', 10)

    def _action_applier(self, action: str) -> None:
        self._pending_action = action

    def reset(self, agent: QAgent, greedy: bool = False) -> tuple:
        s = self.env.reset()
        self.rtos_state.reset_episode()
        self.scheduler.reset_episode()
        self._pending_action = "maintain_speed"
        # Re-register tasks each episode (picks up greedy flag)
        self.scheduler.clear()
        tasks = build_task_set(
            agent=agent, env_proxy=self.env,
            state=self.rtos_state, mode="gui",
            greedy=greedy,
            action_applier=self._action_applier,
        )
        for t in tasks:
            self.scheduler.register(t)
        return encode_state_rtos(self.env.ego_spd, self.env.traffic,
                                 self.env.ego_x, self.env._get_lane_center(self.env.distance_travelled), 
                                 self.rtos_state)

    def rtos_step(self, agent: QAgent, dt_ms: float = 20.0) -> tuple:
        """One RTOS tick: fire due tasks, then step env with chosen action."""
        self.scheduler.step(dt_ms)
        self.rtos_state.update_rtos_health(
            deadline_miss = self.scheduler.last_tick_missed,
            backlog       = self.scheduler.last_tick_backlog,
            virtual_time_ms = self.scheduler.virtual_time_ms,
            task_name     = self.scheduler.last_task_name,
        )
        # Apply scheduled action to environment
        action = self._pending_action
        s2, base_r, done, info = self.env.step(action)
        # RTOS reward shaping
        snap = self.rtos_state.snapshot()
        rtos_penalty = 0.0
        if snap['stale_perception']:
            rtos_penalty -= 3.0
        if snap['time_since_control_ms'] > 50:
            rtos_penalty -= 2.0
        misses_this_tick = self.scheduler.last_tick_backlog
        rtos_penalty -= misses_this_tick * 1.0
        if not self.scheduler.last_tick_missed:
            rtos_penalty += 1.0
        reward = float(np.clip(base_r + rtos_penalty, -60.0, 110.0))
        # Update Q-table online
        s_rtos = encode_state_rtos(self.env.ego_spd, self.env.traffic,
                                   self.env.ego_x, self.env._get_lane_center(self.env.distance_travelled), 
                                   self.rtos_state)
        # Episode termination on excessive deadline misses
        if snap['consecutive_misses'] >= self._max_consec:
            done = True
            info['term_reason'] = 'deadline_excess'
        else:
            info.setdefault('term_reason', 'collision' if info.get('collision') else 'timeout')
        return s_rtos, action, reward, done, info

    @property
    def collisions(self):
        return self.env.collisions
    
    @property
    def distance_travelled(self):
        return self.env.distance_travelled

# ─────────────────────────────────────────────────────────────────────────────
# RTOS-aware headless training
# ─────────────────────────────────────────────────────────────────────────────
def train_rtos(agent: QAgent, episodes: int = NUM_TRAIN_EP,
               tracker: Optional[RTOSMetricsTracker] = None) -> None:
    """Train Q-agent under RTOS scheduling constraints."""
    env = RTOSADASEnv()
    if tracker is None:
        tracker = RTOSMetricsTracker()
    print(f"\n[ADAS-RL-RTOS] Training Q-agent for {episodes} episodes …")
    _rtos_csv = "train_rtos_log.csv"
    with open(_rtos_csv, "w", newline="") as _cf:
        csv.writer(_cf).writerow(["episode", "epsilon", "avg_reward", "success_rate_pct", "stage", "dl_misses"])
    for ep in range(episodes):
        # Curriculum Learning with Epsilon Reset
        if ep < 6000:
            # Periodic epsilon refresh to escape local optima i   n large RTOS state space
            if ep > 0 and ep % 1500 == 0:
                agent.epsilon = max(agent.epsilon, 0.20)
            env.env.set_stage(1)
        elif ep < 14000:
            if env.env.stage == 1:
                agent.epsilon = 0.50   # hard reset: force re-exploration with traffic
            env.env.set_stage(2)
        else:
            if env.env.stage == 2:
                agent.epsilon = max(agent.epsilon, 0.35)  # boost if already decayed
            env.env.set_stage(3)

        s = env.reset(agent, greedy=False)
        tot, done = 0.0, False
        info = {}
        
        episode_ttc = []
        episode_min_ttc = float('inf')
        episode_lane_offset = []
        episode_speed = []
        actions_count = defaultdict(int)
        step_logs = []

        while not done:
            # RL decision is handled inside rtos_step via RLDecisionTask
            s2, action, r, done, info = env.rtos_step(agent, dt_ms=20.0)
            agent.update(s, action, r, s2, done)
            s, tot = s2, tot + r
            
            ttc = info.get("ttc", 99.0)
            episode_ttc.append(ttc)
            episode_min_ttc = min(episode_min_ttc, ttc)
            episode_lane_offset.append(abs(info.get("lane_offset", 0.0)))
            episode_speed.append(info.get("speed", 0.0))
            actions_count[action] += 1
            
            if ep == episodes - 1:  # Track step-level analysis for last episode
                step_logs.append({
                    "reward": r,
                    "ttc": ttc,
                    "speed": info.get("speed", 0.0),
                    "lane_offset": info.get("lane_offset", 0.0)
                })
        
        success = info.get('success', False)
        agent.ep_rewards.append(tot)
        agent.ep_collisions.append(env.collisions)
        agent.ep_success.append(int(success))
        agent.ep_distances.append(env.distance_travelled)
        
        agent.ep_ttc_avg.append(float(np.mean(episode_ttc)) if episode_ttc else 0.0)
        agent.ep_ttc_min.append(episode_min_ttc if episode_min_ttc != float('inf') else 0.0)
        agent.ep_lane_dev.append(float(np.mean(episode_lane_offset)) if episode_lane_offset else 0.0)
        agent.ep_avg_speed.append(float(np.mean(episode_speed)) if episode_speed else 0.0)
        agent.action_logs.append(dict(actions_count))
        if ep == episodes - 1:
            agent.last_ep_steps = step_logs

        agent.decay()
        agent.episode += 1
        
        snap = env.rtos_state.snapshot()
        sched_m = env.scheduler.get_metrics()
        tracker.record_episode(
            rtos_snapshot=snap, scheduler_metrics=sched_m,
            ep_reward=tot, ep_collisions=env.collisions,
            ep_steps=env.env.step_n,
            term_reason=info.get('term_reason', 'timeout'),
        )
        if (ep + 1) % 40 == 0:
            avg = np.mean(agent.ep_rewards[-40:])
            sr = np.mean(agent.ep_success[-40:]) * 100
            dl  = sched_m['deadline_misses']
            print(f"  ep {ep+1:>4}/{episodes}  eps={agent.epsilon:.3f}"
                  f"  avg_r={avg:>+8.1f}  SR={sr:3.0f}%  dl_misses={dl}")
            _stg = 1 if ep < 6000 else (2 if ep < 14000 else 3)
            with open(_rtos_csv, "a", newline="") as _cf:
                csv.writer(_cf).writerow([ep+1, round(agent.epsilon,4), round(avg,2), round(sr,1), _stg, dl])
    print("[ADAS-RL-RTOS] Training complete.\n")
    return tracker

# ─────────────────────────────────────────────────────────────────────────────
# Visual / CNN training (DQN)
# ─────────────────────────────────────────────────────────────────────────────
def _init_offscreen_pygame() -> pygame.Surface:
    if not pygame.get_init():
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
    return pygame.Surface((W, H))

def _render_for_cnn(surf: pygame.Surface, env: ADASEnv, collision: bool = False) -> None:
    draw_road(surf, env)
    for t in env.traffic:
        draw_vehicle(surf, t["x"], int(t["y"]), TFC_W, TFC_H, TFC_C)
    ego_col = RED if collision else EGO_C
    draw_vehicle(surf, env.ego_x, EGO_Y, CAR_W, CAR_H, ego_col, highlight=True)

def train_cnn(agent: DQNAgent, episodes: int = NUM_TRAIN_EP, model_out: str = CNN_MODEL_BEST) -> None:
    """Trains the CNN agent using Pygame frames as input."""
    env = ADASEnv()
    buffer = ReplayBuffer(capacity=REPLAY_CAPACITY)
    surf = _init_offscreen_pygame()
    
    best_avg_reward = -float('inf')
    global_steps = 0
    
    stage1_end = int(episodes * 0.35)
    stage2_end = int(episodes * 0.70)
    
    print(f"\n[ADAS-RL/CNN] Training CNN DQN for {episodes} episodes...")
    print(f"Warmup steps: {CNN_WARMUP_STEPS}, Batch size: {BATCH_SIZE}, Replay: {REPLAY_CAPACITY}")
    
    for ep in range(episodes):
        if ep < stage1_end: env.set_stage(1)
        elif ep < stage2_end: env.set_stage(2)
        else: env.set_stage(3)
            
        _ = env.reset() # Throw away tabular state
        _render_for_cnn(surf, env)
        frame = capture_frame(surf)
        
        ep_reward = 0.0
        ep_loss_sum = 0.0
        ep_loss_n = 0
        done = False
        info = {}
        
        episode_ttc = []
        episode_min_ttc = float('inf')
        episode_lane_offset = []
        episode_speed = []
        actions_count = defaultdict(int)
        step_logs = []
        
        while not done:
            # Action selection: random warmup, then epsilon-greedy
            if global_steps < CNN_WARMUP_STEPS:
                action = random.choice(ACTIONS)
            else:
                action = agent.act(frame, greedy=False)
                
            action_idx = A_IDX[action]
            
            # Step environment
            _, reward, done, info = env.step(action)
            
            # Capture next frame
            _render_for_cnn(surf, env, collision=info.get("collision", False))
            next_frame = capture_frame(surf)
            
            # Store in buffer
            buffer.push(frame, action_idx, reward, next_frame, done)
            frame = next_frame
            
            ep_reward += reward
            
            # Metrics
            ttc = info.get("ttc", 99.0)
            episode_ttc.append(min(ttc, 99.0))
            episode_min_ttc = min(episode_min_ttc, ttc)
            episode_lane_offset.append(abs(info.get("lane_offset", 0.0)))
            episode_speed.append(info.get("speed", 0.0))
            actions_count[action] += 1
            
            if ep == episodes - 1:
                step_logs.append({
                    "reward": reward,
                    "ttc": ttc,
                    "speed": info.get("speed", 0.0),
                    "lane_offset": info.get("lane_offset", 0.0)
                })
            
            # Train
            if global_steps >= CNN_WARMUP_STEPS:
                loss = agent.train_step(buffer)
                if loss > 0:
                    ep_loss_sum += loss
                    ep_loss_n += 1
                    
            global_steps += 1
            
        # Episode end bookkeeping
        ep_loss_avg = (ep_loss_sum / ep_loss_n) if ep_loss_n > 0 else 0.0
        
        agent.ep_rewards.append(ep_reward)
        agent.ep_losses.append(ep_loss_avg)
        agent.ep_collisions.append(env.collisions)
        agent.ep_success.append(int(info.get('success', False)))
        agent.ep_distances.append(env.distance_travelled)
        agent.ep_ttc_avg.append(float(np.mean(episode_ttc)) if episode_ttc else 0.0)
        agent.ep_ttc_min.append(episode_min_ttc if episode_min_ttc != float('inf') else 0.0)
        agent.ep_lane_dev.append(float(np.mean(episode_lane_offset)) if episode_lane_offset else 0.0)
        agent.ep_avg_speed.append(float(np.mean(episode_speed)) if episode_speed else 0.0)
        agent.action_logs.append(dict(actions_count))
        if ep == episodes - 1:
            agent.last_ep_steps = step_logs

        if global_steps >= CNN_WARMUP_STEPS:
            agent.decay()
            
        agent.episode += 1

        # Checkpoint logic
        if len(agent.ep_rewards) >= 50:
            current_avg = float(np.mean(agent.ep_rewards[-50:]))
            if current_avg > best_avg_reward:
                best_avg_reward = current_avg
                agent.save(model_out)
                
        # Logging
        if (ep + 1) % 20 == 0:
            avg = np.mean(agent.ep_rewards[-20:])
            sr  = np.mean(agent.ep_success[-20:]) * 100
            cr  = np.mean([1 for c in agent.ep_collisions[-20:] if c > 0]) * 100
            loss_str = f"{ep_loss_avg:.4f}" if ep_loss_n > 0 else "N/A"
            print(f"  ep {ep+1:>6}/{episodes}  eps={agent.epsilon:.4f}  "
                  f"avg_r={avg:>+8.1f}  loss={loss_str}  "
                  f"SR={sr:3.0f}%  CR={cr:3.0f}%  best={best_avg_reward:>+8.1f}")
                  
    print(f"[ADAS-RL/CNN] Training complete. Best model saved to: {model_out}")

# ─────────────────────────────────────────────────────────────────────────────
# Headless training (original — kept for backward compatibility)
# ─────────────────────────────────────────────────────────────────────────────
def _check_and_apply_early_stop(agent: QAgent, ep: int, window: int = CHECKPOINT_WINDOW,
                                 thr: float = EARLY_STOP_COLLISION_THR,
                                 ckpt_path: str = CHECKPOINT_PATH) -> bool:
    """
    Returns True if training should be aborted.
    Rolls back to best checkpoint if collision rate is too high.
    """
    if len(agent.ep_collisions) < window:
        return False

    recent_collisions = agent.ep_collisions[-window:]
    recent_successes  = agent.ep_success[-window:]
    coll_rate = sum(1 for c in recent_collisions if c > 0) / window

    if coll_rate >= thr:
        print(f"\n[ADAS-RL] ⚠ Early stop triggered at ep {ep+1}: "
              f"collision rate = {coll_rate:.1%} over last {window} eps. "
              f"Rolling back to best checkpoint: {ckpt_path}")
        try:
            load_q(agent, ckpt_path)
        except Exception as e:
            print(f"[ADAS-RL] Could not load checkpoint: {e}")
        return True
    return False


def train(agent: QAgent, episodes: int = NUM_TRAIN_EP) -> None:
    env = ADASEnv()
    best_avg_reward = -float('inf')
    print(f"\n[ADAS-RL] Training Q-agent for {episodes} episodes …")
    _qtable_csv = "train_qtable_log.csv"
    with open(_qtable_csv, "w", newline="") as _cf:
        csv.writer(_cf).writerow(["episode", "epsilon", "avg_reward", "success_rate_pct", "stage", "collision_rate_pct"])

    # Curriculum boundaries
    stage1_end = int(episodes * 0.35)
    stage2_end = int(episodes * 0.70)

    for ep in range(episodes):
        # Curriculum learning — hard epsilon reset at each stage boundary
        # so the agent actively re-explores the harder environment
        if ep < stage1_end:
            env.set_stage(1)
        elif ep < stage2_end:
            if env.stage == 1:          # first ep of Stage 2 transition
                agent.epsilon = 0.50    # hard reset: force re-exploration with traffic
                print(f"[ADAS-RL] → Stage 2 (ep {ep+1}): epsilon reset to 0.50")
            env.set_stage(2)
        else:
            if env.stage == 2:          # first ep of Stage 3 transition
                agent.epsilon = max(agent.epsilon, 0.35)  # boost if already decayed
                print(f"[ADAS-RL] → Stage 3 (ep {ep+1}): epsilon reset to {agent.epsilon:.2f}")
            env.set_stage(3)

        s    = env.reset()
        tot  = 0.0
        done = False

        episode_ttc = []
        episode_min_ttc = float('inf')
        episode_lane_offset = []
        episode_speed = []
        actions_count = defaultdict(int)
        step_logs = []

        while not done:
            a                 = agent.act(s)
            s2, r, done, info = env.step(a)
            agent.update(s, a, r, s2, done)
            s, tot = s2, tot + r

            ttc = info.get("ttc", 99.0)
            episode_ttc.append(min(ttc, 99.0))
            episode_min_ttc = min(episode_min_ttc, ttc)
            episode_lane_offset.append(abs(info.get("lane_offset", 0.0)))
            episode_speed.append(info.get("speed", 0.0))
            actions_count[a] += 1

            if ep == episodes - 1:
                step_logs.append({
                    "reward": r,
                    "ttc": ttc,
                    "speed": info.get("speed", 0.0),
                    "lane_offset": info.get("lane_offset", 0.0)
                })

        agent.ep_rewards.append(tot)
        agent.ep_collisions.append(env.collisions)
        agent.ep_success.append(int(info.get('success', False)))
        agent.ep_distances.append(env.distance_travelled)
        agent.ep_ttc_avg.append(float(np.mean(episode_ttc)) if episode_ttc else 0.0)
        agent.ep_ttc_min.append(episode_min_ttc if episode_min_ttc != float('inf') else 0.0)
        agent.ep_lane_dev.append(float(np.mean(episode_lane_offset)) if episode_lane_offset else 0.0)
        agent.ep_avg_speed.append(float(np.mean(episode_speed)) if episode_speed else 0.0)
        agent.action_logs.append(dict(actions_count))
        if ep == episodes - 1:
            agent.last_ep_steps = step_logs

        agent.decay()
        agent.episode += 1

        # ── Save best checkpoint ──
        if len(agent.ep_rewards) >= 100:
            current_avg = float(np.mean(agent.ep_rewards[-100:]))
            if current_avg > best_avg_reward:
                best_avg_reward = current_avg
                save_q(agent, CHECKPOINT_PATH)

        # ── Early stopping with rollback ──
        if _check_and_apply_early_stop(agent, ep):
            print("[ADAS-RL] Training aborted due to policy collapse.")
            break

        if (ep + 1) % 100 == 0:
            avg = np.mean(agent.ep_rewards[-100:])
            sr  = np.mean(agent.ep_success[-100:]) * 100
            cr  = np.mean([1 for c in agent.ep_collisions[-100:] if c > 0]) * 100
            print(f"  ep {ep+1:>6}/{episodes}  eps={agent.epsilon:.4f}"
                  f"  avg_r={avg:>+8.1f}  SR={sr:3.0f}%  CR={cr:3.0f}%"
                  f"  best={best_avg_reward:>+8.1f}")
            _stg2 = 1 if ep < stage1_end else (2 if ep < stage2_end else 3)
            with open(_qtable_csv, "a", newline="") as _cf:
                csv.writer(_cf).writerow([ep+1, round(agent.epsilon,4), round(avg,2), round(sr,1), _stg2, round(cr,1)])
    print("[ADAS-RL] Training complete.\n")

# ─────────────────────────────────────────────────────────────────────────────
# Comparison plots (call after both training runs to generate PNG charts)
# ─────────────────────────────────────────────────────────────────────────────
def _plot_stage_sr(rtos_data, qt_data, out_dir: str = ".") -> None:
    """Bar chart: final-stage SR for each agent, saved as PNG."""
    def _tail_sr(data, stage):
        if not data:
            return 0.0
        rows = [r["success_rate_pct"] for r in data if int(r["stage"]) == stage]
        return float(np.mean(rows[-5:])) if rows else 0.0

    stages = [1, 2, 3]
    labels = ["Stage 1\n(no traffic)", "Stage 2\n(light traffic)", "Stage 3\n(full traffic)"]
    rtos_sr = [_tail_sr(rtos_data, s) for s in stages]
    qt_sr   = [_tail_sr(qt_data,   s) for s in stages]

    x, w = np.arange(3), 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w/2, rtos_sr, w, label="RTOS Q-Agent",  color="#e74c3c", alpha=0.85)
    ax.bar(x + w/2, qt_sr,   w, label="Plain Q-Agent", color="#2980b9", alpha=0.85)
    for i, (rv, qv) in enumerate(zip(rtos_sr, qt_sr)):
        if rv: ax.text(i - w/2, rv + 1.5, f"{rv:.0f}%", ha="center", fontsize=9)
        if qv: ax.text(i + w/2, qv + 1.5, f"{qv:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Final Stage Success Rate (%)"); ax.set_ylim(0, 110)
    ax.set_title("Final Stage Success Rate: RTOS vs Plain Q-Agent")
    ax.legend(); plt.tight_layout()
    path = os.path.join(out_dir, "stage_sr_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[plot] Saved → {path}")


def plot_training_comparison(
        rtos_csv:   str = "train_rtos_log.csv",
        qtable_csv: str = "train_qtable_log.csv",
        out_dir:    str = ".") -> None:
    """
    Read CSV logs from train_rtos() / train() and save two PNG charts:
      • training_comparison.png  — learning curves (avg_reward + SR)
      • stage_sr_comparison.png  — bar chart of final SR per stage
    Run after training:  python -c "from adas_rl_gui import plot_training_comparison; plot_training_comparison()"
    """
    def _load(path):
        if not os.path.exists(path):
            return None
        rows = []
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                rows.append({k: float(v) for k, v in row.items()})
        return rows

    rtos_data = _load(rtos_csv)
    qt_data   = _load(qtable_csv)

    if not rtos_data and not qt_data:
        print("[plot] No CSV logs found — run training first.")
        return

    _SHADE = {1: "#d0e8ff", 2: "#ffe0b0", 3: "#ffd0d0"}
    _SLBL  = {1: "Stage 1 (no traffic)", 2: "Stage 2 (light traffic)", 3: "Stage 3 (full traffic)"}

    def _shade(ax, data):
        if not data:
            return
        prev_s, prev_ep = int(data[0]["stage"]), data[0]["episode"]
        added = set()
        for row in data[1:] + [data[-1]]:
            s = int(row["stage"])
            if s != prev_s:
                lbl = _SLBL[prev_s] if prev_s not in added else "_"
                ax.axvspan(prev_ep, row["episode"],
                           color=_SHADE[prev_s], alpha=0.30, label=lbl)
                added.add(prev_s)
                prev_s, prev_ep = s, row["episode"]

    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=False)
    fig.suptitle("ADAS-RL Training Comparison: Q-Table vs RTOS-Constrained Q-Table",
                 fontsize=13, fontweight="bold")

    for ax, metric, title, ylabel in [
        (axes[0], "avg_reward",       "Average Reward per Checkpoint",     "Avg Reward"),
        (axes[1], "success_rate_pct", "Success Rate per Checkpoint",       "Success Rate (%)"),
    ]:
        ax.set_title(title); ax.set_ylabel(ylabel)
        ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
        if metric == "success_rate_pct":
            ax.set_ylim(0, 105)

        if rtos_data:
            _shade(ax, rtos_data)
            ax.plot([r["episode"] for r in rtos_data],
                    [r[metric]   for r in rtos_data],
                    color="#e74c3c", linewidth=1.8, label="RTOS Q-Agent")
        if qt_data:
            _shade(ax, qt_data)
            ax.plot([r["episode"] for r in qt_data],
                    [r[metric]   for r in qt_data],
                    color="#2980b9", linewidth=1.8, label="Plain Q-Agent")

        handles, labels = ax.get_legend_handles_labels()
        seen: dict = {}
        for h, l in zip(handles, labels):
            seen.setdefault(l, h)
        ax.legend(list(seen.values()), list(seen.keys()), loc="lower right", fontsize=8)

    axes[1].set_xlabel("Episode")
    plt.tight_layout()
    path = os.path.join(out_dir, "training_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[plot] Saved → {path}")

    _plot_stage_sr(rtos_data, qt_data, out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# CNN-specific reward shaping (applied on top of base ADASEnv reward)
# ─────────────────────────────────────────────────────────────────────────────
def compute_shaped_reward(base_reward: float, info: dict) -> float:
    """
    Extra reward shaping used only by the CNN/DQN training path.

    The base ADASEnv reward is clipped to (−60, 110).  This function
    adds additional terms so the DQN can distinguish subtle behaviour:

      • Collision      → heavy extra penalty (total ≈ −500 before scaling)
      • High TTC       → continuous safety bonus
      • Low TTC        → continuous danger penalty
      • Lane deviation → proportional to absolute pixel offset
      • Excess speed   → linear penalty above 80 km/h
    """
    r = base_reward

    # 1. Heavy collision penalty — dominates Bellman target
    if info.get("collision"):
        r -= 440.0   # base already has −50 → total ≈ −500

    # 2. TTC shaping: high TTC is safe, low is dangerous
    ttc_raw = info.get("ttc", float('inf'))
    if np.isfinite(ttc_raw):
        ttc = min(float(ttc_raw), 10.0)
        if ttc >= 6.0:
            r += 1.0           # clear road bonus
        elif ttc < 2.0:
            r -= 4.0           # imminent collision danger
        elif ttc < 3.5:
            r -= 1.5

    # 3. Lane deviation: penalise absolute pixel offset from lane centre
    lane_off = abs(info.get("lane_offset", 0.0))
    r -= lane_off * 0.04       # e.g. 50 px → −2.0 extra per step

    # 4. Speed penalty above 80 km/h
    speed = float(info.get("speed", 0.0))
    if speed > 80.0:
        r -= (speed - 80.0) * 0.15

    return r   # NOT clipped here; CNN_REWARD_SCALE handles normalisation


# ─────────────────────────────────────────────────────────────────────────────
# CNN early-stop / rollback
# ─────────────────────────────────────────────────────────────────────────────
def _cnn_early_stop_check(agent: "DQNAgent", ep: int,
                           model_ckpt: str,
                           window: int = CNN_EARLY_STOP_WINDOW,
                           thr: float   = CNN_EARLY_STOP_THR) -> bool:
    """
    Check rolling collision rate over the last `window` episodes.
    If it exceeds `thr`, roll back to the best saved checkpoint and
    boost epsilon to force re-exploration.  Returns True on rollback.
    """
    if len(agent.ep_collisions) < window:
        return False

    coll_rate = sum(1 for c in agent.ep_collisions[-window:] if c > 0) / window
    if coll_rate < thr:
        return False

    print(f"\n[ADAS-RL/CNN] ⚠  Rollback triggered at ep {ep + 1}: "
          f"collision rate = {coll_rate:.1%} over last {window} eps.")

    if not os.path.isfile(model_ckpt):
        print(f"[ADAS-RL/CNN]    No checkpoint found at '{model_ckpt}' — continuing.")
        return False

    try:
        state = _torch.load(model_ckpt, map_location=agent.device, weights_only=True)
        agent.online.load_state_dict(state)
        agent.sync_target()
        agent.epsilon = max(agent.epsilon, 0.50)   # force re-exploration
        print(f"[ADAS-RL/CNN]    Weights restored from '{model_ckpt}'. "
              f"Epsilon reset to {agent.epsilon:.2f}.")
    except Exception as exc:
        print(f"[ADAS-RL/CNN]    Checkpoint load failed: {exc}")

    return True   # caller may log / pause; training continues


# ─────────────────────────────────────────────────────────────────────────────
# Visual / CNN training (DQN)
# ─────────────────────────────────────────────────────────────────────────────
def _init_offscreen_pygame() -> pygame.Surface:
    """
    Initialise pygame in an off-screen mode and return a (W, H) surface
    we can draw onto. Used for headless CNN training where no window is
    desired but we still need a render target to feed the CNN.
    """
    if not pygame.get_init():
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
    return pygame.Surface((W, H))


def _render_for_cnn(surf: pygame.Surface, env: "ADASEnv",
                    collision: bool = False) -> None:
    """Draw road + traffic + ego onto an off-screen surface for frame capture."""
    draw_road(surf, env)
    for t in env.traffic:
        draw_vehicle(surf, t["x"], int(t["y"]), TFC_W, TFC_H, TFC_C)
    ego_col = RED if collision else EGO_C
    draw_vehicle(surf, env.ego_x, EGO_Y, CAR_W, CAR_H, ego_col, highlight=True)


def train_cnn(agent: DQNAgent, episodes: int = NUM_TRAIN_EP,
              model_out: str = CNN_MODEL_BEST,
              warmup_steps: int = CNN_WARMUP_STEPS) -> None:
    """
    Train a DQN agent on Pygame-rendered 84x84 RGB frames.

    Improvements applied automatically:
      • Auto-loads best existing checkpoint (model_out) if present,
        so resuming continues from the strongest weights, not the final
        (potentially collapsed) ones.
      • LR warmup (5% of optimizer steps) + cosine decay to 1% of base LR.
      • Gradient clipping at CNN_GRAD_CLIP = 0.5.
      • compute_shaped_reward() adds heavy collision penalty, TTC shaping,
        lane-deviation and speed terms on top of the base env reward.
      • Early-stop/rollback: if rolling collision rate over
        CNN_EARLY_STOP_WINDOW episodes exceeds CNN_EARLY_STOP_THR, weights
        are rolled back and epsilon is boosted for re-exploration.

    Curriculum:
      - Episodes [0, 50%)   → stage 1  (no traffic / straight road)
      - Episodes [50%, 100%] → stage 2  (curves + braking traffic)
    """
    env    = ADASEnv()
    buffer = ReplayBuffer(capacity=REPLAY_CAPACITY)
    surf   = _init_offscreen_pygame()

    best_avg_reward = -float('inf')
    global_steps    = 0

    # ── (1) Auto-load best checkpoint if it exists ────────────────────
    if os.path.isfile(model_out):
        try:
            state = _torch.load(model_out, map_location=agent.device,
                                weights_only=True)
            agent.online.load_state_dict(state)
            agent.sync_target()
            print(f"[ADAS-RL/CNN] Resumed from best checkpoint: '{model_out}'")
        except Exception as exc:
            print(f"[ADAS-RL/CNN] Could not load checkpoint '{model_out}': {exc}")

    # ── (2) LR scheduler: warmup → cosine decay ───────────────────────
    # Estimate total optimizer steps (episodes × avg steps per episode / 2)
    _est_total = max(1, episodes * MAX_STEPS // 2)
    _warmup_n  = max(1, int(_est_total * CNN_LR_WARMUP_RATIO))

    def _lr_lambda(step: int) -> float:
        if step < _warmup_n:
            return float(step + 1) / _warmup_n          # linear warm-up
        progress = float(step - _warmup_n) / max(1, _est_total - _warmup_n)
        cosine   = 0.5 * (1.0 + np.cos(np.pi * progress))  # cosine decay
        return max(CNN_LR_MIN_RATIO, cosine)

    scheduler = _torch.optim.lr_scheduler.LambdaLR(agent.optimizer, _lr_lambda)
    agent.set_lr_scheduler(scheduler)

    stage1_end = int(episodes * 0.50)

    print(f"\n[ADAS-RL/CNN] Training DQN for {episodes} episodes "
          f"(warmup={warmup_steps} random steps, batch={BATCH_SIZE}, "
          f"buffer={REPLAY_CAPACITY}) …")
    print(f"              grad_clip={CNN_GRAD_CLIP}  lr_warmup={_warmup_n} steps  "
          f"early_stop_thr={CNN_EARLY_STOP_THR:.0%}/{CNN_EARLY_STOP_WINDOW} eps")

    for ep in range(episodes):
        # ── Curriculum stage selection ───────────────────────────────────
        if ep < stage1_end:
            env.set_stage(1)
        else:
            if env.stage == 1:   # first time entering Stage 2
                agent.epsilon = 0.60   # hard reset — full re-exploration
                buffer.clear()         # flush Stage-1 data, start fresh
                # restart LR from 50% of base so network can relearn
                for g in agent.optimizer.param_groups:
                    g['lr'] = g.get('initial_lr', 1e-4) * 0.50
                agent._stage2_entry_ep = ep  # remember entry ep for early-stop suppression
                print(f"[ADAS-RL/CNN] Stage 2 entry at ep {ep}: eps reset to 0.60, buffer cleared, LR reset.")
            env.set_stage(2)

        env.reset()
        _render_for_cnn(surf, env)
        frame = capture_frame(surf)

        ep_reward, ep_loss_sum, ep_loss_n = 0.0, 0.0, 0
        episode_ttc, episode_min_ttc = [], float('inf')
        episode_lane_offset, episode_speed = [], []
        actions_count = defaultdict(int)
        step_logs = []
        done = False
        info = {}

        while not done:
            # ── Action selection: random during warm-up, ε-greedy after ──
            if global_steps < warmup_steps:
                action = random.choice(ACTIONS)
            else:
                action = agent.act(frame, greedy=False)
            action_idx = A_IDX[action]

            _, base_reward, done, info = env.step(action)

            # ── (3) Shaped reward ──────────────────────────────────────
            reward = compute_shaped_reward(base_reward, info)

            _render_for_cnn(surf, env, collision=info.get("collision", False))
            next_frame = capture_frame(surf)

            buffer.push(frame, action_idx, reward, next_frame, done)
            frame = next_frame

            ep_reward += reward
            ttc = info.get("ttc", 99.0)
            episode_ttc.append(min(ttc, 99.0))
            episode_min_ttc = min(episode_min_ttc, ttc)
            episode_lane_offset.append(abs(info.get("lane_offset", 0.0)))
            episode_speed.append(info.get("speed", 0.0))
            actions_count[action] += 1
            if ep == episodes - 1:
                step_logs.append({
                    "reward": reward, "ttc": ttc,
                    "speed": info.get("speed", 0.0),
                    "lane_offset": info.get("lane_offset", 0.0),
                })

            # ── Learn (only after buffer has enough samples) ─────────
            if global_steps >= warmup_steps and len(buffer) >= BATCH_SIZE:
                loss = agent.train_step(buffer.sample(BATCH_SIZE))
                ep_loss_sum += loss
                ep_loss_n   += 1

            # ── Sync target network periodically ─────────────────────
            if global_steps > 0 and global_steps % TARGET_SYNC_STEPS == 0:
                agent.sync_target()

            global_steps += 1

        # ── Episode bookkeeping ─────────────────────────────────────────
        ep_loss_avg = (ep_loss_sum / ep_loss_n) if ep_loss_n else 0.0
        agent.ep_rewards.append(ep_reward)
        agent.ep_losses.append(ep_loss_avg)
        agent.ep_collisions.append(env.collisions)
        agent.ep_success.append(int(info.get('success', False)))
        agent.ep_distances.append(env.distance_travelled)
        agent.ep_ttc_avg.append(float(np.mean(episode_ttc)) if episode_ttc else 0.0)
        agent.ep_ttc_min.append(episode_min_ttc if episode_min_ttc != float('inf') else 0.0)
        agent.ep_lane_dev.append(float(np.mean(episode_lane_offset)) if episode_lane_offset else 0.0)
        agent.ep_avg_speed.append(float(np.mean(episode_speed)) if episode_speed else 0.0)
        agent.action_logs.append(dict(actions_count))
        if ep == episodes - 1:
            agent.last_ep_steps = step_logs

        # ε-decay only once per episode AND only after warm-up has finished
        if global_steps >= warmup_steps:
            agent.decay()
        agent.episode += 1

        # ── Best-model checkpoint (rolling-100 reward) ──────────────────
        if len(agent.ep_rewards) >= 50:
            window = min(100, len(agent.ep_rewards))
            current_avg = float(np.mean(agent.ep_rewards[-window:]))
            if current_avg > best_avg_reward and global_steps > warmup_steps:
                best_avg_reward = current_avg
                agent.save(model_out)

        # ── (4) Early-stop / rollback check ─────────────────────────────
        # Suppress rollback for 300 eps after Stage 2 entry to allow adaptation
        _stage2_grace = getattr(agent, '_stage2_entry_ep', -1)
        if _stage2_grace < 0 or (ep - _stage2_grace) > 300:
            _cnn_early_stop_check(agent, ep, model_ckpt=model_out)

        if (ep + 1) % 40 == 0:
            avg = np.mean(agent.ep_rewards[-40:])
            sr  = np.mean(agent.ep_success[-40:]) * 100
            cr  = np.mean([1 for c in agent.ep_collisions[-40:] if c > 0]) * 100
            print(f"  ep {ep+1:>5}/{episodes}  eps={agent.epsilon:.3f}"
                  f"  lr={agent.current_lr():.2e}"
                  f"  avg_r={avg:>+8.1f}  loss={ep_loss_avg:.4f}"
                  f"  buf={len(buffer):>5}  SR={sr:3.0f}%  CR={cr:3.0f}%"
                  f"  best={best_avg_reward:>+8.1f}")

    # ── Save final snapshot (separate from best) ────────────────────────
    final_path = os.path.splitext(model_out)[0].replace("_best", "") + "_final.pt"
    if final_path == model_out:
        final_path = CNN_MODEL_FINAL
    agent.save(final_path)
    print(f"[ADAS-RL/CNN] Training complete. Best avg reward: {best_avg_reward:+.1f}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Q-table persistence
# ─────────────────────────────────────────────────────────────────────────────
def save_q(agent: QAgent, path: str = "q_table.npy") -> None:
    """Serialise the Q-table to a .npy file for CARLA evaluation."""
    np.save(path, dict(agent.q))   # defaultdict → plain dict
    print(f"[ADAS-RL] Q-table saved ({len(agent.q)} states) -> {path}")

def migrate_q_table(old_q: dict) -> dict:
    """
    Migrate Q-tables from older (3-dim or 5-dim) state spaces to the
    current 6-dim space: (speed, dist, offset, rel_speed, left_free, right_free).
    """
    new_q = {}
    for old_state, values in old_q.items():
        n = len(old_state)
        for rel_spd in ([0] if n >= 6 else [0, 1, 2, 3]):
            for left_free in [0, 1]:
                for right_free in [0, 1]:
                    if n == 3:
                        # Old: (speed, dist, offset) -> (speed, dist, offset, rel_spd, left, right)
                        new_state = (old_state[0], old_state[1], old_state[2], rel_spd, left_free, right_free)
                    elif n == 5:
                        # Old: (speed, dist, offset, left, right) -> add rel_spd
                        new_state = (old_state[0], old_state[1], old_state[2], rel_spd, old_state[3], old_state[4])
                    elif n == 6:
                        # Already correct shape — just copy
                        new_state = old_state
                    else:
                        # Unknown shape: keep first 6 dims or pad
                        new_state = (*old_state[:6],) if n > 6 else (*old_state, *([0]*(6-n)))
                    if new_state not in new_q:
                        new_q[new_state] = values.copy()
    return new_q

def load_q(agent: QAgent, path: str = "q_table.npy") -> None:
    """Load a previously saved Q-table into the agent and migrate state space."""
    try:
        data = np.load(path, allow_pickle=True).item()
        
        # Check if migration is needed (if first key is length 3 or 6, it's the old format)
        if len(data) > 0:
            sample_state = next(iter(data.keys()))
            if len(sample_state) in [3, 6]:
                print("[ADAS-RL] Migrating old Q-table to new state space (added left_free/right_free).")
                data = migrate_q_table(data)
                
        for state, vals in data.items():
            agent.q[state] = np.array(vals, dtype=np.float32)
        agent.epsilon = EPS_MIN   # switch to greedy / near-greedy
        print(f"[ADAS-RL] Q-table loaded ({len(agent.q)} states) from {path}")
    except Exception as e:
        print(f"[ADAS-RL] Could not load or migrate Q-table: {e}")
        agent.q = defaultdict(lambda: np.zeros(len(ACTIONS), np.float32))

# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────
def save_plots(agent: QAgent, out_dir: str = "rl_evaluation_plots") -> None:
    os.makedirs(out_dir, exist_ok=True)
    r   = np.array(agent.ep_rewards)
    col = np.array(agent.ep_collisions)
    succ= np.array(agent.ep_success)
    dist= np.array(agent.ep_distances)
    ttc_avg = np.array(agent.ep_ttc_avg)
    ttc_min = np.array(agent.ep_ttc_min)
    lane_dev = np.array(agent.ep_lane_dev)
    
    eps = np.arange(1, len(r) + 1)
    win = 20 # Specified moving average window
    
    def smooth(data):
        if len(data) < win: return data
        return np.convolve(data, np.ones(win)/win, "valid")
    s_eps = eps[len(eps)-len(smooth(r)):] if len(r) >= win else eps

    # --- 1. Comprehensive 2x3 Subplot ---
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("ADAS Curriculum Q-Learning Metrics", fontsize=16, fontweight="bold")
    axes = axes.flatten()

    # Reward
    axes[0].plot(eps, r, color="lightgray", alpha=0.6, lw=0.8)
    axes[0].plot(s_eps, smooth(r), color="#1f77b4", lw=2, label="MA(20)")
    axes[0].axhline(0, color="gray", ls="--", lw=0.7)
    axes[0].set_title("Reward vs Episode")
    axes[0].set_xlabel("Episode"); axes[0].set_ylabel("Reward")
    axes[0].legend()

    # Success Rate
    roll_succ = smooth(succ)
    axes[1].plot(s_eps, roll_succ * 100, color="#2ca02c", lw=2)
    axes[1].fill_between(s_eps, roll_succ * 100, alpha=0.15, color="#2ca02c")
    axes[1].set_title("Success Rate (rolling %)")
    axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Success %")
    axes[1].set_ylim(-5, 105)

    # Collisions
    roll_col = smooth(col)
    axes[2].plot(eps, col, color="#d62728", lw=1.2, alpha=0.3)
    axes[2].plot(s_eps, roll_col, color="#8c1a1a", lw=2)
    axes[2].set_title("Collisions per Episode")
    axes[2].set_xlabel("Episode"); axes[2].set_ylabel("Collisions")

    # Avg TTC
    axes[3].plot(eps, ttc_avg, color="lightblue", alpha=0.5, lw=0.8)
    axes[3].plot(s_eps, smooth(ttc_avg), color="blue", lw=2)
    axes[3].set_title("Avg TTC vs Episode")
    axes[3].set_xlabel("Episode"); axes[3].set_ylabel("Avg TTC (s)")

    # Min TTC
    axes[4].plot(eps, ttc_min, color="pink", alpha=0.5, lw=0.8)
    axes[4].plot(s_eps, smooth(ttc_min), color="red", lw=2)
    axes[4].set_title("Min TTC vs Episode")
    axes[4].set_xlabel("Episode"); axes[4].set_ylabel("Min TTC (s)")

    # Lane Deviation
    axes[5].plot(eps, lane_dev, color="lightgreen", alpha=0.5, lw=0.8)
    axes[5].plot(s_eps, smooth(lane_dev), color="green", lw=2)
    axes[5].set_title("Avg Lane Deviation vs Episode")
    axes[5].set_xlabel("Episode"); axes[5].set_ylabel("Pixels")

    plt.tight_layout()
    p1 = os.path.join(out_dir, "adas_comprehensive_metrics.png")
    plt.savefig(p1, dpi=150); plt.close(fig)

    # --- 2. Separate TTC Visualization ---
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(eps, ttc_avg, label="Avg TTC per episode", color="blue", alpha=0.7)
    ax.plot(eps, ttc_min, label="Min TTC per episode", color="red", alpha=0.7)
    ax.set_title("Time-To-Collision (TTC) Analysis")
    ax.set_xlabel("Episode")
    ax.set_ylabel("TTC (s)")
    ax.legend()
    plt.tight_layout()
    p2 = os.path.join(out_dir, "adas_ttc_analysis.png")
    plt.savefig(p2, dpi=150); plt.close(fig)

    # --- 3. Action Distribution ---
    if agent.action_logs:
        last_10_logs = agent.action_logs[-10:] if len(agent.action_logs) >= 10 else agent.action_logs
        agg_counts = Counter()
        for log in last_10_logs:
            agg_counts.update(log)
            
        labels = [a for a in ACTIONS]
        counts = [agg_counts.get(a, 0) for a in ACTIONS]
        
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(labels, counts, color="#ff7f0e")
        ax.set_title("Action Distribution (Last 10 Episodes)")
        ax.set_ylabel("Action Count")
        ax.tick_params(axis='x', rotation=15)
        plt.tight_layout()
        p3 = os.path.join(out_dir, "adas_action_dist.png")
        plt.savefig(p3, dpi=150); plt.close(fig)

    # --- 4. Step-Level Analysis ---
    if hasattr(agent, "last_ep_steps") and agent.last_ep_steps:
        steps = np.arange(1, len(agent.last_ep_steps) + 1)
        st_r = [s["reward"] for s in agent.last_ep_steps]
        st_ttc = [s["ttc"] for s in agent.last_ep_steps]
        st_spd = [s["speed"] for s in agent.last_ep_steps]
        st_off = [s["lane_offset"] for s in agent.last_ep_steps]

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle("Step-Level Analysis (Final Episode)", fontsize=14, fontweight="bold")
        
        axes[0,0].plot(steps, st_r, color="purple")
        axes[0,0].set_title("Reward vs Step")
        
        axes[0,1].plot(steps, st_ttc, color="red")
        axes[0,1].set_title("TTC vs Step")
        
        axes[1,0].plot(steps, st_spd, color="blue")
        axes[1,0].set_title("Speed vs Step")
        
        axes[1,1].plot(steps, st_off, color="green")
        axes[1,1].set_title("Lane Offset vs Step")
        
        plt.tight_layout()
        p4 = os.path.join(out_dir, "adas_step_analysis.png")
        plt.savefig(p4, dpi=150); plt.close(fig)

    print(f"[ADAS-RL] Comprehensive plots saved to -> {out_dir}")

def save_csv(agent: QAgent, out_dir: str = "rl_evaluation_plots") -> None:
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, "adas_rl_training.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "reward", "success", "collision", "avg_ttc", "min_ttc", "lane_dev", "avg_speed"])
        
        for i in range(len(agent.ep_rewards)):
            w.writerow([
                i + 1,
                round(agent.ep_rewards[i], 3),
                agent.ep_success[i],
                agent.ep_collisions[i],
                round(agent.ep_ttc_avg[i], 3) if i < len(agent.ep_ttc_avg) else 0.0,
                round(agent.ep_ttc_min[i], 3) if i < len(agent.ep_ttc_min) else 0.0,
                round(agent.ep_lane_dev[i], 3) if i < len(agent.ep_lane_dev) else 0.0,
                round(agent.ep_avg_speed[i], 3) if i < len(agent.ep_avg_speed) else 0.0
            ])
    print(f"[ADAS-RL] Comprehensive CSV saved -> {p}")

# ─────────────────────────────────────────────────────────────────────────────
# Pygame rendering helpers
# ─────────────────────────────────────────────────────────────────────────────
def draw_road(surf: pygame.Surface, env: ADASEnv) -> None:
    surf.fill(BG)
    A = env._get_curve_amplitude()
    k = 0.005
    dist = env.distance_travelled

    pts_left = []
    pts_right = []
    for y in range(0, H + 20, 20):
        d_y = dist + (H - y) * 0.1
        cx = ROAD_X0 + (ROAD_X1 - ROAD_X0)/2.0 + A * np.sin(k * d_y)
        half_w = (ROAD_X1 - ROAD_X0)/2.0
        pts_left.append((cx - half_w, y))
        pts_right.append((cx + half_w, y))

    # Road surface
    road_pts = pts_left + pts_right[::-1]
    pygame.draw.polygon(surf, ROAD, road_pts)
    
    # Kerbs
    kerb_left = [(x-12, y) for x,y in pts_left] + pts_left[::-1]
    kerb_right = [(x+12, y) for x,y in pts_right] + pts_right[::-1]
    pygame.draw.polygon(surf, (70, 72, 85), kerb_left)
    pygame.draw.polygon(surf, (70, 72, 85), kerb_right)

    # Dashed lane lines
    y_offset = (dist * 10) % 44
    for lane_idx in [1, 2]:
        for y in range(-44, H, 44):
            dash_y = y + y_offset
            if dash_y < 0 or dash_y > H: continue
            d_y = dist + (H - dash_y) * 0.1
            cx = ROAD_X0 + (ROAD_X1 - ROAD_X0)/2.0 + A * np.sin(k * d_y)
            half_w = (ROAD_X1 - ROAD_X0)/2.0
            lx = cx - half_w + lane_idx * LANE_W
            pygame.draw.rect(surf, LANE_L, (lx - 2, dash_y, 4, 22))

def draw_vehicle(surf, cx, cy, w, h, colour, label: str = "", highlight=False) -> None:
    r = pygame.Rect(cx - w//2, cy - h//2, w, h)
    pygame.draw.rect(surf, colour, r, border_radius=9)
    if highlight:
        pygame.draw.rect(surf, WHITE, r, 2, border_radius=9)
    # Windshield
    ws = pygame.Rect(cx - w//2 + 6, cy - h//2 + 10, w - 12, 22)
    pygame.draw.rect(surf, (160, 225, 255) if colour == EGO_C else (200, 80, 80), ws, border_radius=5)
    if label:
        fnt = pygame.font.SysFont("consolas", 11)
        surf.blit(fnt.render(label, True, WHITE), (cx - 20, cy - h//2 - 14))

def draw_left_panel(surf, font, bfont, mode, ep, step, last_action,
                    step_r, ep_r, epsilon, q_arr, info_dict, env,
                    cnn_info: Optional[dict] = None) -> None:
    """
    Render the left HUD panel.

    Q-table mode: shows raw Q-values as ± bars (existing behaviour).
    CNN mode    : when `cnn_info` is provided (a dict with 'loss',
                  'buffer_size', 'buffer_capacity'), the panel shows
                  loss, replay-buffer fill, and softmax-normalised
                  CNN confidence bars per action.
    """
    pygame.draw.rect(surf, PANEL, (0, 0, ROAD_X0 - 12, H))
    is_cnn = cnn_info is not None

    def t(txt, x, y, c=WHITE, f=None):
        surf.blit((f or font).render(txt, True, c), (x, y))

    t("ADAS RL", 10, 10, YELLOW, bfont)
    if is_cnn:
        t("Backend: CNN [DQN]", 10, 30, CYAN)
        t(f"Mode: {mode}", 10, 50, GREEN if mode == "TRAIN" else PURPLE)
        t(f"Stage:   {env.stage}", 10, 70, CYAN)
        t(f"Episode: {ep}", 10, 90)
        t(f"Step:    {step}", 10, 110)
        t(f"Dist:    {env.distance_travelled:.0f}m", 10, 130, YELLOW)
        t(f"Epsilon: {epsilon:.3f}", 10, 150, YELLOW)
        loss = float(cnn_info.get("loss", 0.0))
        buf_size = int(cnn_info.get("buffer_size", 0))
        buf_cap  = int(cnn_info.get("buffer_capacity", REPLAY_CAPACITY))
        t(f"Loss:    {loss:.4f}", 10, 170, PURPLE)
        t(f"Buffer:  {buf_size}/{buf_cap}", 10, 190, GREY)
        y = 220
    else:
        t(f"Mode: {mode}", 10, 45, GREEN if mode == "TRAIN" else PURPLE)
        t(f"Stage:   {env.stage}", 10, 65, CYAN)
        t(f"Episode: {ep}", 10, 85)
        t(f"Step:    {step}", 10, 105)
        t(f"Dist:    {env.distance_travelled:.0f}m", 10, 125, YELLOW)
        t(f"Epsilon: {epsilon:.3f}", 10, 145, YELLOW)
        y = 175

    t("── Reward ──", 10, y, GREY); y += 24
    t(f"Step:  {step_r:>+7.1f}", 10, y, GREEN if step_r >= 0 else RED); y += 22
    t(f"Total: {ep_r:>+8.1f}", 10, y, YELLOW if ep_r >= 0 else RED); y += 32

    t("── Action ──", 10, y, GREY); y += 24
    t(last_action[:18], 10, y, CYAN); y += 32

    t("── Live Metrics ──", 10, y, GREY); y += 24
    ttc = info_dict.get("ttc", 99.0)
    min_ttc = info_dict.get("min_ttc", 99.0)
    ttc_c = GREEN if ttc > 5.0 else (YELLOW if ttc > 2.0 else RED)
    t(f"TTC:     {ttc:.1f}s", 10, y, ttc_c); y += 22
    t(f"Min TTC: {min_ttc:.1f}s", 10, y, YELLOW); y += 22

    offset = abs(info_dict.get("lane_offset", 0.0))
    off_c = GREEN if offset < 20 else (YELLOW if offset < 50 else RED)
    t(f"Offset:  {offset:.0f}px", 10, y, off_c); y += 32

    if info_dict.get("collision"):
        t("COLLISION!", 10, y, RED, bfont); y += 28
    elif info_dict.get("success"):
        t("SUCCESS!", 10, y, GREEN, bfont); y += 28
    elif info_dict.get("term_reason") == "lane_departure":
        t("OFF ROAD!", 10, y, RED, bfont); y += 28

    if q_arr is not None:
        y += 8
        if is_cnn:
            t("── CNN Confidence ──", 10, y, GREY); y += 22
            # Softmax-normalise raw Q-values into confidence in [0, 1]
            q = np.asarray(q_arr, dtype=np.float32)
            shifted = q - q.max()
            exps    = np.exp(shifted)
            probs   = exps / max(1e-9, exps.sum())
            best_i  = int(np.argmax(q))
            for i, a in enumerate(ACTIONS):
                bw  = int(probs[i] * 130)
                col = CYAN if i == best_i else GREEN
                pygame.draw.rect(surf, col, (10, y + 3, max(2, bw), 10))
                t(f"{a[:13]:13} {probs[i]*100:5.1f}%", 10, y + 15, WHITE)
                y += 36
        else:
            t("── Q-values ──", 10, y, GREY); y += 22
            for i, a in enumerate(ACTIONS):
                v   = q_arr[i]
                bw  = min(int(abs(v) * 4), 130)
                col = GREEN if v >= 0 else RED
                pygame.draw.rect(surf, col, (10, y + 3, bw, 10))
                t(f"{a[:13]:13} {v:>+5.1f}", 10, y + 15, WHITE)
                y += 36

def draw_right_panel(surf, font, bfont, agent: QAgent,
                     rtos_snap: Optional[dict] = None) -> None:
    rx = ROAD_X1 + 14
    pygame.draw.rect(surf, PANEL, (rx - 2, 0, W - rx + 2, H))

    def t(txt, dy, c=WHITE, f=None):
        surf.blit((f or font).render(txt, True, c), (rx, dy))

    t("RTOS STATUS", 10, YELLOW, bfont)

    if rtos_snap:
        miss_col = RED if rtos_snap.get('deadline_miss_flag') else GREEN
        stale_col = RED if rtos_snap.get('stale_perception') else GREEN
        lines = [
            ("Active Task:", rtos_snap.get('last_task_name', '-')[:16], CYAN),
            ("DL Misses:", str(rtos_snap.get('ep_deadline_misses', 0)), miss_col),
            ("Consec Misses:", str(rtos_snap.get('consecutive_misses', 0)), miss_col),
            ("Ctrl Latency:", f"{rtos_snap.get('time_since_control_ms',0):.1f}ms", WHITE),
            ("Perc Delay:", f"{rtos_snap.get('perception_delay_ms',0):.1f}ms", WHITE),
            ("Stale Perc:", "YES" if rtos_snap.get('stale_perception') else "no", stale_col),
            ("Backlog:", str(rtos_snap.get('queue_backlog', 0)), WHITE),
        ]
        y = 42
        for label, val, col in lines:
            t(f"{label}", y, GREY)
            t(f"  {val}", y + 14, col)
            y += 36

        # Perception delay bar
        y += 6
        t("── Perc Delay ──", y, GREY); y += 18
        pd = min(rtos_snap.get('perception_delay_ms', 0), 150)
        bw = int(pd / 150 * (W - rx - 16))
        bar_col = GREEN if pd < 30 else (YELLOW if pd < 100 else RED)
        pygame.draw.rect(surf, (50, 50, 70), (rx, y, W - rx - 16, 10))
        if bw > 0:
            pygame.draw.rect(surf, bar_col, (rx, y, bw, 10))
        y += 20

        # RTOS task legend
        t("── Tasks ──", y, GREY); y += 18
        task_info = [
            ("Sensor",    "P=50ms",   CYAN),
            ("Percept",   "P=100ms",  PURPLE),
            ("RL Dec",    "P=100ms",  GREEN),
            ("Planner",   "P=20ms!",  YELLOW),
            ("Control",   "P=20ms!",  RED),
            ("GUI",       "P=200ms",  GREY),
        ]
        for name, period, col in task_info:
            t(f"{name:<8}{period}", y, col)
            y += 18
    else:
        notes = ["RTOS scheduler", "not active.", "", "Keys:",
                 " T  Train", " E  Eval", " Q  Quit"]
        for i, ln in enumerate(notes):
            t(ln, 50 + i * 22)

    # Mini reward history bar chart
    if len(agent.ep_rewards) > 1:

        hist = agent.ep_rewards[-30:]
        mn, mx2 = min(hist), max(hist)
        rng  = max(1, mx2 - mn)
        bw   = max(2, (W - rx - 10) // len(hist))
        by   = H - 10
        for i, rv in enumerate(hist):
            bh   = max(2, int((rv - mn) / rng * 80))
            col  = GREEN if rv >= 0 else RED
            pygame.draw.rect(surf, col, (rx + i * bw, by - bh, bw - 1, bh))
        surf.blit(font.render("Recent rewards", True, GREY), (rx, H - 100))

# ─────────────────────────────────────────────────────────────────────────────
# Main pygame loop — dispatches to backend-specific implementation
# ─────────────────────────────────────────────────────────────────────────────
def run_gui(agent) -> None:
    """Open the Pygame window and dispatch to the agent's backend loop."""
    if isinstance(agent, DQNAgent) if _TORCH_AVAIL else False:
        run_gui_cnn(agent)
    else:
        run_gui_qtable(agent)


def run_gui_qtable(agent: QAgent) -> None:
    pygame.init()
    surf   = pygame.display.set_mode((W, H))
    pygame.display.set_caption("ADAS RL + RTOS — Training & Evaluation Demo")
    clock  = pygame.font.init() or pygame.time.Clock()
    clock  = pygame.time.Clock()
    font   = pygame.font.SysFont("consolas", 13)
    bfont  = pygame.font.SysFont("consolas", 17, bold=True)

    rtos_env   = RTOSADASEnv()
    mode       = "EVAL"
    ep         = agent.episode
    step       = 0
    ep_r       = 0.0
    step_r     = 0.0
    last_act   = "—"
    info_dict  = {}
    rtos_snap: Optional[dict] = None
    min_ttc = float('inf')

    greedy     = True
    gui_stage  = 1          # press 1/2/3 during EVAL to switch traffic stage
    rtos_env.env.set_stage(gui_stage)
    state  = rtos_env.reset(agent, greedy=greedy)

    running = True
    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k == pygame.K_q:
                    running = False
                elif k == pygame.K_t:
                    mode = "TRAIN"; agent.epsilon = max(agent.epsilon, 0.25)
                    greedy = False
                    state = rtos_env.reset(agent, greedy=False)
                    ep += 1; step = 0; ep_r = 0.0; info_dict = {}; min_ttc = float('inf')
                elif k == pygame.K_e:
                    mode = "EVAL"; greedy = True
                    state = rtos_env.reset(agent, greedy=True)
                    ep += 1; step = 0; ep_r = 0.0; info_dict = {}; min_ttc = float('inf')
                elif k == pygame.K_1:
                    gui_stage = 1; rtos_env.env.set_stage(1)
                    state = rtos_env.reset(agent, greedy=greedy)
                    ep += 1; step = 0; ep_r = 0.0; info_dict = {}; min_ttc = float('inf')
                elif k == pygame.K_2:
                    gui_stage = 2; rtos_env.env.set_stage(2)
                    state = rtos_env.reset(agent, greedy=greedy)
                    ep += 1; step = 0; ep_r = 0.0; info_dict = {}; min_ttc = float('inf')
                elif k == pygame.K_3:
                    gui_stage = 3; rtos_env.env.set_stage(3)
                    state = rtos_env.reset(agent, greedy=greedy)
                    ep += 1; step = 0; ep_r = 0.0; info_dict = {}; min_ttc = float('inf')

        # Stage control — manual in EVAL (keys 1/2/3), curriculum in TRAIN
        if mode == "TRAIN":
            if ep < 150: rtos_env.env.set_stage(1)
            elif ep < 350: rtos_env.env.set_stage(2)
            else: rtos_env.env.set_stage(3)
        else:
            rtos_env.env.set_stage(gui_stage)

        # RTOS step — scheduler fires tasks, ControlTask applies action
        s2, last_act, r, done, info = rtos_env.rtos_step(agent, dt_ms=20.0)
        if mode == "TRAIN":
            agent.update(state, last_act, r, s2, done)
        state   = s2
        step_r  = r
        ep_r   += r
        step   += 1
        
        ttc = info.get("ttc", 99.0)
        min_ttc = min(min_ttc, ttc)
        info["min_ttc"] = min_ttc
        
        info_dict = info
        rtos_snap = rtos_env.rtos_state.snapshot()

        if done:
            if mode == "TRAIN":
                agent.ep_rewards.append(ep_r)
                agent.ep_collisions.append(rtos_env.collisions)
                agent.ep_success.append(int(info.get('success', False)))
                agent.ep_distances.append(rtos_env.distance_travelled)
                agent.decay()
                dl = rtos_snap.get('ep_deadline_misses', 0)
                print(f"[ADAS-RL] ep={ep}  steps={step}  "
                      f"reward={ep_r:>+8.1f}  eps={agent.epsilon:.3f}  dl={dl}")
            state = rtos_env.reset(agent, greedy=greedy)
            ep += 1; step = 0; ep_r = 0.0; info_dict = {}; min_ttc = float('inf')

        # ── Render ────────────────────────────────────────────────────
        inner = rtos_env.env
        draw_road(surf, inner)
        for t in inner.traffic:
            draw_vehicle(surf, t["x"], int(t["y"]),
                         TFC_W, TFC_H, TFC_C)
        ego_col = RED if info_dict.get("collision") else EGO_C
        draw_vehicle(surf, inner.ego_x, EGO_Y,
                     CAR_W, CAR_H, ego_col, highlight=True)
        spd_txt = f"{inner.ego_spd:.0f} km/h"
        surf.blit(bfont.render(spd_txt, True, YELLOW),
                  (inner.ego_x - 35, EGO_Y + CAR_H//2 + 6))

        draw_left_panel(surf, font, bfont, mode, ep, step, last_act,
                        step_r, ep_r, agent.epsilon,
                        agent.q_vals(state[:5] if len(state) > 5 else state),
                        info_dict, inner)
        draw_right_panel(surf, font, bfont, agent, rtos_snap)

        # Stage indicator overlay
        _stage_labels = {1: "Stage 1: No Traffic", 2: "Stage 2: Light Traffic", 3: "Stage 3: Full Traffic"}
        _stage_colors = {1: (80, 160, 255), 2: (255, 180, 50), 3: (255, 80, 80)}
        _stg_surf = bfont.render(
            f"[{_stage_labels[rtos_env.env.stage]}]  Press 1/2/3 to switch",
            True, _stage_colors[rtos_env.env.stage])
        surf.blit(_stg_surf, (ROAD_X0, 8))

        pygame.display.flip()

    pygame.quit()


def run_gui_cnn(agent: "DQNAgent") -> None:
    """
    Interactive Pygame loop for the CNN/DQN backend.

    The CNN agent perceives the environment as raw 84x84 RGB pixels —
    captured directly from the rendered scene. No RTOS scheduler is used
    here (RTOS is reserved for the Q-table backend) so that the agent
    sees exactly the kind of frames it will encounter inside CARLA.

    Keys:
      T  — toggle TRAIN mode (epsilon-greedy + replay buffer + train_step)
      E  — toggle EVAL mode (greedy)
      Q  — quit
    """
    # Reset the dummy video driver that headless training may have set
    if pygame.get_init():
        pygame.quit()
    # Remove dummy driver so SDL picks the real windowed driver
    os.environ.pop("SDL_VIDEODRIVER", None)
    pygame.init()  # pylint: disable=no-member
    surf  = pygame.display.set_mode((W, H))
    pygame.display.flip()  # force the window to appear on Windows
    pygame.display.set_caption("ADAS RL — Visual CNN [DQN] Demo")
    clock = pygame.time.Clock()
    font  = pygame.font.SysFont("consolas", 13)
    bfont = pygame.font.SysFont("consolas", 17, bold=True)

    env    = ADASEnv()
    buffer = ReplayBuffer(capacity=REPLAY_CAPACITY)

    mode    = "EVAL"
    greedy  = True
    ep      = agent.episode
    step    = 0
    ep_r    = 0.0
    step_r  = 0.0
    last_act = "—"
    info_dict: dict = {}
    min_ttc = float('inf')
    global_steps = 0

    env.reset()
    # Render once to build the first frame
    inner = env
    draw_road(surf, inner)
    for tcar in inner.traffic:
        draw_vehicle(surf, tcar["x"], int(tcar["y"]), TFC_W, TFC_H, TFC_C)
    draw_vehicle(surf, inner.ego_x, EGO_Y, CAR_W, CAR_H, EGO_C, highlight=True)
    frame = capture_frame(surf)

    running = True
    while running:
        clock.tick(FPS)

        # ── Input handling ──
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k == pygame.K_q:
                    running = False
                elif k == pygame.K_t:
                    mode = "TRAIN"; greedy = False
                    agent.epsilon = max(agent.epsilon, 0.25)
                    env.reset()
                    ep += 1; step = 0; ep_r = 0.0; info_dict = {}; min_ttc = float('inf')
                elif k == pygame.K_e:
                    mode = "EVAL"; greedy = True
                    env.reset()
                    ep += 1; step = 0; ep_r = 0.0; info_dict = {}; min_ttc = float('inf')

        # ── Curriculum during interactive training ──
        if mode == "TRAIN":
            if   ep < 150: env.set_stage(1)
            elif ep < 350: env.set_stage(2)
            else:           env.set_stage(3)

        # ── Action selection ──
        last_act = agent.act(frame, greedy=greedy)
        action_idx = A_IDX[last_act]

        # ── Step the environment ──
        _, r, done, info = env.step(last_act)
        step_r = r; ep_r += r; step += 1

        ttc = info.get("ttc", 99.0)
        min_ttc = min(min_ttc, ttc)
        info["min_ttc"] = min_ttc
        info_dict = info

        # ── Render scene to display surface ──
        inner = env
        draw_road(surf, inner)
        for tcar in inner.traffic:
            draw_vehicle(surf, tcar["x"], int(tcar["y"]), TFC_W, TFC_H, TFC_C)
        ego_col = RED if info_dict.get("collision") else EGO_C
        draw_vehicle(surf, inner.ego_x, EGO_Y, CAR_W, CAR_H, ego_col, highlight=True)
        spd_txt = f"{inner.ego_spd:.0f} km/h"
        surf.blit(bfont.render(spd_txt, True, YELLOW),
                  (inner.ego_x - 35, EGO_Y + CAR_H//2 + 6))

        # Capture next frame from same surface BEFORE we draw HUD on it
        next_frame = capture_frame(surf)

        # ── Optional online learning when in TRAIN mode ──
        if mode == "TRAIN":
            buffer.push(frame, action_idx, r, next_frame, done)
            if global_steps >= CNN_WARMUP_STEPS and len(buffer) >= BATCH_SIZE:
                agent.train_step(buffer.sample(BATCH_SIZE))
            if global_steps > 0 and global_steps % TARGET_SYNC_STEPS == 0:
                agent.sync_target()
            global_steps += 1

        frame = next_frame

        # ── HUD ──
        cnn_info = {
            "loss":            agent.last_loss,
            "buffer_size":     len(buffer),
            "buffer_capacity": buffer.capacity,
        }
        draw_left_panel(surf, font, bfont, mode, ep, step, last_act,
                        step_r, ep_r, agent.epsilon,
                        agent.q_vals(), info_dict, inner,
                        cnn_info=cnn_info)
        draw_right_panel(surf, font, bfont, agent, rtos_snap=None)

        pygame.display.flip()

        # ── Episode end ──
        if done:
            if mode == "TRAIN":
                agent.ep_rewards.append(ep_r)
                agent.ep_losses.append(agent.last_loss)
                agent.ep_collisions.append(env.collisions)
                agent.ep_success.append(int(info.get('success', False)))
                agent.ep_distances.append(env.distance_travelled)
                if global_steps >= CNN_WARMUP_STEPS:
                    agent.decay()
                print(f"[ADAS-RL/CNN] ep={ep}  steps={step}  "
                      f"reward={ep_r:>+8.1f}  eps={agent.epsilon:.3f}  "
                      f"loss={agent.last_loss:.4f}  buf={len(buffer)}")
            env.reset()
            # Re-render to refresh the input frame for the next episode
            draw_road(surf, env)
            for tcar in env.traffic:
                draw_vehicle(surf, tcar["x"], int(tcar["y"]),
                             TFC_W, TFC_H, TFC_C)
            draw_vehicle(surf, env.ego_x, EGO_Y, CAR_W, CAR_H, EGO_C, highlight=True)
            frame = capture_frame(surf)
            ep += 1; step = 0; ep_r = 0.0; info_dict = {}; min_ttc = float('inf')

    pygame.quit()

# ─────────────────────────────────────────────────────────────────────────────
# Post-training evaluation pipeline  (RL vs Random vs Rule-based)
# ─────────────────────────────────────────────────────────────────────────────
def eval_rtos(agent: QAgent, episodes: int = 50,
              stage: int = 3, out_dir: str = "rl_evaluation_plots") -> None:
    """
    Run `episodes` greedy evaluation episodes for three policies:
      • RL     — trained Q-agent, greedy (epsilon=0)
      • Random — uniform random action selection
      • Rule   — simple rule: maintain speed unless TTC < 3s → brake
    Saves comparison plots and a markdown table via evaluation.py.
    Usage:  python adas_rl_gui.py --load-q q_table.npy --eval-only --eval-episodes 50
    """
    try:
        from evaluation import evaluate_agent, generate_evaluation_plots, generate_comparison_table
    except ImportError:
        print("[eval_rtos] evaluation.py not found — skipping comparison pipeline.")
        return

    env_store: dict = {}  # closure-friendly env reference

    def _run_episode(policy: str, max_steps: int = 800) -> dict:
        env = RTOSADASEnv()
        env.env.set_stage(stage)
        saved_eps = agent.epsilon

        if policy == "RL":
            agent.epsilon = 0.0   # greedy
            s = env.reset(agent, greedy=True)
        else:
            s = env.reset(agent, greedy=True)

        tot, collisions, ttc_viols, dist = 0.0, 0, 0, 0.0
        done = False
        steps = 0
        info = {}

        while not done and steps < max_steps:
            if policy == "RL":
                _, action, r, done, info = env.rtos_step(agent, dt_ms=20.0)
            elif policy == "Random":
                action = random.choice(ACTIONS)
                _, r, done, info = env.env.step(action)
            else:  # Rule-based
                ttc = env.env.last_info.get("ttc", 99.0) if hasattr(env.env, "last_info") else 99.0
                action = "brake" if ttc < 3.0 else "maintain_speed"
                _, r, done, info = env.env.step(action)
            tot += r
            steps += 1
            if info.get("collision"):
                collisions += 1
            if info.get("ttc", 99.0) < 2.0:
                ttc_viols += 1

        agent.epsilon = saved_eps
        dist = env.distance_travelled
        return {"reward": tot, "collisions": collisions,
                "ttc_violations": ttc_viols, "distance": dist,
                "episode_length": steps}

    results_all = {}
    metrics_all = {}
    for policy in ("RL", "Random", "Rule-based"):
        res, hist = evaluate_agent(
            lambda p=policy, ms=800: _run_episode(p, ms),
            agent_type=policy, episodes=episodes)
        results_all[policy] = res
        metrics_all[policy] = hist
        generate_evaluation_plots(hist, agent_type=policy, output_dir=out_dir)

    md = generate_comparison_table(results_all)
    md_path = os.path.join(out_dir, "comparison_table.md")
    with open(md_path, "w") as f:
        f.write(f"# ADAS-RL Evaluation — Stage {stage}\n\n{md}\n")
    print(f"[eval_rtos] Comparison table saved → {md_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="ADAS RL + RTOS GUI")
    p.add_argument("--episodes", type=int, default=NUM_TRAIN_EP,
                   help="Pre-training episodes (default: 200)")
    p.add_argument("--eval", action="store_true",
                   help="Skip training, open in eval mode immediately")
    p.add_argument("--no-gui", action="store_true",
                   help="Headless training only, save plots and exit")
    p.add_argument("--no-rtos", action="store_true",
                   help="Use legacy training loop without RTOS constraints")
    p.add_argument("--save-q", type=str, default="q_table.npy", metavar="PATH",
                   help="Path to save Q-table (default: q_table.npy)")
    p.add_argument("--load-q", type=str, default=None, metavar="PATH",
                   help="Load a pre-trained Q-table")
    # ── Visual / CNN backend ────────────────────────────────────────────
    p.add_argument("--agent", choices=["qtable", "cnn"], default="qtable",
                   help="Agent backend: 'qtable' (default, RTOS-friendly) "
                        "or 'cnn' (DQN on 84x84 RGB frames, CARLA-compatible).")
    p.add_argument("--model-out", type=str, default=CNN_MODEL_BEST, metavar="PATH",
                   help=f"Where to save the best CNN model "
                        f"(default: {CNN_MODEL_BEST}). Used only with --agent cnn.")
    p.add_argument("--model-in", type=str, default=None, metavar="PATH",
                   help="Load existing CNN weights to resume training or for "
                        "interactive eval (--agent cnn).")
    p.add_argument("--eval-only", action="store_true",
                   help="Skip training; run evaluation pipeline (RL vs baselines) and save plots.")
    p.add_argument("--eval-episodes", type=int, default=50,
                   help="Episodes per agent in evaluation pipeline (default: 50)")
    args = p.parse_args()

    # ────────────────────────────────────────────────────────────────────
    # Q-table backend (default — original behaviour, fully unaffected)
    # ────────────────────────────────────────────────────────────────────
    if args.agent == "qtable":
        agent   = QAgent()
        tracker = RTOSMetricsTracker()

        if args.load_q:
            try:
                load_q(agent, args.load_q)
            except FileNotFoundError:
                print(f"[ADAS-RL] WARNING: Q-table not found at '{args.load_q}', training fresh.")

        if args.eval_only:
            if not args.load_q:
                print("[ADAS-RL] --eval-only requires --load-q <path>. Exiting.")
                return
            print(f"[ADAS-RL] Running evaluation pipeline ({args.eval_episodes} eps × 3 policies) …")
            for stg in (1, 2, 3):
                print(f"\n  ── Stage {stg} ──")
                eval_rtos(agent, episodes=args.eval_episodes, stage=stg,
                          out_dir=f"rl_evaluation_plots/stage{stg}")
            print("[ADAS-RL] Evaluation complete. Plots saved to rl_evaluation_plots/")
            return

        if not args.eval and not args.load_q:
            if args.no_rtos:
                train(agent, args.episodes)
            else:
                tracker = train_rtos(agent, args.episodes, tracker)
            save_plots(agent)
            save_csv(agent)
            save_q(agent, args.save_q)
            # Save RTOS metrics plots + CSV
            tracker.plot_rtos_metrics()
            tracker.plot_combined()
            tracker.export_csv()
            print("\n[RTOS] Summary:", tracker.get_summary())
            plot_training_comparison()  # generates training_comparison.png + stage_sr_comparison.png

        if not args.no_gui:
            print("Opening pygame window …  T=train  E=eval  Q=quit")
            run_gui(agent)
        else:
            print("[ADAS-RL] Headless run complete.")
        return

    # ────────────────────────────────────────────────────────────────────
    # CNN / DQN backend
    # ────────────────────────────────────────────────────────────────────
    if not _TORCH_AVAIL:
        print("[ADAS-RL] ERROR: --agent cnn requires PyTorch.\n"
              "          Install with: pip install torch torchvision "
              "--index-url https://download.pytorch.org/whl/cu121")
        sys.exit(1)

    print(f"[ADAS-RL] Backend: CNN [DQN]   episodes={args.episodes}   "
          f"warmup={CNN_WARMUP_STEPS}   batch={BATCH_SIZE}")

    agent = DQNAgent(model_path=args.model_in)

    # Skip the train_cnn() call when --eval is set, OR when the user just
    # wants to play back a pre-trained model interactively (--model-in given).
    # Mirrors the rule used for the Q-table path with --load-q + --eval.
    skip_training = args.eval or (args.model_in is not None)

    if not skip_training:
        train_cnn(agent, args.episodes, model_out=args.model_out)
        save_plots(agent)
        save_csv(agent)
        # Save the final state (in addition to the best-model checkpoint)
        agent.save(CNN_MODEL_FINAL)

    if not args.no_gui:
        print("Opening pygame window …  T=train  E=eval  Q=quit")
        run_gui(agent)
    else:
        print("[ADAS-RL] Headless CNN run complete.")


if __name__ == "__main__":
    main()
