"""
rl_gui_simulation.py — Standalone RL Training & Demonstration GUI
=================================================================
A self-contained Q-learning demonstration that mirrors the ADAS concepts
from the CARLA pipeline in a lightweight, interpretable 2-D road environment.

INTEGRATION CONCEPT (see also carla_visual_main.py):
  • CARLA pipeline = evaluation environment (complex, photorealistic, ≥50 ms/step)
    – real camera frames, physical collision model, safety-shielded planner
  • This GUI    = training + demonstration environment (simple, interpretable, <1 ms/step)
    – Q-table policy, instant visual feedback, learning curve

Both together demonstrate:
  1. How RL learns a policy (here, Q-table on discrete states)
  2. How that policy is evaluated in a realistic environment (CARLA)

Run:
    pip install pygame matplotlib numpy
    python rl_gui_simulation.py

Keys during demo:
    T → train  |  E → evaluate (greedy)  |  Q → quit
"""

from __future__ import annotations

import random
import time
import sys
from collections import defaultdict, deque
from typing import Optional

import numpy as np
import pygame
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
WINDOW_W, WINDOW_H = 900, 640
FPS               = 30

ROAD_LEFT   = 180
ROAD_RIGHT  = 720
LANE_W      = (ROAD_RIGHT - ROAD_LEFT) // 3      # 180 px per lane
LANE_CENTERS = [ROAD_LEFT + LANE_W // 2 + i * LANE_W for i in range(3)]  # 3 lanes

CAR_W, CAR_H   = 40, 70
OBS_W, OBS_H   = 40, 50
OBS_SPEED       = 3          # pixels per frame (obstacles move down)
CAR_SPEED_PX    = 5          # pixels per step when moving forward

OBSTACLE_INTERVAL = 60       # frames between new obstacles

# Q-learning hyper-parameters
ALPHA         = 0.15
GAMMA         = 0.95
EPSILON_START = 1.0
EPSILON_MIN   = 0.05
EPSILON_DECAY = 0.995        # multiplied each episode

NUM_TRAIN_EP  = 120
MAX_STEPS     = 400          # steps per episode cap

ACTIONS = ["move_left", "move_right", "move_forward", "brake"]
ACTION_IDX = {a: i for i, a in enumerate(ACTIONS)}

# Colours
C_BG         = (20,  20,  30)
C_ROAD       = (50,  50,  60)
C_LANE_LINE  = (200, 200,  80)
C_CAR        = (60, 180, 255)
C_OBS        = (255,  70,  70)
C_TEXT       = (220, 220, 220)
C_PANEL      = (30,  30,  45)
C_GREEN      = (80,  220, 100)
C_RED        = (255,  80,  80)
C_YELLOW     = (255, 210,  50)
C_PURPLE     = (180,  80, 255)
C_GREY       = (120, 120, 140)


# ---------------------------------------------------------------------------
# State encoding
# ---------------------------------------------------------------------------
# State = (distance_bucket, lane_idx)
#   distance_bucket: 0=clear, 1=far (>200px), 2=medium (100-200px), 3=near (<100px)
#   lane_idx: 0=left, 1=center, 2=right

def encode_state(car_lane: int, obstacles: list[dict]) -> tuple[int, int]:
    """Return (dist_bucket, lane_idx) as discrete state."""
    min_dist = 9999
    for obs in obstacles:
        if obs["lane"] == car_lane:
            dist = obs["y"] - 100  # approx car top-y
            if 0 < dist < min_dist:
                min_dist = dist

    if min_dist > 200:
        dist_bucket = 0   # clear
    elif min_dist > 100:
        dist_bucket = 1   # far
    elif min_dist > 50:
        dist_bucket = 2   # medium
    else:
        dist_bucket = 3   # near (danger)

    return (dist_bucket, car_lane)


# ---------------------------------------------------------------------------
# Q-Table agent
# ---------------------------------------------------------------------------
class QAgent:
    """Tabular Q-learning agent.

    State  = (dist_bucket[0-3], lane_idx[0-2])  → 12 states
    Action = 4 discrete moves
    """

    def __init__(self):
        self.q: dict = defaultdict(lambda: np.zeros(len(ACTIONS), dtype=np.float32))
        self.epsilon = EPSILON_START
        self.episode = 0
        self.train_rewards: list[float] = []   # sum of reward per train episode

    # ------------------------------------------------------------------ Q ops
    def get_q(self, state: tuple) -> np.ndarray:
        return self.q[state]

    def best_action(self, state: tuple) -> str:
        idx = int(np.argmax(self.q[state]))
        return ACTIONS[idx]

    def choose_action(self, state: tuple, greedy: bool = False) -> str:
        if not greedy and random.random() < self.epsilon:
            return random.choice(ACTIONS)
        return self.best_action(state)

    def update(self, s, a: str, r: float, s_next, done: bool):
        ai  = ACTION_IDX[a]
        max_next = 0.0 if done else float(np.max(self.q[s_next]))
        td_target = r + GAMMA * max_next
        self.q[s][ai] += ALPHA * (td_target - self.q[s][ai])

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)


# ---------------------------------------------------------------------------
# Environment (pure Python, no CARLA)
# ---------------------------------------------------------------------------
class RoadEnv:
    """
    Lightweight 2-D road environment for Q-table training.

    Parallels the CARLA evaluation environment in structure:
      reset() → returns initial state
      step(action) → (next_state, reward, done, info)

    Reward design matches carla_visual_main.compute_reward():
      +1  forward motion
      +2  safe unobstructed forward motion
      -1  braking when not needed
      -10 collision
    """

    def __init__(self):
        self.car_lane  = 1      # 0=left, 1=center, 2=right
        self.car_y     = WINDOW_H - 120
        self.obstacles: list[dict] = []
        self.step_count = 0
        self.frame_count = 0

    def reset(self) -> tuple:
        self.car_lane   = 1
        self.car_y      = WINDOW_H - 120
        self.obstacles  = []
        self.step_count = 0
        self.frame_count = 0
        return encode_state(self.car_lane, self.obstacles)

    def _spawn_obstacle(self):
        lane = random.randint(0, 2)
        self.obstacles.append({"lane": lane, "y": -OBS_H})

    def step(self, action: str) -> tuple[tuple, float, bool, dict]:
        self.step_count += 1
        prev_lane = self.car_lane

        # Apply action
        if action == "move_left":
            self.car_lane = max(0, self.car_lane - 1)
        elif action == "move_right":
            self.car_lane = min(2, self.car_lane + 1)
        elif action == "brake":
            pass   # car doesn't move forward
        # "move_forward": nothing to update (obstacles approach)

        # Advance obstacles
        for obs in self.obstacles:
            obs["y"] += OBS_SPEED

        # Spawn new obstacle periodically
        self.frame_count += 1
        if self.frame_count % OBSTACLE_INTERVAL == 0:
            self._spawn_obstacle()

        # Remove obstacles that passed off screen
        self.obstacles = [o for o in self.obstacles if o["y"] < WINDOW_H + OBS_H]

        # Collision detection
        car_cx = LANE_CENTERS[self.car_lane]
        car_top = self.car_y
        collision = False
        for obs in self.obstacles:
            obs_cx = LANE_CENTERS[obs["lane"]]
            if abs(obs_cx - car_cx) < (CAR_W + OBS_W) // 2:
                if abs(obs["y"] + OBS_H // 2 - car_top) < (CAR_H + OBS_H) // 2:
                    collision = True
                    break

        # Reward
        reward = 0.0
        if collision:
            reward -= 10.0
            done = True
        elif action == "move_forward":
            # Check if lane is clear ahead
            clear = all(
                o["lane"] != self.car_lane or o["y"] < 0 or o["y"] - car_top > 120
                for o in self.obstacles
            )
            reward += 2.0 if clear else 1.0   # bonus for safely moving forward
        elif action == "brake":
            # Only useful if danger is imminent
            state = encode_state(self.car_lane, self.obstacles)
            if state[0] >= 3:
                reward += 0.5   # correct emergency brake
            else:
                reward -= 1.0   # unnecessary braking
        else:
            # Lane change — penalise if not needed
            state = encode_state(prev_lane, self.obstacles)
            if state[0] < 2:
                reward -= 0.5   # unnecessary lane change

        done = collision or self.step_count >= MAX_STEPS
        next_state = encode_state(self.car_lane, self.obstacles)
        return next_state, reward, done, {"collision": collision}


# ---------------------------------------------------------------------------
# Headless training (no pygame, fast)
# ---------------------------------------------------------------------------
def train_agent(agent: QAgent) -> None:
    """Run NUM_TRAIN_EP episodes without rendering."""
    env = RoadEnv()
    print(f"\n[RL-GUI] Training for {NUM_TRAIN_EP} episodes …")

    for ep in range(NUM_TRAIN_EP):
        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            action = agent.choose_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

        agent.train_rewards.append(total_reward)
        agent.decay_epsilon()
        agent.episode += 1

        if (ep + 1) % 20 == 0:
            recent = np.mean(agent.train_rewards[-20:])
            print(
                f"  ep {ep+1:>4}/{NUM_TRAIN_EP}  "
                f"ε={agent.epsilon:.3f}  "
                f"avg_reward(last20)={recent:>+7.1f}"
            )

    print("[RL-GUI] Training complete.\n")


# ---------------------------------------------------------------------------
# Save training curve plot
# ---------------------------------------------------------------------------
def save_training_plot(agent: QAgent, path: str = "rl_gui_training_curve.png") -> None:
    rewards = np.array(agent.train_rewards)
    smoothed = np.convolve(rewards, np.ones(10) / 10, mode="valid")
    eps = np.arange(1, len(rewards) + 1)
    smooth_eps = eps[len(eps) - len(smoothed):]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Q-Learning Training Curve (rl_gui_simulation)", fontsize=13)

    ax1.plot(eps, rewards, color="lightgray", alpha=0.7, linewidth=0.8, label="Raw")
    ax1.plot(smooth_eps, smoothed, color="#1f77b4", linewidth=2, label="Moving Avg (10)")
    ax1.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax1.set_title("Reward vs Episode")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Total Reward")
    ax1.legend()

    # Epsilon decay overlay
    epsilons = [max(EPSILON_MIN, EPSILON_START * EPSILON_DECAY ** i) for i in range(NUM_TRAIN_EP)]
    ax2.plot(eps, epsilons, color="#ff7f0e", linewidth=2)
    ax2.set_title("Exploration (ε) Decay")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Epsilon")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[RL-GUI] Training plot saved → {path}")


# ---------------------------------------------------------------------------
# Pygame renderer helpers
# ---------------------------------------------------------------------------
def draw_road(surf: pygame.Surface) -> None:
    surf.fill(C_BG)
    pygame.draw.rect(surf, C_ROAD, (ROAD_LEFT, 0, ROAD_RIGHT - ROAD_LEFT, WINDOW_H))

    # Lane dividers (dashed)
    for x in [ROAD_LEFT + LANE_W, ROAD_LEFT + 2 * LANE_W]:
        for y in range(0, WINDOW_H, 40):
            pygame.draw.rect(surf, C_LANE_LINE, (x - 2, y, 4, 20))

    # Kerbs
    pygame.draw.rect(surf, (80, 80, 80), (ROAD_LEFT - 10, 0, 10, WINDOW_H))
    pygame.draw.rect(surf, (80, 80, 80), (ROAD_RIGHT, 0, 10, WINDOW_H))


def draw_car(surf: pygame.Surface, lane: int, car_y: int, colour=C_CAR) -> None:
    cx = LANE_CENTERS[lane]
    rect = pygame.Rect(cx - CAR_W // 2, car_y - CAR_H // 2, CAR_W, CAR_H)
    pygame.draw.rect(surf, colour, rect, border_radius=8)
    # Windshield
    ws = pygame.Rect(cx - CAR_W // 2 + 6, car_y - CAR_H // 2 + 8, CAR_W - 12, 20)
    pygame.draw.rect(surf, (160, 230, 255), ws, border_radius=4)


def draw_obstacles(surf: pygame.Surface, obstacles: list[dict]) -> None:
    for obs in obstacles:
        cx = LANE_CENTERS[obs["lane"]]
        rect = pygame.Rect(cx - OBS_W // 2, obs["y"] - OBS_H // 2, OBS_W, OBS_H)
        pygame.draw.rect(surf, C_OBS, rect, border_radius=6)


def draw_panel(
    surf: pygame.Surface,
    font: pygame.font.Font,
    big_font: pygame.font.Font,
    mode: str,
    episode: int,
    step: int,
    reward: float,
    total_reward: float,
    action: str,
    epsilon: float,
    q_vals: Optional[np.ndarray],
    collision: bool,
) -> None:
    # Side panel background
    pygame.draw.rect(surf, C_PANEL, (0, 0, ROAD_LEFT - 10, WINDOW_H))
    pygame.draw.rect(surf, C_PANEL, (ROAD_RIGHT + 10, 0, WINDOW_W - ROAD_RIGHT - 10, WINDOW_H))

    def text(txt, x, y, colour=C_TEXT, f=None):
        f = f or font
        surf.blit(f.render(txt, True, colour), (x, y))

    # Left panel
    text("RL ADAS  GUI", 10, 10, C_YELLOW, big_font)
    text(f"Mode: {mode}", 10, 50, C_GREEN if mode == "TRAIN" else C_PURPLE)
    text(f"Episode: {episode}", 10, 80)
    text(f"Step:    {step}", 10, 105)
    text(f"ε = {epsilon:.3f}", 10, 130, C_YELLOW)

    y = 170
    text("─── Reward ───", 10, y, C_GREY); y += 25
    col = C_GREEN if reward >= 0 else C_RED
    text(f"Step:  {reward:>+6.1f}", 10, y, col); y += 22
    text(f"Total: {total_reward:>+7.1f}", 10, y, C_YELLOW if total_reward >= 0 else C_RED); y += 30

    text("─── Action ───", 10, y, C_GREY); y += 25
    text(action[:16], 10, y, C_GREEN); y += 30

    if collision:
        text("💥 COLLISION", 10, y, C_RED); y += 25

    # Q-values
    if q_vals is not None:
        y += 10
        text("─── Q-values ──", 10, y, C_GREY); y += 25
        for i, a in enumerate(ACTIONS):
            bar_w = int(abs(q_vals[i]) * 6)
            bar_w = min(bar_w, 120)
            col = C_GREEN if q_vals[i] >= 0 else C_RED
            pygame.draw.rect(surf, col, (10, y + 4, bar_w, 10))
            text(f"{a[:10]:10} {q_vals[i]:>+5.1f}", 10, y + 16, C_TEXT); y += 36

    # Right panel — integration note
    rx = ROAD_RIGHT + 15
    text("INTEGRATION", rx, 10, C_YELLOW, big_font)
    note_lines = [
        "CARLA  = complex",
        "evaluation env",
        "(photorealistic,",
        " ≥50ms/step)",
        "",
        "This GUI = training",
        "+ demonstration",
        "(Q-table, <1ms)",
        "",
        "Keys:",
        "  T → Train",
        "  E → Evaluate",
        "  Q → Quit",
    ]
    for i, line in enumerate(note_lines):
        text(line, rx, 50 + i * 22, C_TEXT)


# ---------------------------------------------------------------------------
# Main pygame loop
# ---------------------------------------------------------------------------
def run_pygame(agent: QAgent) -> None:
    pygame.init()
    surf = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    pygame.display.set_caption("RL ADAS — Training & Evaluation Demo")
    clock = pygame.time.Clock()

    font     = pygame.font.SysFont("consolas", 14)
    big_font = pygame.font.SysFont("consolas", 18, bold=True)

    env     = RoadEnv()
    state   = env.reset()
    mode    = "IDLE"    # IDLE | TRAIN | EVAL
    episode = agent.episode
    step    = 0
    step_reward      = 0.0
    episode_reward   = 0.0
    last_action      = "—"
    collision_flag   = False

    # Visual frame rate limiter for training (render every N RL steps)
    RENDER_EVERY = 3

    running = True
    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                elif event.key == pygame.K_t and mode != "TRAIN":
                    print("[RL-GUI] Switching to TRAIN mode")
                    agent.epsilon = max(agent.epsilon, 0.3)   # restore some exploration
                    mode = "TRAIN"
                    state = env.reset()
                    episode += 1
                    step = 0
                    episode_reward = 0.0
                    collision_flag = False
                elif event.key == pygame.K_e and mode != "EVAL":
                    print("[RL-GUI] Switching to EVAL (greedy) mode")
                    mode = "EVAL"
                    state = env.reset()
                    episode += 1
                    step = 0
                    episode_reward = 0.0
                    collision_flag = False

        if mode in ("TRAIN", "EVAL"):
            greedy = (mode == "EVAL")
            action = agent.choose_action(state, greedy=greedy)
            next_state, reward, done, info = env.step(action)

            if mode == "TRAIN":
                agent.update(state, action, reward, next_state, done)

            state         = next_state
            step_reward   = reward
            episode_reward += reward
            last_action   = action
            step         += 1
            collision_flag = info["collision"]

            if done:
                if mode == "TRAIN":
                    agent.train_rewards.append(episode_reward)
                    agent.decay_epsilon()
                    print(
                        f"[RL-GUI] ep={episode:>4}  steps={step:>4}  "
                        f"reward={episode_reward:>+7.1f}  ε={agent.epsilon:.3f}"
                    )
                state = env.reset()
                episode += 1
                step = 0
                episode_reward = 0.0
                collision_flag = False

        # --- Render ---
        draw_road(surf)
        draw_obstacles(surf, env.obstacles)
        draw_car(surf, env.car_lane, env.car_y)

        q_vals = agent.get_q(encode_state(env.car_lane, env.obstacles))
        draw_panel(
            surf, font, big_font,
            mode     = mode,
            episode  = episode,
            step     = step,
            reward   = step_reward,
            total_reward = episode_reward,
            action   = last_action,
            epsilon  = agent.epsilon,
            q_vals   = q_vals,
            collision = collision_flag,
        )

        pygame.display.flip()

    pygame.quit()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    agent = QAgent()

    print("=" * 62)
    print("  RL ADAS — Standalone Q-Learning Demo")
    print("  (headless pre-training + pygame visualisation)")
    print("=" * 62)

    # Pre-train before opening the GUI so the policy is already useful
    train_agent(agent)
    save_training_plot(agent)

    print("\nOpening pygame window …")
    print("  T = switch to training mode (exploration)")
    print("  E = switch to eval mode (greedy policy)")
    print("  Q = quit\n")

    run_pygame(agent)


if __name__ == "__main__":
    main()
