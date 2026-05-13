# ADAS-RL 2.0
### A Three-Stage Reinforcement Learning Framework for Advanced Driver Assistance Systems under RTOS Constraints
**Course:** 23AID312 Reinforcement Learning — Amrita School of Artificial Intelligence, Bengaluru  
**Team 16:** Likhit Hegde (AID23029) · Tejas Raja Bhatt (AID23052) · Eda Manoj Krishna (AID23059)

---

## Overview

ADAS-RL 2.0 is a three-stage RL framework that trains and evaluates autonomous driving agents with progressively increasing complexity — from a lightweight Q-table agent with hard RTOS deadline guarantees, to a visual CNN/DQN agent in a custom 2D simulator, to a full Hybrid DQN agent in the CARLA 3D photorealistic simulator.

| Part | Agent | Environment | Key Feature |
|---|---|---|---|
| 1 | Q-table (2,700 states) | Pygame 2D + RTOS wrapper | 0 deadline misses / 20,000 episodes |
| 2 | CNN/DQN (84×84 frames) | Pygame 2D, 3-stage curriculum | 65% success rate in Stage 2 |
| 3 | Hybrid DQN (CNN + MLP) | CARLA 3D simulator | Visual aliasing resolved via state fusion |

---

## Project Structure

```
.
├── adas_rl_gui.py          # Part 1 & 2: QAgent, DQNAgent, ADASEnv, RTOSADASEnv,
│                           #   train_rtos(), train(), eval_rtos(), run_gui(), CSV logging
├── carla_env.py            # Part 3: CarlaEnvironment wrapper (CARLA Python API)
├── carla_train.py          # Part 3: HybridDQNNet, DQNAgent, ObsNormalizer,
│                           #   FrameStacker, ReplayBuffer, 5-phase curriculum training
├── carla_visual_main.py    # Part 3: CarlaVisualRLLoop orchestrator, RTOS integration,
│                           #   compute_reward(), plot_metrics(), export_csv()
├── rl_visual_agent.py      # VisualRLAgent: Q-table / CNN / Heuristic fallback backends
├── planning_module.py      # PathPlanner: safety shield with confidence gating
├── rtos_tasks.py           # RTOS task definitions (6 tasks: periods, deadlines, callbacks)
├── rtos_shared_state.py    # RTOSSharedState: thread-safe snapshot bus
├── rtos_metrics.py         # RTOSMetricsTracker: per-episode RTOS logging + plots
├── os_scheduler.py         # RTOSScheduler: priority pre-emptive scheduler
├── evaluation.py           # evaluate_agent(), generate_comparison_table() (RL vs baselines)
├── GUI.py                  # Classical PyQt5 ADAS dashboard (rule-based, for visualization)
├── perception_processor.py # Perception pipeline utilities
├── config.py               # Shared constants and configuration
├── requirements.txt        # Python dependencies
├── gen_ppt.py              # Generates ADAS_RL_Presentation.pptx (40 slides)
├── ADAS_Architecture_Diagrams.md  # Mermaid architecture diagrams (all 3 parts)
├── q_table.npy             # Saved Q-table from Part 1 training
├── cnn_model_best.pt       # Best CNN model checkpoint (Part 2/3)
├── cnn_model_final.pt      # Final CNN model checkpoint
├── carla_training_output/  # CARLA training checkpoints and plots
├── rl_evaluation_plots/    # Evaluation plots and comparison tables (stages 1–3)
├── train_rtos_log.csv      # Per-episode training log (Part 1 RTOS)
└── logs/                   # Runtime logs
```

---

## Part 1 — RTOS Q-Agent

**Files:** `adas_rl_gui.py`, `rtos_tasks.py`, `rtos_shared_state.py`, `os_scheduler.py`, `rtos_metrics.py`

### Architecture
- **ADASEnv** — Pygame 2D simulator: ego vehicle, NPC traffic (0/5/15), 3-lane road, TTC computation
- **RTOSADASEnv** — Wraps ADASEnv with a 6-task priority pre-emptive RTOS scheduler

| Task | Period | Hard Deadline | Priority |
|---|---|---|---|
| ControlTask | 20 ms | 25 ms | 1 |
| PlannerTask | 20 ms | 25 ms | 1 |
| SensorTask | 50 ms | 45 ms | 2 |
| PerceptionTask | 100 ms | 80 ms | 3 |
| RLDecisionTask | 100 ms | 120 ms | 3 |
| GUITask | 200 ms | LOW | 5 |

- **RTOSSharedState** — Thread-safe snapshot bus between tasks
- **QAgent** — Q-table: `defaultdict → ndarray[8]`, ε-greedy, Bellman update, clipped ±1000
- **State encoding** — 6 features → 4×5×5×3×3×2 = **2,700 discrete states**
  - speed_bin (4), proximity_bin (5), lane_offset (5), perc_delay_bucket (3), ctrl_lag_bucket (3), dl_miss_flag (2)
- **Reward shaping** — `base_r − 3·stale − 2·ctrl_lag − 1·miss + 1·clean`, clipped [−60, +110]

### 3-Stage Curriculum
| Stage | Episodes | NPC | ε behaviour |
|---|---|---|---|
| 1 | 0–5,999 | 0 | decay 0.9995/step, refresh to 0.20 every 1500 ep |
| 2 | 6,000–13,999 | 5 | hard reset to 0.50 at entry |
| 3 | 14,000–19,999 | 15 | boost to 0.35 at entry |

### Key Result
> **0 deadline misses across all 20,000 training episodes.**  
> Q-table lookup = O(1) dictionary hash — always fits within 18 ms RTOS budget.

### Run
```bash
# Train RTOS Q-agent (20,000 episodes, headless)
python adas_rl_gui.py --episodes 20000 --no-gui --save-q q_table.npy

# Train plain Q-agent (no RTOS, for comparison)
python adas_rl_gui.py --episodes 20000 --no-rtos --no-gui --save-q q_plain.npy

# Interactive GUI with trained model
python adas_rl_gui.py --load-q q_table.npy
# Keys: 1/2/3 = switch stage | E = eval mode | T = train mode | Q = quit
```

---

## Part 2 — Custom GUI + CNN/DQN Agent

**Files:** `adas_rl_gui.py` (DQNAgent class), `rl_gui_simulation.py`

### Architecture
- Same `ADASEnv` as Part 1 with 3-stage curriculum
- **capture_frame()** — crops Pygame surface → `cv2.resize` to 84×84, normalised /255
- **FrameStacker** — stacks 3 temporal frames (t, t−1, t−2) into a single 84×84×3 RGB tensor; R=current, G=previous, B=2 steps ago (encodes implicit motion)
- **DQNNet** — CNN policy network:
  ```
  Input: 84×84×3
  Conv2D(3→32, k=3, p=1) → ReLU → MaxPool(2) → 42×42×32
  Conv2D(32→64, k=3, p=1) → ReLU → MaxPool(2) → 21×21×64
  Conv2D(64→64, k=3, p=1) → ReLU             → 28,224 values
  Flatten → Linear(28224, 256) → LayerNorm(256)
  Linear(256, 8)  →  8 Q-values
  ```
- **ReplayBuffer** — capacity 50,000; random mini-batch sampling (batch=32)
- **Target network** — hard sync every 1,000 steps
- **Training** — Adam lr=1e-4, γ=0.99, MSE loss on Bellman target, ε: 1.0→0.05

### 6-Term Reward Function
| Term | Value |
|---|---|
| Survive | +0.1 / step |
| Speed | +0.4 × (v / v_max) |
| Forward progress | +Δdistance |
| Lane deviation | −0.05 × \|lane_error\| |
| TTC penalty | −6.0 (TTC<2s) / −2.0 (TTC<4s) |
| Collision | −50 (terminal) |
| Success (dist ≥ 800 m) | +500 |

### Run
```bash
# Evaluate with trained model
python adas_rl_gui.py --load-q q_table.npy --eval-only --eval-episodes 50

# Generates: rl_evaluation_plots/stage1,2,3/ + comparison_table.md
```

---

## Part 3 — CARLA Hybrid DQN

**Files:** `carla_train.py`, `carla_visual_main.py`, `carla_env.py`, `rl_visual_agent.py`, `planning_module.py`

### Architecture

#### HybridDQNNet (carla_train.py)
Two-branch fusion network combining visual and kinematic inputs:

```
Visual Branch (CNN):
  Input: B × 3 × 84 × 84
  Conv2D(3→32) → ReLU → MaxPool → 42×42×32
  Conv2D(32→64) → ReLU → MaxPool → 21×21×64
  Conv2D(64→64) → ReLU           → 28,224 values
  Flatten → Linear(28224, 256) → LayerNorm(256)   [256-dim]

State Branch (MLP):
  Input: B × 13  (Welford-normalised)
  Linear(13, 64) → ReLU
  Linear(64, 64) → LayerNorm(64)                  [64-dim]

Fusion Head:
  Concat [256 ∥ 64] = 320-dim
  Linear(320, 128) → ReLU → Linear(128, 7)  →  7 Q-values
```

**Total parameters: ~7.8M**

#### 13-Dimensional Observation Vector
`lane_center_offset`, `heading_error`, `speed_kmh`, `acceleration`, `yaw_rate`, `tl_state_code`, `dist_to_stop`, `last_steer`, `last_throttle`, `last_brake`, `junction_ahead`, `is_off_road`, `steer_oscillation`

#### Double DQN Training
- Online net **selects** next action; target net **evaluates** it (removes overestimation bias)
- **Polyak soft update:** `θ_target = 0.005·θ_online + 0.995·θ_target` every step
- **Loss:** SmoothL1 (Huber) — robust to reward spikes
- **Optimizer:** Adam lr=1e-4, weight_decay=1e-5, gradient clip max_norm=5.0
- **ObsNormalizer:** Welford online running mean/variance — adapts across curriculum phases

#### Safety Shield (PathPlanner)
- Confidence gate: RL action accepted only if confidence ≥ 0.60
- Override → `emergency_brake` on TTC violation
- Same 6-task RTOS runs in `mode=carla`

#### Heuristic Fallback Policy (rl_visual_agent.py)
`VisualRLAgent` selects its inference backend in priority order:
```
Q-table (if loaded) → CNN (if PyTorch + model available) → Heuristic (always available)
```
The heuristic uses centre ROI brightness (40×40% of frame) as a proxy for obstacles:

| Brightness | Action | Confidence |
|---|---|---|
| < 0.20 | emergency_brake | 0.95 |
| < 0.42 | reduce_speed | 0.80 |
| high speed AND < 0.55 | reduce_speed | 0.75 |
| otherwise | maintain_speed | 0.60 |

Latency: sub-1 ms. Ensures valid policy at all times — no GPU, no imports required.

#### 5-Phase Curriculum
| Phase | Episodes | NPC Count | Focus |
|---|---|---|---|
| 1 | 0–49 | 0 | Straight lane, basic driving |
| 2 | 50–149 | 3 | Curves, lane keeping |
| 3 | 150–249 | 5 | Traffic lights, signal obedience |
| 4 | 250–399 | 10 | Lead vehicles, safe following |
| 5 | 400+ | 15 | Full urban, complete policy |

### Run
```bash
# 1. Launch CARLA server first
CarlaUE4.exe

# 2. Train Hybrid DQN (500 episodes)
python carla_train.py --mode train --episodes 500

# 3. Evaluate
python carla_train.py --mode eval --model carla_training_output/carla_dqn_best.pt --episodes 10

# 4. Run visual RL loop with RTOS integration
python carla_visual_main.py --duration 300 --episodes 20 --cnn cnn_model_best.pt
```

---

## Installation

```bash
pip install -r requirements.txt
pip install torch torchvision   # for CNN/DQN agents
# CARLA Python API — see https://carla.readthedocs.io/en/latest/start_quickstart/
```

**requirements.txt covers:** `pygame`, `matplotlib`, `numpy`, `scipy`, `pandas`, `opencv-python`, `scikit-learn`, `PyQt5`, `seaborn`, `networkx`, `pywin32`, `tensorflow>=2.12`

---

## Architecture Diagrams

See `ADAS_Architecture_Diagrams.md` for detailed Mermaid flowcharts and class diagrams for all three parts. Render at [mermaid.live](https://mermaid.live) or in VS Code with the Mermaid extension.

---

## Presentation

`ADAS_RL_Presentation.pptx` — 40-slide Amrita-template presentation. Regenerate with:
```bash
python gen_ppt.py
```

---

## Key Results Summary

| Metric | Value |
|---|---|
| RTOS deadline misses (20,000 episodes) | **0** |
| Stage 1 peak success rate (RTOS agent) | 15–25% |
| Stage 2 peak success rate | **65%** (2,100 ep after transition) |
| Stage 3 success rate | 10–25% (dense traffic) |
| Hybrid DQN loss convergence | ~0.15 → ~0.02 over 500 CARLA episodes |
| RL vs Random vs Rule-based | RL reward >> Rule-based >> Random |

---

## License

See `LICENSE`.
