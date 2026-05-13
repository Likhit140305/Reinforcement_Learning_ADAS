# ADAS RL Architecture Diagrams

Visualize with [Mermaid Live Editor](https://mermaid.live), GitHub, or VS Code + Mermaid extension.

---

## Part 1 — RTOS Q-Agent (`adas_rl_gui.py`, `rtos_tasks.py`, `rtos_shared_state.py`)

### 1a. Episode Data Flow

```mermaid
flowchart TD
    subgraph CURR["3-Stage Curriculum"]
        C1["Stage 1: 0 NPC · ep 0-5999"]
        C2["Stage 2: 5 NPC · ep 6000-13999 · e-reset 0.5"]
        C3["Stage 3: 15 NPC · ep 14000-19999 · e-reset 0.3"]
        C1 --> C2 --> C3
    end

    subgraph SIM["ADASEnv — Pygame 2D"]
        EGO["Ego vehicle: physics, position, speed"]
        NPC["NPC traffic agents"]
        ROAD["3-lane road, lane centers, TTC"]
    end

    subgraph WRAP["RTOSADASEnv — Wrapper"]
        RESET["reset: build 6 tasks, register with RTOSScheduler"]
        RSTEP["rtos_step dt=20ms: scheduler.step then env.step"]
        RSHAPE["Reward shaping: base_r minus 3*stale minus 2*ctrl_lag minus 1*miss plus 1*clean, clipped to -60 to 110"]
    end

    subgraph SCHED["RTOSScheduler — Priority Pre-emptive"]
        CT["ControlTask: P=20ms, HARD DL=25ms, prio 1"]
        PLT["PlannerTask: P=20ms, safety override, prio 1"]
        ST["SensorTask: P=50ms, DL=45ms, prio 2"]
        PERC["PerceptionTask: P=100ms, DL=80ms, prio 3"]
        RLD["RLDecisionTask: P=100ms, DL=120ms, prio 3"]
        GUT["GUITask: P=200ms, LOW, prio 5"]
    end

    SHARED[/"RTOSSharedState — thread-safe snapshot bus"/]

    subgraph ENC["encode_state_rtos — State Discretiser"]
        F1["speed_bin: 4 bins — below 30, 30-60, 60-90, above 90 km/h"]
        F2["proximity_bin: 5 bins — above 200, 120, 70, 30, below 30 m"]
        F3["lane_offset: 5 bins"]
        F4["perc_delay_bucket: 3 — below 30, 30-100, above 100 ms"]
        F5["ctrl_lag_bucket: 3 — below 25, 25-50, above 50 ms"]
        F6["dl_miss_flag: 0 or 1"]
        DIMS["Total: 4x5x5x3x3x2 = 2700 discrete states"]
    end

    subgraph QA["QAgent"]
        QT["Q-Table: defaultdict to ndarray of 8 Q-values per state"]
        QACT["act: epsilon-greedy, argmax Q[s], cooldown lock"]
        QUPD["update: Q[s][a] += alpha * (r + gamma * maxQ[s'] - Q[s][a]), clipped to +-1000"]
        QDEC["decay: epsilon = max(0.01, epsilon * 0.9995)"]
        QT --> QACT --> QUPD --> QDEC
    end

    CURR -->|"set_stage()"| SIM
    SIM --> WRAP
    WRAP -->|"20ms tick"| SCHED
    ST -->|"ego_spd, traffic, lane_center"| SHARED
    PERC -->|"encode_state_rtos result"| SHARED
    RLD -->|"QAgent.act stores pending_action"| SHARED
    CT -->|"apply pending_action"| SIM
    SHARED --> ENC
    ENC --> QA
    RSHAPE -->|"shaped reward"| QA
```

### 1b. Class Relationships

```mermaid
classDiagram
    class ADASEnv {
        +set_stage(stage)
        +reset() tuple
        +step(action) tuple
        -_spawn_npcs()
        -_get_lane_center() float
    }

    class RTOSADASEnv {
        +scheduler : RTOSScheduler
        +rtos_state : RTOSSharedState
        +reset(agent) tuple
        +rtos_step(agent, dt_ms) tuple
        -_pending_action : str
        -_max_consec : int
    }

    class RTOSScheduler {
        +register(task)
        +step(dt_ms)
        +last_tick_missed : bool
        +deadline_misses : int
    }

    class RTOSSharedState {
        +update_sensor(data, vt_ms)
        +update_rl_action(action, conf)
        +snapshot() dict
        +deadline_miss_flag : bool
        +stale_perception : bool
    }

    class QAgent {
        +q : defaultdict
        +epsilon : float
        +act(state) str
        +update(s, a, r, s2, done)
        +decay()
        -_rule_based_policy(state)
    }

    class RTOSTask {
        +name : str
        +priority : int
        +period_ms : float
        +deadline_ms : float
        +exec_time_ms : float
        +callback : Callable
    }

    ADASEnv <|-- RTOSADASEnv : extends
    RTOSADASEnv *-- RTOSScheduler : owns
    RTOSADASEnv *-- RTOSSharedState : owns
    RTOSScheduler o-- RTOSTask : registers 6 tasks
    RTOSSharedState <.. QAgent : reads snapshot
    QAgent ..> RTOSSharedState : writes action
```

---

## Part 2 — Custom GUI + CNN/DQN (`adas_rl_gui.py` visual agent)

### 2a. Training Pipeline

```mermaid
flowchart TD
    subgraph CURR2["3-Stage Curriculum"]
        CS1["Stage 1: 0 NPC · ep 0-5999 · SR 60%+"]
        CS2["Stage 2: 5 NPC · ep 6000-13999 · e-reset 0.3 · SR 65% peak"]
        CS3["Stage 3: 15 NPC · ep 14000-19999 · SR 10-25%"]
        CS1 --> CS2 --> CS3
    end

    subgraph ENV2["ADASEnv — Pygame 2D"]
        SURF["Pygame surface: road, lanes, NPC vehicles, ego"]
        CAP["capture_frame: surfarray crop to road area, cv2.resize to 84x84, divide by 255"]
    end

    subgraph PIPE["Frame Pre-processing"]
        FS["FrameStacker depth=3: stack frames at t, t-1, t-2 into 84x84x3"]
        RB["ReplayBuffer cap=50000: push frame, action, reward, next_frame, done"]
        SAMP["sample batch=32: random mini-batch for training"]
    end

    subgraph NET["DQNNet — Policy Network"]
        IN["Input: 84 x 84 x 3 stacked RGB"]
        C1["Conv2D 3to32, k=3, pad=1 then ReLU then MaxPool2 to 42x42x32"]
        C2["Conv2D 32to64, k=3, pad=1 then ReLU then MaxPool2 to 21x21x64"]
        C3["Conv2D 64to64, k=3, pad=1 then ReLU stays 21x21x64 = 28224 values"]
        FL["Flatten to 28224"]
        FC["Linear 28224 to 256 then LayerNorm 256"]
        QO["Linear 256 to 8 Q-values for 8 actions"]
        IN --> C1 --> C2 --> C3 --> FL --> FC --> QO
    end

    subgraph TARGET["Target Network"]
        TNET["Identical DQNNet weights synced every 1000 steps"]
    end

    subgraph TRAIN["Training Loop"]
        LOSS["MSE Loss: Q_online vs r + gamma * max Q_target"]
        OPT["Adam lr=1e-4, gamma=0.99, epsilon 1.0 to 0.05"]
        TSYNC["Target sync every 1000 steps"]
    end

    subgraph REWARD2["6-Term Reward"]
        R1["plus 0.1 survive · plus 0.4 * v/v_max · plus delta_distance"]
        R2["minus 0.05 * abs lane_error · minus TTC_penalty"]
        R3["minus 50 collision · plus 500 success if distance above 800m"]
    end

    CURR2 -->|"set_stage()"| ENV2
    SURF --> CAP --> FS
    FS --> RB
    RB --> SAMP
    SAMP --> NET
    NET -->|"Q-values"| TRAIN
    TARGET -->|"max Q next state"| TRAIN
    TRAIN -->|"backprop"| NET
    TRAIN -->|"periodic sync"| TARGET
    REWARD2 -->|"r"| RB
```

### 2b. Class Relationships

```mermaid
classDiagram
    class ADASEnv {
        +set_stage(stage)
        +reset() ndarray
        +step(action) tuple
        +render()
    }

    class DQNAgent {
        +online : DQNNet
        +target : DQNNet
        +epsilon : float
        +act(frame, greedy) str
        +train_step(batch) float
        +sync_target()
        +decay_epsilon()
        +save(path)
    }

    class DQNNet {
        +cnn : Sequential
        +head : Linear
        +forward(x) Tensor
    }

    class FrameStacker {
        +depth : int
        +frames : deque
        +push(frame) ndarray
        +reset(frame) ndarray
    }

    class ReplayBuffer {
        +capacity : int
        +push(frame, action, reward, next_frame, done)
        +sample(batch_size) tuple
        +__len__() int
    }

    DQNAgent *-- DQNNet : online net
    DQNAgent *-- DQNNet : target net
    DQNAgent o-- ReplayBuffer : experience replay
    DQNAgent ..> FrameStacker : stacked input
    DQNAgent ..> ADASEnv : acts in env
```

---

## Part 3 — CARLA Hybrid DQN (`carla_train.py` + `carla_visual_main.py`)

### 3a. Full CARLA Pipeline

```mermaid
flowchart TD
    subgraph CARLA["CARLA 3D Simulator — Unreal Engine"]
        WORLD["Town map: roads, junctions, traffic lights"]
        NPCS["NPC vehicles: 0 to 15 by curriculum phase"]
        CAM["RGB camera sensor: 84x84x3 frame per tick"]
        TEL["Vehicle telemetry: speed, steer, throttle, brake, yaw_rate"]
    end

    subgraph OBS["Observation Builder"]
        FRAME["capture_frame: crop, resize 84x84, divide by 255"]
        OBSVEC["get_observation_vector: 13-dim normalised vector"]
        O1["0 lane_center_offset div 3.0"]
        O2["1 heading_error div 45.0"]
        O3["2 speed_kmh div 40.0"]
        O4["3 acceleration div 5.0"]
        O5["4 yaw_rate div 30.0"]
        O6["5 tl_state_code"]
        O7["6 dist_to_stop div 50.0"]
        O8["7-9 last steer throttle brake"]
        O9["10-12 junction_ahead, is_off_road, steer_oscillation"]
        OBSVEC --> O1 & O2 & O3 & O4 & O5 & O6 & O7 & O8 & O9
    end

    subgraph HYBNET["HybridDQNNet"]
        subgraph CNN["Visual Branch — CNN"]
            CI["Input: B x 3 x 84 x 84"]
            CV1["Conv2D 3to32, k=3, p=1 then ReLU then MaxPool to 42x42x32"]
            CV2["Conv2D 32to64, k=3, p=1 then ReLU then MaxPool to 21x21x64"]
            CV3["Conv2D 64to64, k=3, p=1 then ReLU stays 28224 values"]
            CFLT["Flatten then Linear 28224 to 256 then LayerNorm 256"]
            CI --> CV1 --> CV2 --> CV3 --> CFLT
        end

        subgraph MLP["State Branch — MLP"]
            MI["Input: B x 13 via Welford ObsNormalizer"]
            ML1["Linear 13 to 64 then ReLU"]
            ML2["Linear 64 to 64 then ReLU then LayerNorm 64"]
            MI --> ML1 --> ML2
        end

        subgraph FUSE["Fusion Head"]
            CAT["Concat 256 and 64 = 320-dim"]
            FH1["Linear 320 to 128 then ReLU"]
            FH2["Linear 128 to 7 Q-values"]
            CAT --> FH1 --> FH2
        end

        CFLT -->|"256-dim"| CAT
        ML2 -->|"64-dim"| CAT
    end

    subgraph DDQN["Double DQN Training"]
        ONNET["Online Net: selects best next action"]
        TNET["Target Net: evaluates that action"]
        POLYAK["Polyak soft update: tau=0.005 every step"]
        HUBER["SmoothL1 Huber loss"]
        ADAM["Adam lr=1e-4, weight_decay=1e-5"]
        GCLIP["Gradient clip max_norm"]
        ONNET -->|"argmax next Q"| TNET
        TNET -->|"TD target"| HUBER
        HUBER --> ADAM --> GCLIP
        GCLIP -->|"update params"| ONNET
        ONNET -->|"periodic Polyak"| TNET
    end

    subgraph SHIELD["Safety Shield — PathPlanner"]
        GATE["Confidence gate: threshold=0.6"]
        OVER["Override to emergency_brake if TTC violated"]
        RTOS2["6 RTOS tasks: same as Part 1 but mode=carla"]
    end

    subgraph CURR3["5-Phase Curriculum"]
        P1["Phase 1: 0 NPC · ep 0-49"]
        P2["Phase 2: 3 NPC · ep 50-149"]
        P3["Phase 3: 5 NPC · ep 150-249"]
        P4["Phase 4: 10 NPC · ep 250-399"]
        P5["Phase 5: 15 NPC · ep 400+"]
        P1 --> P2 --> P3 --> P4 --> P5
    end

    CARLA -->|"frame + telemetry"| OBS
    OBS -->|"84x84x3"| CNN
    OBS -->|"13-dim obs"| MLP
    FH2 -->|"argmax = action"| SHIELD
    SHIELD -->|"safe action"| CARLA
    FH2 --> DDQN
    CURR3 -->|"NPC count"| CARLA
```

### 3b. Class Relationships

```mermaid
classDiagram
    class DQNAgent {
        +online : HybridDQNNet
        +target : HybridDQNNet
        +epsilon : float
        +train_steps : int
        +act(frame, obs_vec, greedy) str
        +train_step(batch) float
        +sync_target()
        +soft_update_target(tau)
        +decay_epsilon()
        +save(path, normalizer)
    }

    class HybridDQNNet {
        +cnn : Sequential
        +cnn_head : Sequential
        +mlp : Sequential
        +head : Sequential
        +forward(img, obs) Tensor
    }

    class ObsNormalizer {
        +n : int
        +mean : ndarray
        +M2 : ndarray
        +update(obs)
        +normalize(obs) ndarray
        +state_dict() dict
    }

    class ReplayBuffer {
        +capacity : int
        +frames : deque
        +obs_vecs : deque
        +push(frame, obs, action, reward, next_frame, next_obs, done)
        +sample(batch_size) tuple
    }

    class CarlaEnvironment {
        +connect()
        +reset() ndarray
        +tick()
        +get_frame() ndarray
        +get_vehicle_speed_kmh() float
        +get_observation_vector() ndarray
        +apply_action(action)
        +cleanup()
    }

    class CarlaVisualRLLoop {
        +agent : VisualRLAgent
        +env : CarlaEnvironment
        +planner : PathPlanner
        +scheduler : RTOSScheduler
        +rtos_state : RTOSSharedState
        +run(duration, episodes)
        +compute_reward() float
        +plot_metrics()
        +export_csv()
        -_run_cycle() dict
        -_reset_episode() ndarray
    }

    class PathPlanner {
        +plan_with_visual_rl(agent_action, confidence, vehicle)
        +get_visual_safety_metrics() dict
    }

    DQNAgent *-- HybridDQNNet : online net
    DQNAgent *-- HybridDQNNet : target net
    DQNAgent o-- ReplayBuffer : experience replay
    DQNAgent ..> ObsNormalizer : normalises 13-dim obs
    CarlaVisualRLLoop *-- CarlaEnvironment : owns env
    CarlaVisualRLLoop *-- PathPlanner : safety shield
    CarlaVisualRLLoop ..> DQNAgent : inference and training
    CarlaEnvironment ..> HybridDQNNet : provides frame and obs
```
