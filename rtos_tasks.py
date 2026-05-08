"""
rtos_tasks.py — RTOS Task Handler Factories for ADAS
=====================================================
Defines all six standard ADAS RTOS task callbacks and the factories
that wire them into RTOSTask objects with correct periods / deadlines.

Task hierarchy (priority order, lower = higher priority)
──────────────────────────────────────────────────────
  1  Control Task       (P=20ms,  HARD deadline 25ms)
  1  Planner Task       (P=20ms,  HIGH priority — safety override)
  2  Sensor Task        (P=50ms)
  3  Perception Task    (P=100ms, simulated 10–30ms processing)
  3  RL Decision Task   (P=100ms)
  5  GUI Task           (P=200ms, LOW priority)

Design invariant
────────────────
- Tasks do NOT call each other.
- All inter-task data passes through RTOSSharedState.
- RL agent does NOT modify scheduler — it only provides an action.

Usage
──────
    state   = RTOSSharedState()
    agent   = QAgent()          # or VisualRLAgent
    env     = ADASEnv()         # or CarlaEnvironment proxy

    tasks   = build_task_set(agent, env, state, rtos_cfg, mode="gui")
    for task in tasks:
        scheduler.register(task)
"""

from __future__ import annotations

import random
import time
from typing import Any, Callable, Optional

from os_scheduler import RTOSTask
from rtos_shared_state import RTOSSharedState
from config import SYSTEM_CONFIG

_RC = SYSTEM_CONFIG.get("rtos", {})


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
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

def _perc_delay_bucket(delay_ms: float) -> int:
    """0=fresh (<30ms), 1=stale (30–100ms), 2=very stale (>100ms)."""
    if delay_ms < 30:  return 0
    if delay_ms < 100: return 1
    return 2

def _control_lag_bucket(lag_ms: float) -> int:
    """0=timely (<25ms), 1=delayed (25–50ms), 2=critical (>50ms)."""
    if lag_ms < 25:  return 0
    if lag_ms < 50:  return 1
    return 2

def _rel_speed_bucket(rs: float) -> int:
    """0=much slower, 1=slightly slower, 2=slightly faster, 3=much faster"""
    if rs <= -15: return 0
    if rs <= 0:   return 1
    if rs <= 15:  return 2
    return 3


# ─────────────────────────────────────────────────────────────────────────────
# Task 1 — Sensor Task  (P=50ms, prio=2)
# ─────────────────────────────────────────────────────────────────────────────

def make_sensor_task(
    state: RTOSSharedState,
    env_proxy: Any,                 # ADASEnv (gui) or CarlaEnvProxy (carla)
    mode: str = "gui",
) -> RTOSTask:
    """
    Reads raw environment data and writes into shared state.
    GUI mode:   reads ADASEnv.lane, traffic, ego_spd
    CARLA mode: reads CarlaEnvProxy speed + frame placeholder
    """
    def _sensor_cb(vt_ms: float) -> None:
        if mode == "gui":
            # Extract left_free and right_free using the user's logic
            left_free = 1
            right_free = 1
            from adas_rl_gui import EGO_Y, LANE_W
            for t in env_proxy.traffic:
                dy = t["y"] - EGO_Y
                dx = t["x"] - env_proxy.ego_x
                if abs(dy) < 150:
                    if -LANE_W * 1.5 < dx < -LANE_W * 0.5:
                        left_free = 0
                    elif LANE_W * 0.5 < dx < LANE_W * 1.5:
                        right_free = 0
            
            if env_proxy.target_offset <= -LANE_W:
                left_free = 0
            if env_proxy.target_offset >= LANE_W:
                right_free = 0

            front_dist, front_spd = _get_front_info(env_proxy)
            data = {
                "front_dist":  front_dist,
                "front_speed": front_spd,
                "ego_speed":   env_proxy.ego_spd,
                "ego_x":       env_proxy.ego_x,
                "lane_center": env_proxy._get_lane_center(env_proxy.distance_travelled),
                "left_free":   left_free,
                "right_free":  right_free
            }
        else:
            # CARLA mode: env_proxy exposes get_vehicle_speed_kmh()
            data = {
                "front_dist":  9999.0,      # CARLA doesn't expose this directly
                "front_speed": 40.0,
                "ego_speed":   env_proxy.get_vehicle_speed_kmh()
                               if hasattr(env_proxy, "get_vehicle_speed_kmh") else 60.0,
                "ego_x":       0.0,         # Assume centered in CARLA for RL (controlled by path planner)
                "lane_center": 0.0,
                "left_free":   1,
                "right_free":  1
            }
        state.update_sensor(data, vt_ms)

    return RTOSTask(
        priority     = _RC.get("sensor_priority", 2),
        name         = "SensorTask",
        period_ms    = _RC.get("sensor_period_ms", 50.0),
        deadline_ms  = _RC.get("sensor_period_ms", 50.0) * 0.9,
        exec_time_ms = _RC.get("sensor_exec_ms", 2.0),
        callback     = _sensor_cb,
    )


def _get_front_info(env) -> tuple[float, float]:
    """Extract nearest front obstacle distance and speed from ADASEnv."""
    try:
        from adas_rl_gui import EGO_Y, CAR_W, TFC_H
        dist = 9999.0
        spd = 40.0
        for t in env.traffic:
            dx = abs(t["x"] - env.ego_x)
            dy = t["y"] - EGO_Y
            if dx < CAR_W * 1.5 and dy < 0:
                if abs(dy) < dist:
                    dist = abs(dy)
                    spd = t.get("spd", 40.0)
        return dist, spd
    except Exception:
        return 9999.0, 40.0


# ─────────────────────────────────────────────────────────────────────────────
# Task 2 — Perception Task  (P=100ms, prio=3)
# ─────────────────────────────────────────────────────────────────────────────

def make_perception_task(
    state: RTOSSharedState,
    mode: str = "gui",
) -> RTOSTask:
    """
    Reads sensor data and produces an encoded perception state.
    Simulates a 10–30 ms processing delay (already baked into exec_time
    via RTOSTask.simulate_exec() which adds extra for 'perception').
    """
    def _perception_cb(vt_ms: float) -> None:
        t0 = time.perf_counter()

        snap = state.snapshot()
        sd   = snap["sensor_data"]

        front_dist = sd.get("front_dist", 9999.0)
        front_spd  = sd.get("front_speed", 40.0)
        ego_spd    = sd.get("ego_speed",  60.0)
        ego_x      = sd.get("ego_x", 0.0)
        lane_center = sd.get("lane_center", 0.0)
        left_free  = sd.get("left_free", 1)
        right_free = sd.get("right_free", 1)
        
        offset = ego_x - lane_center
        rel_speed = ego_spd - front_spd

        # 9-field state synchronization with adas_rl_gui.py
        encoded = (
            _speed_bucket(ego_spd),
            _dist_bucket(front_dist),
            _offset_bucket(offset),
            _rel_speed_bucket(rel_speed),
            left_free,
            right_free,
            _perc_delay_bucket(snap['perception_delay_ms']),
            _control_lag_bucket(snap['time_since_control_ms']),
            int(snap['deadline_miss_flag'])
        )

        delay_ms = (time.perf_counter() - t0) * 1000.0
        state.update_perception(encoded, delay_ms, vt_ms)

    return RTOSTask(
        priority     = _RC.get("perception_priority", 3),
        name         = "PerceptionTask",
        period_ms    = _RC.get("perception_period_ms", 100.0),
        deadline_ms  = _RC.get("perception_deadline_ms", 120.0),
        exec_time_ms = _RC.get("perception_exec_ms", 20.0),
        callback     = _perception_cb,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Task 3 — RL Decision Task  (P=100ms, prio=3)
# ─────────────────────────────────────────────────────────────────────────────

def make_rl_decision_task(
    state: RTOSSharedState,
    agent: Any,                     # QAgent (gui) or VisualRLAgent (carla)
    mode: str = "gui",
    greedy: bool = False,
) -> RTOSTask:
    """
    Reads the latest perception state and runs RL inference.
    GUI:   QAgent.act(state_tuple)
    CARLA: VisualRLAgent.get_action(frame, aux)

    greedy controls exploration (True in eval/CARLA, False during training).
    """
    def _rl_cb(vt_ms: float) -> None:
        snap  = state.snapshot()
        perc  = snap.get("perception_state")

        if mode == "gui":
            if perc is not None:
                action = agent.act(perc, greedy=greedy)
            else:
                action = "maintain_speed"
            confidence = 1.0 if greedy else agent.epsilon
            state.update_rl_action(action, confidence)

        else:   # CARLA mode: use latest frame stored in state
            frame      = snap["sensor_data"].get("frame")
            speed_kmh  = snap["sensor_data"].get("ego_speed", 50.0)
            if frame is not None:
                action, confidence = agent.get_action(
                    frame, aux={"speed": speed_kmh}
                )
            else:
                action, confidence = "maintain_speed", 0.5
            state.update_rl_action(action, confidence)

    return RTOSTask(
        priority     = _RC.get("rl_priority", 3),
        name         = "RLDecisionTask",
        period_ms    = _RC.get("rl_period_ms", 100.0),
        deadline_ms  = _RC.get("rl_deadline_ms", 120.0),
        exec_time_ms = _RC.get("rl_exec_ms", 3.0),
        callback     = _rl_cb,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Task 4 — Planner / Safety Task  (P=20ms, prio=1  HIGH)
# ─────────────────────────────────────────────────────────────────────────────

def make_planner_task(
    state: RTOSSharedState,
    mode: str = "gui",
    carla_planner: Optional[Any] = None,  # PathPlanner instance for CARLA
) -> RTOSTask:
    """
    Safety override layer.  Reads RL action from shared state, applies
    rules-based checks, and writes the validated safe action back.

    GUI mode:   simplified rule set (no PathPlanner dependency)
    CARLA mode: delegates to PathPlanner.plan_with_visual_rl()
    """
    def _planner_cb(vt_ms: float) -> None:
        snap        = state.snapshot()
        rl_action   = snap["latest_rl_action"]
        sd          = snap["sensor_data"]
        front_dist  = sd.get("front_dist", 9999.0)
        ego_spd     = sd.get("ego_speed",  60.0)
        left_free   = sd.get("left_free",  True)
        right_free  = sd.get("right_free", True)

        override = False
        safe_action = rl_action

        if mode == "gui":
            # ── GUI safety rules ───────────────────────────────────────────────
            # 1. Emergency brake if obstacle in front (increased safety margin)
            if front_dist < 100 and rl_action in ("maintain_speed", "accelerate"):
                safe_action = "brake"
                override = True
            # 2. Block lane changes when adjacent lane occupied
            elif rl_action == "change_lane_left" and not left_free:
                safe_action = "maintain_speed"
                override = True
            elif rl_action == "change_lane_right" and not right_free:
                safe_action = "maintain_speed"
                override = True
            # 3. Speed cap
            elif rl_action == "accelerate" and ego_spd >= 110:
                safe_action = "maintain_speed"
                override = True

        else:
            # ── CARLA mode: PathPlanner delegates ─────────────────────────────
            if carla_planner is not None:
                try:
                    from Vehicle_State import VehicleState
                    from planning_module import PerceptionStub
                    vs   = VehicleState(); vs.speed = ego_spd
                    stub = PerceptionStub.from_carla_state(ego_spd)
                    conf = snap.get("rl_confidence", 0.6)
                    plan, _, gating = carla_planner.plan_with_visual_rl(
                        perception_output    = stub,
                        vehicle_state        = vs,
                        rl_action            = rl_action,
                        image_confidence     = conf,
                        confidence_threshold = 0.6,
                    )
                    safe_action = plan.action
                    override    = (gating != "ACCEPTED")
                except Exception:
                    pass  # fall through to RL action unchanged

        state.update_safe_action(safe_action, override)

    return RTOSTask(
        priority     = _RC.get("planner_priority", 1),
        name         = "PlannerTask",
        period_ms    = _RC.get("planner_period_ms", 20.0),
        deadline_ms  = _RC.get("control_deadline_ms", 25.0),
        exec_time_ms = _RC.get("planner_exec_ms", 2.0),
        callback     = _planner_cb,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Task 5 — Control Task  (P=20ms, prio=1  CRITICAL)
# ─────────────────────────────────────────────────────────────────────────────

def make_control_task(
    state: RTOSSharedState,
    env_proxy: Any,
    mode: str = "gui",
    action_applier: Optional[Callable[[str], None]] = None,
) -> RTOSTask:
    """
    Applies the safety-validated action to the vehicle.
    DEADLINE-CRITICAL: must meet control_deadline_ms.

    GUI mode:   stores the action so ADASEnv.step() can pick it up
    CARLA mode: calls env.apply_action()
    action_applier: optional override (used by GUI to inject action)
    """
    def _control_cb(vt_ms: float) -> None:
        snap        = state.snapshot()
        safe_action = snap["latest_safe_action"]

        if action_applier is not None:
            action_applier(safe_action)
        elif mode == "carla":
            if hasattr(env_proxy, "apply_action"):
                env_proxy.apply_action(safe_action)

        state.update_control(vt_ms)

    return RTOSTask(
        priority     = _RC.get("control_priority", 1),
        name         = "ControlTask",
        period_ms    = _RC.get("control_period_ms", 20.0),
        deadline_ms  = _RC.get("control_deadline_ms", 25.0),
        exec_time_ms = _RC.get("control_exec_ms", 1.5),
        callback     = _control_cb,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Task 6 — GUI / Visualization Task  (P=200ms, prio=5  LOW)
# ─────────────────────────────────────────────────────────────────────────────

def make_gui_task(
    state: RTOSSharedState,
    on_tick: Optional[Callable[[dict], None]] = None,
) -> RTOSTask:
    """
    Low-priority display/logging task.
    Calls on_tick(snapshot) if provided; otherwise just snapshots state.
    """
    def _gui_cb(vt_ms: float) -> None:
        snap = state.snapshot()
        if on_tick is not None:
            try:
                on_tick(snap)
            except Exception:
                pass

    return RTOSTask(
        priority     = _RC.get("gui_priority", 5),
        name         = "GUITask",
        period_ms    = _RC.get("gui_period_ms", 200.0),
        deadline_ms  = _RC.get("gui_period_ms", 200.0),  # soft — always passes
        exec_time_ms = _RC.get("gui_exec_ms", 4.0),
        callback     = _gui_cb,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Convenience factory — build all 6 tasks at once
# ─────────────────────────────────────────────────────────────────────────────

def build_task_set(
    agent: Any,
    env_proxy: Any,
    state: RTOSSharedState,
    mode: str = "gui",
    greedy: bool = False,
    carla_planner: Optional[Any] = None,
    action_applier: Optional[Callable[[str], None]] = None,
    gui_tick_cb: Optional[Callable[[dict], None]] = None,
) -> list[RTOSTask]:
    """
    Build and return all six ADAS RTOS tasks ready for registration.

    Parameters
    ──────────
    agent          : QAgent | VisualRLAgent
    env_proxy      : ADASEnv | CarlaEnvironment (or compatible duck-type)
    state          : RTOSSharedState  (shared by all tasks)
    mode           : "gui" or "carla"
    greedy         : if True, RL acts deterministically (eval / CARLA)
    carla_planner  : PathPlanner instance (CARLA mode only)
    action_applier : callable(action: str) → called by ControlTask in GUI mode
    gui_tick_cb    : callable(snapshot: dict) → called by GUITask each tick
    """
    return [
        make_sensor_task(state, env_proxy, mode),
        make_perception_task(state, mode),
        make_rl_decision_task(state, agent, mode, greedy),
        make_planner_task(state, mode, carla_planner),
        make_control_task(state, env_proxy, mode, action_applier),
        make_gui_task(state, gui_tick_cb),
    ]
