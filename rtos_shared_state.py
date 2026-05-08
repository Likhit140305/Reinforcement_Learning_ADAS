"""
rtos_shared_state.py — RTOS Shared Task Memory
===============================================
All six RTOS tasks communicate exclusively through this object.
No task calls another task directly — this enforces the RTOS
message-passing / shared-memory model.

Thread safety: RTOSSharedState uses a threading.Lock internally so
it is safe to use from both the simulated-time GUI path and the
real-time CARLA path (where tasks may be dispatched from threads).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# RTOSSharedState
# ─────────────────────────────────────────────────────────────────────────────

class RTOSSharedState:
    """
    Central shared-memory block for RTOS inter-task communication.

    Field groups
    ────────────
    Sensor Task writes:
        sensor_data         — raw environment readings
        sensor_timestamp_ms — virtual time of last sensor update

    Perception Task writes:
        perception_state    — encoded / processed scene state
        perception_delay_ms — actual execution time of last perception run
        perception_timestamp_ms — virtual time of last perception update

    RL Decision Task writes:
        latest_rl_action    — raw action chosen by RL agent

    Planner Task writes:
        latest_safe_action  — safety-validated action (may override RL)
        planner_override    — True if planner changed the RL action

    Control Task writes:
        control_timestamp_ms    — virtual time of last control update
        time_since_control_ms   — gap between planner output & control apply

    RTOS Scheduler writes:
        deadline_miss_flag      — True if ANY task missed deadline this tick
        consecutive_misses      — count of consecutive ticks with a miss
        queue_backlog           — number of tasks that ran late this tick
        stale_perception        — True if perception data older than threshold
        last_task_name          — name of the most recently executed task
    """

    def __init__(self, staleness_threshold_ms: float = 150.0):
        self._lock = threading.Lock()
        self._staleness_threshold_ms = staleness_threshold_ms

        # ── Sensor ────────────────────────────────────────────────────────────
        self.sensor_data: dict = {
            "front_dist": 9999.0,   # distance to nearest obstacle ahead (px)
            "ego_speed":  60.0,     # ego speed (km/h)
            "lane":       1,        # current lane (0/1/2)
            "left_free":  True,
            "right_free": True,
            "traffic":    [],       # raw traffic list (GUI) or placeholder (CARLA)
        }
        self.sensor_timestamp_ms: float = 0.0

        # ── Perception ────────────────────────────────────────────────────────
        self.perception_state: Optional[tuple] = None  # encoded state tuple
        self.perception_delay_ms: float = 0.0
        self.perception_timestamp_ms: float = 0.0

        # ── RL Decision ───────────────────────────────────────────────────────
        self.latest_rl_action: str = "maintain_speed"
        self.rl_confidence: float  = 0.5

        # ── Planner / Safety ──────────────────────────────────────────────────
        self.latest_safe_action: str = "maintain_speed"
        self.planner_override: bool  = False

        # ── Control ───────────────────────────────────────────────────────────
        self.control_timestamp_ms: float = 0.0
        self.time_since_control_ms: float = 0.0

        # ── RTOS health ───────────────────────────────────────────────────────
        self.deadline_miss_flag: bool   = False
        self.consecutive_misses: int    = 0
        self.queue_backlog: int         = 0
        self.stale_perception: bool     = False
        self.last_task_name: str        = ""

        # ── Episode-level accumulators (reset each episode) ───────────────────
        self.ep_deadline_misses: int        = 0
        self.ep_control_latencies: list[float] = []
        self.ep_perception_delays: list[float] = []

    # ── Thread-safe accessors ─────────────────────────────────────────────────

    def update_sensor(self, data: dict, virtual_time_ms: float) -> None:
        with self._lock:
            self.sensor_data.update(data)
            self.sensor_timestamp_ms = virtual_time_ms

    def update_perception(self, state: tuple, delay_ms: float,
                          virtual_time_ms: float) -> None:
        with self._lock:
            self.perception_state       = state
            self.perception_delay_ms    = delay_ms
            self.perception_timestamp_ms = virtual_time_ms
            self.ep_perception_delays.append(delay_ms)

    def update_rl_action(self, action: str, confidence: float = 0.5) -> None:
        with self._lock:
            self.latest_rl_action = action
            self.rl_confidence    = confidence

    def update_safe_action(self, action: str, override: bool) -> None:
        with self._lock:
            self.latest_safe_action = action
            self.planner_override   = override

    def update_control(self, virtual_time_ms: float) -> None:
        with self._lock:
            if self.control_timestamp_ms > 0:
                self.time_since_control_ms = virtual_time_ms - self.control_timestamp_ms
                self.ep_control_latencies.append(self.time_since_control_ms)
            self.control_timestamp_ms = virtual_time_ms

    def update_rtos_health(self, deadline_miss: bool, backlog: int,
                           virtual_time_ms: float, task_name: str) -> None:
        with self._lock:
            self.deadline_miss_flag = deadline_miss
            self.queue_backlog      = backlog
            self.last_task_name     = task_name
            if deadline_miss:
                self.consecutive_misses  += 1
                self.ep_deadline_misses  += 1
            else:
                self.consecutive_misses   = 0
            # Staleness check: is perception data older than threshold?
            age = virtual_time_ms - self.perception_timestamp_ms
            self.stale_perception = (age > self._staleness_threshold_ms
                                     and self.perception_timestamp_ms > 0)

    def snapshot(self) -> dict:
        """Return a thread-safe copy of all fields (for reward computation)."""
        with self._lock:
            return {
                # sensor
                "sensor_data":             dict(self.sensor_data),
                "sensor_timestamp_ms":     self.sensor_timestamp_ms,
                # perception
                "perception_state":        self.perception_state,
                "perception_delay_ms":     self.perception_delay_ms,
                "perception_timestamp_ms": self.perception_timestamp_ms,
                # RL / planner
                "latest_rl_action":        self.latest_rl_action,
                "rl_confidence":           self.rl_confidence,
                "latest_safe_action":      self.latest_safe_action,
                "planner_override":        self.planner_override,
                # control
                "control_timestamp_ms":    self.control_timestamp_ms,
                "time_since_control_ms":   self.time_since_control_ms,
                # RTOS health
                "deadline_miss_flag":      self.deadline_miss_flag,
                "consecutive_misses":      self.consecutive_misses,
                "queue_backlog":           self.queue_backlog,
                "stale_perception":        self.stale_perception,
                "last_task_name":          self.last_task_name,
                # episode accumulators
                "ep_deadline_misses":      self.ep_deadline_misses,
                "ep_control_latencies":    list(self.ep_control_latencies),
                "ep_perception_delays":    list(self.ep_perception_delays),
            }

    def reset_episode(self) -> None:
        """Zero episode-level accumulators at the start of each episode."""
        with self._lock:
            self.ep_deadline_misses    = 0
            self.ep_control_latencies  = []
            self.ep_perception_delays  = []
            self.consecutive_misses    = 0
            self.deadline_miss_flag    = False
            self.stale_perception      = False
            self.queue_backlog         = 0
            self.perception_timestamp_ms = 0.0
            self.control_timestamp_ms    = 0.0
