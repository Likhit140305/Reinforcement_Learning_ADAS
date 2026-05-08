"""
os_scheduler.py — RTOS Scheduler for ADAS
==========================================
Full replacement of the original 25-line stub.

Implements a lightweight, simulated Real-Time Operating System (RTOS)
scheduler with:
  - Priority-based task dispatch (lower number = higher priority)
  - Period-driven firing (each task has a fixed period in ms)
  - Deadline tracking and miss detection
  - Jitter simulation (random noise on execution time)
  - Detailed per-task and per-episode metrics

Design principles
─────────────────
1. RL agent does NOT control the scheduler — it is one task among six.
2. The scheduler advances virtual time in fixed ticks (step(dt_ms)).
3. Real-time behavior is *simulated* in the GUI training path (no sleep)
   and measured against real wall-clock in the CARLA path.
4. All inter-task data flows through RTOSSharedState (not direct calls).

Backward compatibility
──────────────────────
`ADASScheduler` is kept as an alias for the old interface.
"""

from __future__ import annotations

import heapq
import random
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from config import SYSTEM_CONFIG

# Pull RTOS config (with safe defaults if the key is absent)
_RC = SYSTEM_CONFIG.get("rtos", {})


# ─────────────────────────────────────────────────────────────────────────────
# RTOSTask dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(order=True)
class RTOSTask:
    """
    Represents a single periodic RTOS task.

    Attributes
    ──────────
    priority       : int    — lower = higher priority (used for heap ordering)
    name           : str    — human-readable task name
    period_ms      : float  — how often the task should fire (milliseconds)
    deadline_ms    : float  — maximum allowed execution time before a miss
    exec_time_ms   : float  — nominal execution time (before jitter)
    callback       : Callable — the actual task function to invoke
    last_run_ms    : float  — virtual time of the last execution
    miss_count     : int    — total deadline misses for this task
    run_count      : int    — total invocations
    total_exec_ms  : float  — cumulative execution time
    """
    priority:    int            = field(compare=True)
    name:        str            = field(compare=False)
    period_ms:   float          = field(compare=False)
    deadline_ms: float          = field(compare=False)
    exec_time_ms: float         = field(compare=False)
    callback:    Callable       = field(compare=False)
    last_run_ms: float          = field(default=0.0,  compare=False)
    miss_count:  int            = field(default=0,    compare=False)
    run_count:   int            = field(default=0,    compare=False)
    total_exec_ms: float        = field(default=0.0,  compare=False)

    def is_due(self, virtual_time_ms: float) -> bool:
        """True if enough time has elapsed since the last run."""
        return (virtual_time_ms - self.last_run_ms) >= self.period_ms

    def simulate_exec(self, jitter_range_ms: float = 5.0) -> float:
        """
        Return the simulated execution time for this invocation.
        Base exec_time ± uniform jitter.
        For the perception task, adds an extra 10–30 ms processing delay.
        """
        jitter = random.uniform(0.0, jitter_range_ms)
        extra  = 0.0
        if "perception" in self.name.lower():
            extra = random.uniform(10.0, 30.0)
        return self.exec_time_ms + jitter + extra


# ─────────────────────────────────────────────────────────────────────────────
# RTOSScheduler
# ─────────────────────────────────────────────────────────────────────────────

class RTOSScheduler:
    """
    Simulated RTOS scheduler for ADAS task management.

    Usage (simulated-time GUI path)
    ────────────────────────────────
        sched = RTOSScheduler()
        sched.register(sensor_task)
        sched.register(perception_task)
        ...
        for each env step:
            fired = sched.step(dt_ms=20.0)   # virtual tick

    Usage (real-time CARLA path)
    ──────────────────────────────
        sched.step_realtime()   # measures actual wall-clock elapsed

    Parameters
    ──────────
    jitter_range_ms : float
        Max random jitter added to simulated execution times.
    """

    def __init__(self, jitter_range_ms: Optional[float] = None):
        self._jitter = (jitter_range_ms
                        if jitter_range_ms is not None
                        else _RC.get("jitter_range_ms", 5.0))

        # All registered tasks (sorted by priority for determinism)
        self._tasks: List[RTOSTask] = []

        # Virtual clock (ms) — incremented by step()
        self.virtual_time_ms: float = 0.0

        # ── Episode-level metrics ─────────────────────────────────────────────
        self.deadline_misses:      int         = 0
        self.total_tasks_run:      int         = 0
        self.control_latency_history: list[float] = []
        self.jitter_history:       list[float] = []
        self.miss_history:         list[str]   = []   # task names that missed

        # ── RTOS health (current tick) ────────────────────────────────────────
        self.last_tick_missed:   bool  = False
        self.last_tick_backlog:  int   = 0
        self.last_task_name:     str   = ""

        # ── Real-time support ─────────────────────────────────────────────────
        self._wall_start: float = time.perf_counter()
        self._last_realtime_ms: float = 0.0

    # ── Task registration ─────────────────────────────────────────────────────

    def register(self, task: RTOSTask) -> None:
        """Register a task. Tasks are re-sorted by priority after each add."""
        self._tasks.append(task)
        self._tasks.sort(key=lambda t: t.priority)

    def clear(self) -> None:
        """Remove all registered tasks (useful between episodes)."""
        self._tasks.clear()

    # ── Tick (simulated time) ──────────────────────────────────────────────────

    def step(self, dt_ms: float = 20.0) -> List[str]:
        """
        Advance virtual time by dt_ms and fire all due tasks in priority order.

        Returns a list of names of tasks that were fired this tick.

        Deadline miss logic
        ───────────────────
        A task misses its deadline when its simulated execution time
        exceeds its declared deadline_ms.  We record the miss but still
        run the task (best-effort scheduling — not EDF preemption).
        """
        self.virtual_time_ms += dt_ms
        fired: List[str]  = []
        missed_this_tick   = 0

        # Walk tasks in priority order (already sorted)
        for task in self._tasks:
            if not task.is_due(self.virtual_time_ms):
                continue

            # Simulate execution time
            exec_ms = task.simulate_exec(self._jitter)
            jitter_applied = exec_ms - task.exec_time_ms
            self.jitter_history.append(jitter_applied)

            # Deadline check
            missed = exec_ms > task.deadline_ms
            if missed:
                task.miss_count += 1
                self.deadline_misses += 1
                missed_this_tick += 1
                self.miss_history.append(task.name)

            # Invoke the callback (actual task logic)
            try:
                task.callback(self.virtual_time_ms)
            except Exception as exc:          # noqa: BLE001
                # Never let a task crash the scheduler
                import logging
                logging.getLogger("RTOSScheduler").warning(
                    "Task '%s' raised: %s", task.name, exc
                )

            # Update task accounting
            task.last_run_ms    = self.virtual_time_ms
            task.run_count     += 1
            task.total_exec_ms += exec_ms
            self.total_tasks_run += 1

            fired.append(task.name)
            self.last_task_name = task.name

        # Tick-level health
        self.last_tick_missed  = missed_this_tick > 0
        self.last_tick_backlog = missed_this_tick

        return fired

    # ── Tick (real-time — CARLA path) ─────────────────────────────────────────

    def step_realtime(self) -> List[str]:
        """
        Like step(), but dt_ms is derived from the real wall-clock elapsed
        since the last call. Use this in the CARLA loop where each tick
        maps to a genuine 50 ms world step.
        """
        now_ms  = (time.perf_counter() - self._wall_start) * 1000.0
        dt_ms   = now_ms - self._last_realtime_ms
        self._last_realtime_ms = now_ms
        return self.step(dt_ms)

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset_episode(self) -> None:
        """Zero episode-level counters and reset task clocks."""
        self.deadline_misses         = 0
        self.total_tasks_run         = 0
        self.control_latency_history = []
        self.jitter_history          = []
        self.miss_history            = []
        self.virtual_time_ms         = 0.0
        self.last_tick_missed        = False
        self.last_tick_backlog       = 0
        for task in self._tasks:
            task.last_run_ms   = 0.0
            task.miss_count    = 0
            task.run_count     = 0
            task.total_exec_ms = 0.0

    def reset_realtime_clock(self) -> None:
        """Reset the wall-clock reference for real-time mode."""
        self._wall_start       = time.perf_counter()
        self._last_realtime_ms = 0.0

    # ── Metrics ───────────────────────────────────────────────────────────────

    def get_metrics(self) -> dict:
        """Return a snapshot of current scheduler metrics."""
        per_task = {}
        for t in self._tasks:
            per_task[t.name] = {
                "run_count":      t.run_count,
                "miss_count":     t.miss_count,
                "avg_exec_ms":    round(t.total_exec_ms / max(1, t.run_count), 2),
                "miss_rate":      round(t.miss_count / max(1, t.run_count), 4),
            }
        avg_jitter = (sum(self.jitter_history) / len(self.jitter_history)
                      if self.jitter_history else 0.0)
        return {
            "virtual_time_ms":   round(self.virtual_time_ms, 1),
            "total_tasks_run":   self.total_tasks_run,
            "deadline_misses":   self.deadline_misses,
            "avg_jitter_ms":     round(avg_jitter, 3),
            "last_tick_missed":  self.last_tick_missed,
            "last_tick_backlog": self.last_tick_backlog,
            "per_task":          per_task,
        }

    # ── Backward compatibility ─────────────────────────────────────────────────

    def add_task(self, task_func: Callable, priority: int = 0) -> None:
        """
        Legacy interface: wrap a bare callable into an RTOSTask and register it.
        Kept for compatibility with any code calling the old ADASScheduler API.
        """
        task = RTOSTask(
            priority    = priority,
            name        = getattr(task_func, "__name__", f"task_{len(self._tasks)}"),
            period_ms   = _RC.get("control_period_ms", 20.0),
            deadline_ms = _RC.get("control_deadline_ms", 25.0),
            exec_time_ms= 2.0,
            callback    = lambda vt, fn=task_func: fn(),
        )
        self.register(task)

    def run(self) -> None:
        """Legacy blocking run — call stop() from another thread to exit."""
        import threading
        self._stop_event = threading.Event()
        while not self._stop_event.is_set():
            self.step(dt_ms=_RC.get("control_period_ms", 20.0))
            time.sleep(_RC.get("control_period_ms", 20.0) / 1000.0)

    def stop(self) -> None:
        """Legacy stop for the blocking run() mode."""
        if hasattr(self, "_stop_event"):
            self._stop_event.set()


# ─────────────────────────────────────────────────────────────────────────────
# Backward-compatible alias
# ─────────────────────────────────────────────────────────────────────────────
ADASScheduler = RTOSScheduler