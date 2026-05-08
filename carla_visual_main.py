"""
carla_visual_main.py — CARLA Visual RL Integration Entry Point
==============================================================
Standalone main loop that ties:
    CarlaEnvironment  →  VisualRLAgent  →  PathPlanner (safety shield)
    →  CarlaEnvironment.apply_action()

This file does NOT modify Main.py or Advanced_ADAS_simulator.py.
It is a parallel entry point: run it when CARLA is available,
run Main.py for the pure-Python simulated mode.

Quick start:
    1. Launch CARLA:   ./CarlaUE4.sh   (or CarlaUE4.exe)
    2. Run this:       python carla_visual_main.py
    3. Optional args:  python carla_visual_main.py --duration 120 --cnn path/to/model.h5 --verbose

Performance targets:
    - Full cycle (tick + inference + plan + apply): ≤ 50 ms  (20 Hz)
    - Inference only:                               ≤ 10 ms
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend – safe for CARLA thread
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from config import SIMULATION_CONFIG, SYSTEM_CONFIG, CARLA_CONFIG
from Vehicle_State import VehicleState
from planning_module import PathPlanner, PerceptionStub
from rl_visual_agent import VisualRLAgent
from carla_env import CarlaEnvironment, CarlaConnectionError
# RTOS integration
from rtos_shared_state import RTOSSharedState
from os_scheduler import RTOSScheduler
from rtos_tasks import build_task_set
from rtos_metrics import RTOSMetricsTracker
_RC = SYSTEM_CONFIG.get('rtos', {})


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("carla_visual_main")


# ---------------------------------------------------------------------------
# Helper: build VehicleState from CARLA telemetry
# ---------------------------------------------------------------------------

def build_vehicle_state(
    speed_kmh: float,
    lane_offset: float = 0.0,
    position: float = 0.0,
) -> VehicleState:
    """
    Construct a VehicleState object from live CARLA telemetry.
    lane_offset and position default to 0 because CARLA manages the actual
    dynamics — PathPlanner uses these mainly for distance/safety checks.
    """
    vs = VehicleState()
    vs.speed       = speed_kmh
    vs.lane_offset = lane_offset
    vs.position    = position
    return vs


# ---------------------------------------------------------------------------
# Helper: console status line
# ---------------------------------------------------------------------------

def _status_line(
    cycle: int,
    speed: float,
    rl_action: str,
    confidence: float,
    final_action: str,
    overrides: list,
    gating: str,
    inference_ms: float,
) -> str:
    override_str = f"  OVERRIDE: {overrides[0]}" if overrides else ""
    return (
        f"[{cycle:>5}] "
        f"spd={speed:>5.1f}km/h  "
        f"RL={rl_action:<20}  conf={confidence:.2f}  "
        f"->  final={final_action:<20}  "
        f"gate={gating:<22}  "
        f"inf={inference_ms:>5.2f}ms"
        f"{override_str}"
    )


# ---------------------------------------------------------------------------
# CarlaVisualRLLoop — main orchestrator
# ---------------------------------------------------------------------------

class CarlaVisualRLLoop:
    """
    Orchestrates the CARLA Visual RL pipeline.

    Lifecycle per cycle (targeting ≤ 50 ms total):
        1. env.tick()                  → advance CARLA world
        2. env.get_frame()             → retrieve normalised 84×84 RGB
        3. agent.get_action(frame)     → heuristic / CNN inference  (≤ 10ms)
        4. planner.plan_with_visual_rl → safety-shielded planning
        5. env.apply_action(plan)      → send controls to CARLA vehicle
        6. Logging

    Parameters
    ----------
    config : dict
        Merged SIMULATION_CONFIG + SYSTEM_CONFIG + CARLA_CONFIG.
    use_cnn : bool
        If True, initialise VisualRLAgent with CNN backend.
    model_path : str or None
        Path to a Keras model file when use_cnn=True.
    verbose : bool
        If True, print every cycle to stdout.
    """

    def __init__(
        self,
        config: dict,
        use_cnn: bool = False,
        model_path: Optional[str] = None,
        verbose: bool = False,
    ):
        self.config  = config
        self.verbose = verbose

        # Confidence threshold from config (default 0.6)
        self.confidence_threshold = config.get(
            "visual_rl_confidence_threshold", 0.6
        )

        # Performance budget
        self.inference_budget_ms = config.get("inference_budget_ms", 10.0)

        # --- Initialise subsystems ---
        logger.info("Initialising PathPlanner …")
        self.planner = PathPlanner(config)

        logger.info("Initialising VisualRLAgent (cnn=%s) …", use_cnn)
        self.agent = VisualRLAgent(
            model_path    = model_path,
            use_cnn       = use_cnn,
            cooldown_ticks= config.get("action_cooldown_ticks", 5),
            q_table_path  = config.get("q_table_path", None),
        )

        logger.info("Initialising CarlaEnvironment …")
        self.env = CarlaEnvironment(config)

        # --- Runtime counters ---
        self.cycle_count       = 0
        self.start_time        = 0.0
        self.total_cycle_ms    = 0.0
        self.budget_violations  = 0
        
        # --- Episode Metrics ---
        self.ep_reward = 0.0
        self.ep_collisions = 0
        self.ep_ttc_violations = 0
        self.ep_distance = 0.0
        self.ep_length = 0

        # --- Structured per-step metrics (used for plotting) ---
        self.metrics = {
            "rewards":           [],
            "cumulative_reward": [],
            "actions":           [],
            "collisions":        [],
            "speed":             [],
            "overrides":         [],
        }

        # --- RTOS scheduler, shared state, and metrics tracker ---
        logger.info("Initialising RTOS scheduler …")
        self.rtos_state = RTOSSharedState(
            staleness_threshold_ms=_RC.get('staleness_threshold_ms', 150.0)
        )
        self.scheduler = RTOSScheduler(
            jitter_range_ms=_RC.get('jitter_range_ms', 5.0)
        )
        self.rtos_tracker = RTOSMetricsTracker()
        self._rtos_tasks_registered = False

        # --- Graceful shutdown flag ---
        self._running = False
        signal.signal(signal.SIGINT,  self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)


    # ------------------------------------------------------------------
    # Signal handling
    # ------------------------------------------------------------------

    def _signal_handler(self, signum, frame):
        logger.info("Shutdown signal received — stopping …")
        self._running = False

    # ------------------------------------------------------------------
    # Episode management
    # ------------------------------------------------------------------

    def _reset_episode(self) -> np.ndarray:
        """Reset CARLA env, RTOS scheduler, and planner for a new episode."""
        logger.info("Resetting CARLA environment …")
        self.planner.reset_visual_metrics()
        frame = self.env.reset()
        logger.info("Episode started — initial frame shape: %s", frame.shape)

        self.ep_reward = 0.0
        self.ep_collisions = 0
        self.ep_ttc_violations = 0
        self.ep_distance = 0.0
        self.ep_length = 0
        for lst in self.metrics.values():
            lst.clear()

        # Reset RTOS state and scheduler
        self.rtos_state.reset_episode()
        self.scheduler.reset_episode()
        self.scheduler.reset_realtime_clock()

        # Register (or re-register) the 6 ADAS tasks
        self.scheduler.clear()
        # Sensor task: writes frame + speed into shared state
        def _sensor_cb(vt_ms: float):
            spd = self.env.get_vehicle_speed_kmh()
            frm = self.env.get_frame()
            self.rtos_state.update_sensor(
                {"ego_speed": spd, "frame": frm, "front_dist": 9999.0,
                 "lane": 1, "left_free": True, "right_free": True}, vt_ms
            )
        from os_scheduler import RTOSTask
        self.scheduler.register(RTOSTask(
            priority=_RC.get('sensor_priority', 2), name="SensorTask",
            period_ms=_RC.get('sensor_period_ms', 50.0),
            deadline_ms=_RC.get('sensor_period_ms', 50.0) * 0.9,
            exec_time_ms=_RC.get('sensor_exec_ms', 2.0),
            callback=_sensor_cb,
        ))

        # Perception task
        from rtos_tasks import make_perception_task, make_rl_decision_task
        from rtos_tasks import make_planner_task, make_control_task, make_gui_task
        self.scheduler.register(make_perception_task(self.rtos_state, mode="carla"))
        self.scheduler.register(make_rl_decision_task(
            self.rtos_state, self.agent, mode="carla", greedy=True))
        self.scheduler.register(make_planner_task(
            self.rtos_state, mode="carla", carla_planner=self.planner))
        # Control task: applies safe action to CARLA vehicle
        self.scheduler.register(make_control_task(
            self.rtos_state, self.env, mode="carla"))
        self.scheduler.register(make_gui_task(self.rtos_state))

        return frame

    # ------------------------------------------------------------------
    # Reward function (unchanged)
    # ------------------------------------------------------------------

    def compute_reward(self, speed_kmh, final_action, gating_reason,
                       safety_overrides, new_collision, dist_delta) -> float:
        reward = 0.0
        if dist_delta > 0.05:
            reward += 1.0
        if gating_reason == "ACCEPTED":
            reward += 2.0
        if speed_kmh < 5.0 and "emergency_brake" not in safety_overrides:
            reward -= 1.0
        if any("lane" in o for o in safety_overrides):
            reward -= 5.0
        if new_collision:
            reward -= 10.0
        # RTOS penalty: deadline misses
        snap = self.rtos_state.snapshot()
        if snap.get('deadline_miss_flag'):
            reward -= 1.0
        if snap.get('stale_perception'):
            reward -= 2.0
        # Traffic rule penalties (off-road, speeding)
        traffic = self.env.get_traffic_state()
        if traffic.get("is_off_road", False):
            reward -= 5.0
        # Penalise exceeding the speed limit
        speed_limit = traffic.get("speed_limit_kmh", 50.0)
        if speed_kmh > speed_limit + 5.0:
            reward -= 2.0
        # Reward for obeying a red light (stopped correctly)
        if traffic.get("stopped_for_red", False) and speed_kmh < 2.0:
            reward += 1.0
        return reward

    # ------------------------------------------------------------------
    # RTOS-driven cycle
    # ------------------------------------------------------------------

    def _run_cycle(self) -> dict:
        """
        One RTOS tick: tick CARLA world, advance scheduler, read outcome.
        The scheduler fires tasks in priority order; ControlTask applies action.
        """
        t_cycle_start = time.perf_counter()

        # 1. Advance CARLA world (provides fresh sensor data)
        self.env.tick()

        # 2. Advance RTOS scheduler (fires SensorTask, PerceptionTask,
        #    RLDecisionTask, PlannerTask, ControlTask in priority order)
        self.scheduler.step_realtime()
        self.rtos_state.update_rtos_health(
            deadline_miss   = self.scheduler.last_tick_missed,
            backlog         = self.scheduler.last_tick_backlog,
            virtual_time_ms = self.scheduler.virtual_time_ms,
            task_name       = self.scheduler.last_task_name,
        )

        # 3. Read outcomes from shared state
        snap        = self.rtos_state.snapshot()
        speed_kmh   = snap["sensor_data"].get("ego_speed", 0.0)
        rl_action   = snap["latest_rl_action"]
        safe_action = snap["latest_safe_action"]
        override    = snap["planner_override"]
        gating      = "ACCEPTED" if not override else "OVERRIDE"
        confidence  = snap["rl_confidence"]

        # 4. Timing
        cycle_ms = (time.perf_counter() - t_cycle_start) * 1000
        self.total_cycle_ms += cycle_ms
        self.cycle_count    += 1
        inference_ms = snap.get("perception_delay_ms", 0.0)
        if inference_ms > self.inference_budget_ms:
            self.budget_violations += 1

        # 5. Metrics
        env_metrics       = self.env.get_evaluation_metrics()
        current_collisions = env_metrics.get("collisions", 0)
        current_distance   = env_metrics.get("distance", 0.0)
        new_collision      = current_collisions > self.ep_collisions
        dist_delta         = current_distance - self.ep_distance

        step_reward = self.compute_reward(
            speed_kmh=speed_kmh, final_action=safe_action,
            gating_reason=gating, safety_overrides=[],
            new_collision=new_collision, dist_delta=dist_delta,
        )
        if gating == "OVERRIDE" and safe_action == "emergency_brake":
            self.ep_ttc_violations += 1
            step_reward -= 10.0

        self.ep_reward     += step_reward
        self.ep_collisions  = current_collisions
        self.ep_distance    = current_distance
        self.ep_length     += 1

        self.metrics["rewards"].append(step_reward)
        self.metrics["cumulative_reward"].append(self.ep_reward)
        self.metrics["actions"].append(safe_action)
        self.metrics["collisions"].append(1 if new_collision else 0)
        self.metrics["speed"].append(speed_kmh)
        self.metrics["overrides"].append(1 if override else 0)

        sched_m = self.scheduler.get_metrics()
        print(
            f"[STEP] t={self.ep_length:>5} | "
            f"task={snap['last_task_name']:<12} | "
            f"action={safe_action:<20} | "
            f"reward={step_reward:>+7.1f} | "
            f"speed={speed_kmh:>5.1f}km/h | "
            f"dl_miss={sched_m['deadline_misses']} | "
            f"collision={'YES' if new_collision else 'no'}"
        )

        cycle_info = {
            "cycle":         self.cycle_count,
            "speed_kmh":     round(speed_kmh, 2),
            "rl_action":     rl_action,
            "confidence":    round(confidence, 3),
            "final_action":  safe_action,
            "gating":        gating,
            "overrides":     [safe_action] if override else [],
            "inference_ms":  round(inference_ms, 3),
            "cycle_ms":      round(cycle_ms, 3),
            "emergency":     safe_action == "emergency_brake",
            "new_collision": new_collision,
            "deadline_miss": self.scheduler.last_tick_missed,
        }

        if self.verbose:
            print(_status_line(
                self.cycle_count, speed_kmh, rl_action, confidence,
                safe_action, cycle_info["overrides"], gating, inference_ms
            ))

        return cycle_info

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self, duration_seconds: float = 60.0, log_every: int = 20, episodes: int = 1) -> None:
        """
        Run the Visual RL ADAS loop for the specified duration per episode.

        Parameters
        ----------
        duration_seconds : float
            How long to run each episode (wall-clock seconds). Default: 60 s.
        log_every : int
            Print a summary every N cycles (when not in verbose mode).
        episodes : int
            Number of episodes to run for evaluation.
        """
        logger.info(
            "Starting CARLA Visual RL loop — duration=%.0fs  episodes=%d  threshold=%.2f  cnn=%s",
            duration_seconds,
            episodes,
            self.confidence_threshold,
            self.agent._cnn_mode_active,
        )

        # Connect to CARLA and spawn vehicle
        self.env.connect()
        
        self.all_metrics = {
            "reward": [],
            "collisions": [],
            "ttc_violations": [],
            "distance": [],
            "episode_length": []
        }

        try:
            self._running  = True
            self.start_time = time.time()
            
            for ep in range(episodes):
                if not self._running:
                    break
                    
                logger.info("--- Starting Episode %d/%d ---", ep + 1, episodes)
                frame = self._reset_episode()
                ep_start_time = time.time()
                ep_done = False

                while self._running and not ep_done and \
                        (time.time() - ep_start_time < duration_seconds):
                    cycle_info = self._run_cycle()

                    # End episode immediately on collision (no infinite loops)
                    if cycle_info.get("new_collision", False):
                        logger.info("Collision detected — ending episode %d", ep + 1)
                        ep_done = True

                    # Periodic summary (non-verbose mode)
                    if not self.verbose and self.cycle_count % log_every == 0:
                        avg_cycle = self.total_cycle_ms / max(1, self.cycle_count)
                        planner_m = self.planner.get_visual_safety_metrics()
                        agent_m   = self.agent.get_metrics()
                        print(
                            f"\n── Cycle {self.cycle_count:>5} "
                            f"| Speed {cycle_info['speed_kmh']:>5.1f} km/h "
                            f"| avg_cycle {avg_cycle:.1f} ms "
                            f"| violations {self.budget_violations}"
                        )
                        print(
                            f"   Last action: {cycle_info['rl_action']:<20} "
                            f"→ {cycle_info['final_action']:<20} "
                            f"(gate: {cycle_info['gating']})"
                        )
                        print(
                            f"   Planner safety: "
                            f"accepted={planner_m['visual_rl_accepted']}  "
                            f"gates={planner_m['visual_confidence_gates']}  "
                            f"overrides={planner_m['visual_safety_overrides']}  "
                            f"e-brakes={planner_m['visual_emergency_brakes']}"
                        )
                        print(
                            f"   Agent:  {agent_m['backend']}  "
                            f"avg_inf={agent_m['avg_inference_ms']} ms  "
                            f"recent={agent_m['recent_actions']}"
                        )
                        
                # Append per-episode summary to all_metrics
                self.all_metrics["reward"].append(self.ep_reward)
                self.all_metrics["collisions"].append(self.ep_collisions)
                self.all_metrics["ttc_violations"].append(self.ep_ttc_violations)
                self.all_metrics["distance"].append(self.ep_distance)
                self.all_metrics["episode_length"].append(self.ep_length)

                # Record RTOS episode metrics
                snap    = self.rtos_state.snapshot()
                sched_m = self.scheduler.get_metrics()
                term_reason = "collision" if ep_done else "timeout"
                self.rtos_tracker.record_episode(
                    rtos_snapshot=snap, scheduler_metrics=sched_m,
                    ep_reward=self.ep_reward, ep_collisions=self.ep_collisions,
                    ep_steps=self.ep_length, term_reason=term_reason,
                )
                dl_ep = snap.get('ep_deadline_misses', 0)

                term = "COLLISION" if ep_done else "TIMEOUT"
                print(f"\n  Episode {ep + 1}/{episodes} [{term}]")
                print(f"    Total Reward  : {self.ep_reward:.2f}")
                print(f"    Collisions    : {self.ep_collisions}")
                print(f"    TTC Violations: {self.ep_ttc_violations}")
                print(f"    Distance      : {self.ep_distance:.2f} m")
                print(f"    Steps         : {self.ep_length}")
                print(f"    DL Misses     : {dl_ep}")
                print(f"    RTOS Summary  : {sched_m.get('per_task', {})}")


        except Exception as exc:
            logger.exception("Fatal error in main loop: %s", exc)
        finally:
            self._shutdown()

    # ------------------------------------------------------------------
    # Metrics plotting
    # ------------------------------------------------------------------

    def plot_metrics(self, episode: int = 1, output_dir: str = "rl_evaluation_plots") -> None:
        """
        Save four evaluation plots for the completed episode.
        Plots are saved as PNG files in output_dir/.
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        steps = np.arange(1, len(self.metrics["rewards"]) + 1)
        if len(steps) == 0:
            logger.warning("No metrics to plot (episode too short).")
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle(f"CARLA RL Evaluation — Episode {episode}", fontsize=14)

        # 1. Reward per step
        axes[0, 0].plot(steps, self.metrics["rewards"], color="#1f77b4", linewidth=1)
        axes[0, 0].axhline(0, color="gray", linestyle="--", linewidth=0.8)
        axes[0, 0].set_title("Reward per Step")
        axes[0, 0].set_xlabel("Step")
        axes[0, 0].set_ylabel("Reward")

        # 2. Cumulative reward
        axes[0, 1].plot(steps, self.metrics["cumulative_reward"], color="#2ca02c", linewidth=1.5)
        axes[0, 1].set_title("Cumulative Reward")
        axes[0, 1].set_xlabel("Step")
        axes[0, 1].set_ylabel("Total Reward")

        # 3. Action distribution
        from collections import Counter
        action_counts = Counter(self.metrics["actions"])
        axes[1, 0].bar(action_counts.keys(), action_counts.values(), color="#ff7f0e")
        axes[1, 0].set_title("Action Distribution")
        axes[1, 0].set_xlabel("Action")
        axes[1, 0].set_ylabel("Count")
        axes[1, 0].tick_params(axis="x", rotation=30)

        # 4. Speed vs step
        axes[1, 1].plot(steps, self.metrics["speed"], color="#9467bd", linewidth=1)
        axes[1, 1].set_title("Speed vs Step")
        axes[1, 1].set_xlabel("Step")
        axes[1, 1].set_ylabel("Speed (km/h)")

        plt.tight_layout()
        out_path = os.path.join(output_dir, f"episode_{episode}_metrics.png")
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info("Metrics plot saved -> %s", out_path)

    def plot_all_episodes(
        self,
        all_m: dict,
        output_dir: str = "rl_evaluation_plots"
    ) -> None:
        """Save cross-episode evaluation chart: reward, collisions, TTC, distance."""
        import os
        os.makedirs(output_dir, exist_ok=True)
        eps = np.arange(1, len(all_m["reward"]) + 1)
        if len(eps) < 2:
            return

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle("CARLA Evaluation — Multi-Episode Summary", fontsize=14)

        axes[0, 0].bar(eps, all_m["reward"], color="#1f77b4")
        axes[0, 0].set_title("Total Reward per Episode")
        axes[0, 0].set_xlabel("Episode"); axes[0, 0].set_ylabel("Reward")

        axes[0, 1].bar(eps, all_m["collisions"], color="#d62728")
        axes[0, 1].set_title("Collisions per Episode")
        axes[0, 1].set_xlabel("Episode"); axes[0, 1].set_ylabel("Count")

        axes[1, 0].bar(eps, all_m["ttc_violations"], color="#ff7f0e")
        axes[1, 0].set_title("TTC Violations per Episode")
        axes[1, 0].set_xlabel("Episode"); axes[1, 0].set_ylabel("Count")

        axes[1, 1].bar(eps, all_m["distance"], color="#2ca02c")
        axes[1, 1].set_title("Distance Driven per Episode (m)")
        axes[1, 1].set_xlabel("Episode"); axes[1, 1].set_ylabel("Metres")

        plt.tight_layout()
        p = os.path.join(output_dir, "carla_evaluation_summary.png")
        plt.savefig(p, dpi=150); plt.close(fig)
        logger.info("Multi-episode plot saved → %s", p)

    def export_csv(self, episode: int = 1, output_dir: str = "rl_evaluation_plots") -> None:
        """Export per-step metrics as CSV for external analysis."""
        import csv, os
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"episode_{episode}_metrics.csv")
        keys = ["step", "reward", "cumulative_reward", "speed", "action", "collision", "overrides"]
        rows = zip(
            range(1, len(self.metrics["rewards"]) + 1),
            self.metrics["rewards"],
            self.metrics["cumulative_reward"],
            self.metrics["speed"],
            self.metrics["actions"],
            self.metrics["collisions"],
            self.metrics["overrides"],
        )
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(keys)
            writer.writerows(rows)
        logger.info("Metrics CSV saved → %s", path)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def _shutdown(self):
        """Print final report and clean up CARLA resources."""
        elapsed = time.time() - self.start_time

        print("\n" + "=" * 70)
        print("  CARLA Visual RL Session Completed")
        print("=" * 70)
        print(f"  Duration      : {elapsed:.1f} s")
        print(f"  Cycles        : {self.cycle_count}")
        print(f"  Avg cycle time: {self.total_cycle_ms / max(1, self.cycle_count):.2f} ms")
        print(f"  Budget viol.  : {self.budget_violations}")
        print(f"  DL Misses     : {self.scheduler.get_metrics()['deadline_misses']}")

        planner_m = self.planner.get_visual_safety_metrics()
        print("\n  Planner Safety Breakdown:")
        for k, v in planner_m.items():
            print(f"    {k:<30} {v}")

        agent_m = self.agent.get_metrics()
        print("\n  Agent Performance:")
        for k, v in agent_m.items():
            print(f"    {k:<30} {v}")

        rtos_sum = self.rtos_tracker.get_summary()
        print("\n  RTOS Timing Summary:")
        for k, v in rtos_sum.items():
            print(f"    {k:<35} {v}")

        print("=" * 70)

        logger.info("Cleaning up CARLA resources …")
        self.env.cleanup()
        logger.info("Shutdown complete.")

        # Generate per-episode metric plots and CSV
        n_eps = len(getattr(self, "all_metrics", {}).get("reward", [])) or 1
        self.plot_metrics(episode=n_eps)
        self.export_csv(episode=n_eps)

        # Generate multi-episode evaluation plots if >1 episode ran
        am = getattr(self, "all_metrics", {})
        if len(am.get("reward", [])) > 1:
            self.plot_all_episodes(am)
            try:
                from evaluation import generate_evaluation_plots
                generate_evaluation_plots(am, agent_type="CARLA_Agent")
                logger.info("Evaluation plots generated -> rl_evaluation_plots/")
            except Exception as e:
                logger.warning("Failed to generate evaluation plots: %s", e)

        # Generate RTOS-specific metrics plots and CSV
        self.rtos_tracker.plot_rtos_metrics()
        self.rtos_tracker.plot_combined()
        self.rtos_tracker.export_csv()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CARLA Visual RL ADAS — Camera-based autonomous driving"
    )
    p.add_argument(
        "--duration", type=float, default=60.0,
        help="Run duration in seconds per episode (default: 60)"
    )
    p.add_argument(
        "--episodes", type=int, default=1,
        help="Number of episodes to run (default: 1)"
    )
    p.add_argument(
        "--cnn", type=str, default=None, metavar="MODEL_PATH",
        help="Path to a trained Keras model (.h5 / SavedModel dir). "
             "Activates CNN inference backend."
    )
    p.add_argument(
        "--host", type=str, default=None,
        help="CARLA server host (overrides config)"
    )
    p.add_argument(
        "--port", type=int, default=None,
        help="CARLA server port (overrides config)"
    )
    p.add_argument(
        "--threshold", type=float, default=None,
        help="Confidence threshold for RL gating (default: 0.6)"
    )
    p.add_argument(
        "--log-every", type=int, default=20,
        help="Print summary every N cycles in non-verbose mode (default: 20)"
    )
    p.add_argument(
        "--verbose", action="store_true",
        help="Print every cycle to stdout"
    )
    p.add_argument(
        "--q-table", type=str, default=None, metavar="PATH",
        help="Path to a Q-table saved by adas_rl_gui (e.g. q_table.npy). "
             "Activates Q-table greedy evaluation backend."
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    # Merge configs
    config = {**SIMULATION_CONFIG, **SYSTEM_CONFIG, **CARLA_CONFIG}

    # CLI overrides
    if args.host      is not None: config["host"]                          = args.host
    if args.port      is not None: config["port"]                          = args.port
    if args.threshold is not None: config["visual_rl_confidence_threshold"] = args.threshold
    if args.q_table   is not None: config["q_table_path"]                   = args.q_table

    use_cnn    = args.cnn is not None
    model_path = args.cnn

    try:
        loop = CarlaVisualRLLoop(
            config     = config,
            use_cnn    = use_cnn,
            model_path = model_path,
            verbose    = args.verbose,
        )
        loop.run(duration_seconds=args.duration, log_every=args.log_every, episodes=args.episodes)

    except CarlaConnectionError as exc:
        logger.error(
            "\n%s\n\nMake sure the CARLA server is running first:\n"
            "  Windows: CarlaUE4.exe\n"
            "  Linux:   ./CarlaUE4.sh\n",
            exc
        )
        sys.exit(1)

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
        sys.exit(0)


if __name__ == "__main__":
    main()
