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

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from config import SIMULATION_CONFIG, SYSTEM_CONFIG, CARLA_CONFIG
from Vehicle_State import VehicleState
from planning_module import PathPlanner, PerceptionStub
from rl_visual_agent import VisualRLAgent
from carla_env import CarlaEnvironment, CarlaConnectionError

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
        f"→  final={final_action:<20}  "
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
            model_path=model_path,
            use_cnn=use_cnn,
            cooldown_ticks=config.get("action_cooldown_ticks", 5),
        )

        logger.info("Initialising CarlaEnvironment …")
        self.env = CarlaEnvironment(config)

        # --- Runtime counters ---
        self.cycle_count       = 0
        self.start_time        = 0.0
        self.total_cycle_ms    = 0.0
        self.budget_violations  = 0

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
        """Reset CARLA environment and planner metrics for a new episode."""
        logger.info("Resetting CARLA environment …")
        self.planner.reset_visual_metrics()
        frame = self.env.reset()
        logger.info("Episode started — initial frame shape: %s", frame.shape)
        return frame

    # ------------------------------------------------------------------
    # Single cycle
    # ------------------------------------------------------------------

    def _run_cycle(self) -> dict:
        """
        Execute one control cycle. Returns a dict of cycle metrics.

        All timing is measured separately so we can diagnose which
        sub-step is responsible for budget violations.
        """
        t_cycle_start = time.perf_counter()

        # 1. Advance simulation
        self.env.tick()

        # 2. Acquire latest camera frame
        frame      = self.env.get_frame()          # (84, 84, 3) float32
        speed_kmh  = self.env.get_vehicle_speed_kmh()

        # 3. Visual RL inference
        t_inf_start  = time.perf_counter()
        rl_action, confidence = self.agent.get_action(
            frame, aux={"speed": speed_kmh}
        )
        inference_ms = (time.perf_counter() - t_inf_start) * 1000

        if inference_ms > self.inference_budget_ms:
            self.budget_violations += 1
            logger.warning(
                "Inference budget exceeded: %.2f ms > %.1f ms budget",
                inference_ms, self.inference_budget_ms
            )

        # 4. Build minimal perception stub + vehicle state for planner
        #    (We don't run AsyncPerceptionProcessor in CARLA mode —
        #     the visual agent encodes scene info; the planner adds
        #     safety geometry on top)
        vehicle_state    = build_vehicle_state(speed_kmh)
        perception_stub  = PerceptionStub.from_carla_state(speed_kmh)

        # 5. Safety-shielded planning
        plan, safety_overrides, gating_reason = self.planner.plan_with_visual_rl(
            perception_output     = perception_stub,
            vehicle_state         = vehicle_state,
            rl_action             = rl_action,
            image_confidence      = confidence,
            confidence_threshold  = self.confidence_threshold,
        )

        # 6. Apply safety-validated action to CARLA vehicle
        self.env.apply_action(plan.action)

        # 7. Timing
        cycle_ms = (time.perf_counter() - t_cycle_start) * 1000
        self.total_cycle_ms += cycle_ms
        self.cycle_count    += 1

        cycle_info = {
            "cycle":         self.cycle_count,
            "speed_kmh":     round(speed_kmh, 2),
            "rl_action":     rl_action,
            "confidence":    round(confidence, 3),
            "final_action":  plan.action,
            "gating":        gating_reason,
            "overrides":     safety_overrides,
            "inference_ms":  round(inference_ms, 3),
            "cycle_ms":      round(cycle_ms, 3),
            "emergency":     plan.emergency_stop,
        }

        if self.verbose:
            print(
                _status_line(
                    self.cycle_count, speed_kmh,
                    rl_action, confidence, plan.action,
                    safety_overrides, gating_reason, inference_ms
                )
            )

        return cycle_info

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def run(self, duration_seconds: float = 60.0, log_every: int = 20) -> None:
        """
        Run the Visual RL ADAS loop for the specified duration.

        Parameters
        ----------
        duration_seconds : float
            How long to run (wall-clock seconds). Default: 60 s.
        log_every : int
            Print a summary every N cycles (when not in verbose mode).
        """
        logger.info(
            "Starting CARLA Visual RL loop — duration=%.0fs  threshold=%.2f  cnn=%s",
            duration_seconds,
            self.confidence_threshold,
            self.agent._cnn_mode_active,
        )

        # Connect to CARLA and spawn vehicle
        self.env.connect()

        try:
            self._running  = True
            self.start_time = time.time()
            frame = self._reset_episode()

            while self._running and (time.time() - self.start_time < duration_seconds):
                cycle_info = self._run_cycle()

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

        except Exception as exc:
            logger.exception("Fatal error in main loop: %s", exc)
        finally:
            self._shutdown()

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

        planner_m = self.planner.get_visual_safety_metrics()
        print("\n  Planner Safety Breakdown:")
        for k, v in planner_m.items():
            print(f"    {k:<30} {v}")

        agent_m = self.agent.get_metrics()
        print("\n  Agent Performance:")
        for k, v in agent_m.items():
            print(f"    {k:<30} {v}")

        print("=" * 70)

        logger.info("Cleaning up CARLA resources …")
        self.env.cleanup()
        logger.info("Shutdown complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CARLA Visual RL ADAS — Camera-based autonomous driving"
    )
    p.add_argument(
        "--duration", type=float, default=60.0,
        help="Run duration in seconds (default: 60)"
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
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    # Merge configs
    config = {**SIMULATION_CONFIG, **SYSTEM_CONFIG, **CARLA_CONFIG}

    # CLI overrides
    if args.host      is not None: config["host"]                          = args.host
    if args.port      is not None: config["port"]                          = args.port
    if args.threshold is not None: config["visual_rl_confidence_threshold"] = args.threshold

    use_cnn    = args.cnn is not None
    model_path = args.cnn

    try:
        loop = CarlaVisualRLLoop(
            config     = config,
            use_cnn    = use_cnn,
            model_path = model_path,
            verbose    = args.verbose,
        )
        loop.run(duration_seconds=args.duration, log_every=args.log_every)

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
