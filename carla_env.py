"""
carla_env.py — CARLA Environment Wrapper for Visual RL ADAS
============================================================
Manages the full CARLA lifecycle:
  - Server connection
  - Ego-vehicle spawning
  - RGB camera attachment (84×84, normalised [0,1])
  - High-level action → VehicleControl mapping
  - Synchronous world tick

Usage:
    from carla_env import CarlaEnvironment, CarlaConnectionError
    with CarlaEnvironment(config) as env:
        env.reset()
        frame = env.get_frame()
        env.apply_action("maintain_speed")
        env.tick()

NOTE: Requires a running CARLA server on host:port (default localhost:2000).
      Run: ./CarlaUE4.sh  (Linux) or CarlaUE4.exe (Windows)
"""

import time
import threading
import logging
import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class CarlaConnectionError(RuntimeError):
    """Raised when the CARLA server cannot be reached."""


class CarlaActorError(RuntimeError):
    """Raised when spawning or destroying CARLA actors fails."""


# ---------------------------------------------------------------------------
# Lazy CARLA import helper
# ---------------------------------------------------------------------------

def _import_carla():
    """Import carla lazily so the module is usable without CARLA installed."""
    try:
        import carla  # noqa: PLC0415
        return carla
    except ImportError as exc:
        raise ImportError(
            "CARLA Python API not found. "
            "Install it from your CARLA installation: "
            "  pip install <CARLA_ROOT>/PythonAPI/carla/dist/carla-*.whl"
        ) from exc


# ---------------------------------------------------------------------------
# Action → Control lookup table
# ---------------------------------------------------------------------------

# Each entry: (throttle, steer, brake)
_ACTION_MAP = {
    "maintain_speed":     (0.50,  0.00, 0.00),
    "reduce_speed":       (0.20,  0.00, 0.30),
    "emergency_brake":    (0.00,  0.00, 1.00),
    "change_lane_left":   (0.40, -0.30, 0.00),
    "change_lane_right":  (0.40,  0.30, 0.00),
}

_VALID_ACTIONS = set(_ACTION_MAP.keys())


# ---------------------------------------------------------------------------
# CarlaEnvironment
# ---------------------------------------------------------------------------

class CarlaEnvironment:
    """
    Thin wrapper around the CARLA Python client.

    Parameters
    ----------
    config : dict
        Must contain keys from CARLA_CONFIG (see config.py).
        Falls back to sensible defaults for any missing key.
    """

    def __init__(self, config: dict):
        self.config = config

        # Connection parameters
        self._host    = config.get("host", "localhost")
        self._port    = config.get("port", 2000)
        self._timeout = config.get("timeout", 10.0)

        # Camera resolution
        self._img_w = config.get("image_width",  84)
        self._img_h = config.get("image_height", 84)
        self._fov   = config.get("camera_fov",  110)

        # Camera position (relative to vehicle)
        cam_pos = config.get("camera_pos", {"x": 2.0, "y": 0.0, "z": 1.4})
        self._cam_x = cam_pos.get("x", 2.0)
        self._cam_y = cam_pos.get("y", 0.0)
        self._cam_z = cam_pos.get("z", 1.4)

        # Timing
        self._sync             = config.get("sync_mode", True)
        self._fixed_delta      = config.get("fixed_delta_seconds", 0.05)
        self._ego_bp_name      = config.get("ego_vehicle_bp", "vehicle.tesla.model3")

        # Control smoothing
        self._steer_alpha  = config.get("steering_smooth_alpha",  0.6)
        self._throttle_alpha = config.get("throttle_smooth_alpha", 0.5)

        # Internal state — populated in reset()
        self._client       = None
        self._world        = None
        self._ego          = None
        self._camera       = None
        self._traffic_mgr  = None

        # Thread-safe frame buffer
        self._frame_lock   = threading.Lock()
        self._latest_frame: np.ndarray | None = None  # shape (H, W, 3) float32

        # Smoothed control state
        self._last_throttle = 0.0
        self._last_steer    = 0.0
        self._last_brake    = 0.0

        # Performance counters
        self._tick_count    = 0
        self._frame_count   = 0

        logger.info(
            "CarlaEnvironment initialised (server=%s:%d, image=%dx%d)",
            self._host, self._port, self._img_w, self._img_h
        )

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False  # do not suppress exceptions

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self):
        """
        Connect to the CARLA server.

        Raises
        ------
        CarlaConnectionError
            If the server is not reachable within self._timeout seconds.
        """
        carla = _import_carla()
        logger.info("Connecting to CARLA server at %s:%d …", self._host, self._port)

        try:
            self._client = carla.Client(self._host, self._port)
            self._client.set_timeout(self._timeout)
            self._world  = self._client.get_world()
            server_ver   = self._client.get_server_version()
            logger.info("Connected — CARLA server version %s", server_ver)
        except Exception as exc:
            raise CarlaConnectionError(
                f"Cannot connect to CARLA at {self._host}:{self._port}. "
                f"Is the CARLA server running? Error: {exc}"
            ) from exc

        # Apply synchronous mode
        self._apply_world_settings()

    def _apply_world_settings(self):
        """Configure world for synchronous, fixed-timestep simulation."""
        carla = _import_carla()
        settings = self._world.get_settings()
        settings.synchronous_mode  = self._sync
        settings.fixed_delta_seconds = self._fixed_delta if self._sync else None
        self._world.apply_settings(settings)
        logger.info(
            "World settings — sync=%s  delta=%.3fs",
            self._sync, self._fixed_delta
        )

    # ------------------------------------------------------------------
    # Reset / episode start
    # ------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        """
        Spawn (or re-spawn) the ego vehicle and camera.
        Returns the first camera frame.
        """
        self._destroy_actors()
        self._latest_frame = None
        self._last_throttle = self._last_steer = self._last_brake = 0.0

        self._spawn_ego_vehicle()
        self._attach_rgb_camera()

        # Tick a few times so the camera buffer fills
        for _ in range(10):
            self.tick()

        return self.get_frame()

    def _spawn_ego_vehicle(self):
        """Spawn the ego vehicle at a random spawn point."""
        carla = _import_carla()
        bp_library = self._world.get_blueprint_library()
        ego_bp   = bp_library.find(self._ego_bp_name)

        spawn_points = self._world.get_map().get_spawn_points()
        if not spawn_points:
            raise CarlaActorError("No spawn points found in the current CARLA map.")

        import random
        spawn_tf = random.choice(spawn_points)

        self._ego = self._world.try_spawn_actor(ego_bp, spawn_tf)
        if self._ego is None:
            raise CarlaActorError(
                f"Failed to spawn ego vehicle '{self._ego_bp_name}'. "
                "Trying a different spawn point may help."
            )

        self._ego.set_autopilot(False)  # manual control — RL drives it
        logger.info(
            "Ego vehicle spawned: %s  at %s",
            self._ego.type_id, spawn_tf.location
        )

    def _attach_rgb_camera(self):
        """Attach a front-mounted RGB camera to the ego vehicle."""
        carla = _import_carla()
        bp_lib  = self._world.get_blueprint_library()
        cam_bp  = bp_lib.find("sensor.camera.rgb")

        # Resolution & FOV
        cam_bp.set_attribute("image_size_x", str(self._img_w))
        cam_bp.set_attribute("image_size_y", str(self._img_h))
        cam_bp.set_attribute("fov",          str(self._fov))

        # Front-mounted position
        cam_transform = carla.Transform(
            carla.Location(x=self._cam_x, y=self._cam_y, z=self._cam_z),
            carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0)
        )

        self._camera = self._world.spawn_actor(
            cam_bp, cam_transform, attach_to=self._ego
        )

        # Register async callback
        self._camera.listen(self._camera_callback)
        logger.info(
            "RGB camera attached (%dx%d, FOV=%d°) at (%.1f, %.1f, %.1f)",
            self._img_w, self._img_h, self._fov,
            self._cam_x, self._cam_y, self._cam_z
        )

    # ------------------------------------------------------------------
    # Camera callback (runs in CARLA's sensor thread)
    # ------------------------------------------------------------------

    def _camera_callback(self, image):
        """
        Called by CARLA for every new camera frame.

        Converts raw BGRA bytes → float32 RGB array normalised to [0, 1].
        Stored thread-safely in self._latest_frame.
        """
        try:
            # image.raw_data is a flat BGRA byte array
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((image.height, image.width, 4))  # BGRA

            # Drop alpha channel, reorder BGR → RGB
            rgb = array[:, :, :3][:, :, ::-1].astype(np.float32) / 255.0

            with self._frame_lock:
                self._latest_frame = rgb   # shape (H, W, 3) ∈ [0, 1]
                self._frame_count += 1

        except Exception as exc:
            logger.warning("Camera callback error: %s", exc)

    # ------------------------------------------------------------------
    # Frame access
    # ------------------------------------------------------------------

    def get_frame(self) -> np.ndarray:
        """
        Return the latest normalised RGB frame (H×W×3, float32).
        Returns a black frame if no data has arrived yet.
        """
        with self._frame_lock:
            if self._latest_frame is None:
                return np.zeros(
                    (self._img_h, self._img_w, 3), dtype=np.float32
                )
            return self._latest_frame.copy()

    # ------------------------------------------------------------------
    # Vehicle telemetry
    # ------------------------------------------------------------------

    def get_vehicle_speed_kmh(self) -> float:
        """Return current ego-vehicle speed in km/h (0.0 if no ego exists)."""
        if self._ego is None:
            return 0.0
        vel = self._ego.get_velocity()
        speed_ms = (vel.x ** 2 + vel.y ** 2 + vel.z ** 2) ** 0.5
        return speed_ms * 3.6  # m/s → km/h

    def get_vehicle_transform(self):
        """Return the ego vehicle's current transform (location + rotation)."""
        if self._ego is None:
            return None
        return self._ego.get_transform()

    # ------------------------------------------------------------------
    # Action application
    # ------------------------------------------------------------------

    def apply_action(self, action: str) -> None:
        """
        Map a high-level action string → smoothed CARLA VehicleControl.

        Parameters
        ----------
        action : str
            One of: maintain_speed, reduce_speed, emergency_brake,
                    change_lane_left, change_lane_right
        """
        if action not in _VALID_ACTIONS:
            logger.warning(
                "Unknown action '%s'. Falling back to 'maintain_speed'.", action
            )
            action = "maintain_speed"

        carla = _import_carla()
        target_t, target_s, target_b = _ACTION_MAP[action]

        # Emergency brake bypasses smoothing for instant response
        if action == "emergency_brake":
            throttle = 0.0
            steer    = self._last_steer  # maintain last steer
            brake    = 1.0
        else:
            throttle = self._ema(target_t, self._last_throttle, self._throttle_alpha)
            steer    = self._ema(target_s, self._last_steer,    self._steer_alpha)
            brake    = target_b

        # Clamp
        throttle = float(np.clip(throttle, 0.0, 1.0))
        steer    = float(np.clip(steer,   -1.0, 1.0))
        brake    = float(np.clip(brake,    0.0, 1.0))

        # Apply to CARLA
        ctrl = carla.VehicleControl(
            throttle=throttle,
            steer=steer,
            brake=brake,
            hand_brake=False,
            reverse=False,
            manual_gear_shift=False
        )
        if self._ego is not None:
            self._ego.apply_control(ctrl)

        # Store for next cycle's smoothing
        self._last_throttle = throttle
        self._last_steer    = steer
        self._last_brake    = brake

    @staticmethod
    def _ema(new_val: float, old_val: float, alpha: float) -> float:
        """Exponential moving average: result = alpha*old + (1-alpha)*new."""
        return alpha * old_val + (1.0 - alpha) * new_val

    # ------------------------------------------------------------------
    # World tick
    # ------------------------------------------------------------------

    def tick(self) -> int:
        """
        Advance the CARLA world by one step.
        In synchronous mode this is mandatory to push sensor data.
        Returns the current tick count.
        """
        if self._world is not None and self._sync:
            self._world.tick()
        self._tick_count += 1
        return self._tick_count

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _destroy_actors(self):
        """Destroy all spawned actors (camera first, then vehicle)."""
        actors_to_destroy = []

        if self._camera is not None:
            try:
                self._camera.stop()      # stop listen callback
                actors_to_destroy.append(self._camera)
            except Exception as exc:
                logger.warning("Error stopping camera: %s", exc)
            self._camera = None

        if self._ego is not None:
            actors_to_destroy.append(self._ego)
            self._ego = None

        if actors_to_destroy and self._client is not None:
            try:
                self._client.apply_batch(
                    [__import__("carla").command.DestroyActor(a)
                     for a in actors_to_destroy]
                )
                logger.info("Destroyed %d actor(s).", len(actors_to_destroy))
            except Exception as exc:
                logger.warning("Error during actor batch destroy: %s", exc)

    def cleanup(self):
        """Full cleanup: destroy actors and restore async world settings."""
        logger.info("Cleaning up CARLA environment …")
        self._destroy_actors()

        # Restore asynchronous mode so the CARLA server keeps running normally
        if self._world is not None:
            try:
                settings = self._world.get_settings()
                settings.synchronous_mode   = False
                settings.fixed_delta_seconds = None
                self._world.apply_settings(settings)
            except Exception as exc:
                logger.warning("Could not restore world settings: %s", exc)

        self._world  = None
        self._client = None
        logger.info(
            "Cleanup complete — ticks: %d  frames captured: %d",
            self._tick_count, self._frame_count
        )

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_metrics(self) -> dict:
        """Return runtime performance counters."""
        return {
            "tick_count":    self._tick_count,
            "frame_count":   self._frame_count,
            "frame_rate":    self._frame_count / max(1, self._tick_count),
            "ego_speed_kmh": self.get_vehicle_speed_kmh(),
        }

    def __repr__(self) -> str:
        connected = self._client is not None
        return (
            f"CarlaEnvironment("
            f"server={self._host}:{self._port}, "
            f"connected={connected}, "
            f"ticks={self._tick_count})"
        )
