"""
carla_env.py — CARLA Environment Wrapper for Visual RL ADAS
============================================================
Manages the full CARLA lifecycle:
  - Server connection
  - Ego-vehicle spawning
  - RGB camera attachment (84×84, normalised [0,1])
  - Waypoint-based navigation (follows roads, obeys traffic rules)
  - Traffic light detection and obedience
  - PID lateral controller for steering (stays on road)
  - Junction handling (random valid turns)
  - High-level RL action → speed/lane control mapping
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

import math
import time
import random
import threading
import logging
from collections import deque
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
    """Import CARLA lazily, trying multiple well-known path strategies."""
    import sys, os, glob

    # The CARLA PythonAPI root (contains the carla package and the dist/ .egg)
    CARLA_PYAPI = r"F:\CARLA_0.9.16\PythonAPI\carla"

    # 1) Try to add the dist .egg (takes precedence over a plain package)
    dist_dir = os.path.join(CARLA_PYAPI, "dist")
    eggs = glob.glob(os.path.join(dist_dir, "carla-*.egg"))
    for egg in eggs:
        if egg not in sys.path:
            sys.path.insert(0, egg)

    # 2) Also add the package directory itself as a fallback
    if CARLA_PYAPI not in sys.path:
        sys.path.insert(0, CARLA_PYAPI)

    try:
        import carla
        return carla
    except ModuleNotFoundError:
        raise ImportError(
            "CARLA Python API not found.\n"
            f"Checked: {dist_dir}\n"
            "Install via: pip install <CARLA_ROOT>/PythonAPI/carla/dist/carla-*.whl"
        )


# ---------------------------------------------------------------------------
# Valid RL actions (speed/lane decisions — steering is automatic)
# ---------------------------------------------------------------------------

_VALID_ACTIONS = {
    "maintain_speed",
    "reduce_speed",
    "emergency_brake",
    "change_lane_left",
    "change_lane_right",
    "turn_left",
    "turn_right",
}

# Target speed (km/h) for each longitudinal action
_SPEED_TARGETS = {
    "maintain_speed":    30.0,
    "reduce_speed":      15.0,
    "emergency_brake":    0.0,
    "change_lane_left":  25.0,
    "change_lane_right": 25.0,
    "turn_left":         15.0,   # slow down for turns
    "turn_right":        15.0,
}


# ---------------------------------------------------------------------------
# PID Controller for lateral (steering) control
# ---------------------------------------------------------------------------

class _PIDLateralController:
    """PID controller that computes steering to follow a target waypoint."""

    def __init__(self, Kp=0.8, Ki=0.02, Kd=0.2, dt=0.05):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self._error_integral = 0.0
        self._prev_error = 0.0

    def reset(self):
        self._error_integral = 0.0
        self._prev_error = 0.0

    def run_step(self, ego_transform, target_waypoint_transform) -> float:
        """Compute steering value in [-1, 1] to reach target waypoint."""
        ego_loc = ego_transform.location
        target_loc = target_waypoint_transform.location

        # Vector from ego to target in world frame
        dx = target_loc.x - ego_loc.x
        dy = target_loc.y - ego_loc.y

        # Ego forward direction (yaw in radians)
        yaw_rad = math.radians(ego_transform.rotation.yaw)
        ego_fwd_x = math.cos(yaw_rad)
        ego_fwd_y = math.sin(yaw_rad)

        # Cross product gives signed lateral error
        # Positive = target is to the right, Negative = target is to the left
        cross = ego_fwd_x * dy - ego_fwd_y * dx
        # Normalise by distance to avoid large errors at close range
        dist = max(math.sqrt(dx * dx + dy * dy), 0.1)
        error = math.atan2(cross, dist)

        # PID
        self._error_integral += error * self.dt
        self._error_integral = max(-1.0, min(1.0, self._error_integral))
        derivative = (error - self._prev_error) / self.dt
        self._prev_error = error

        steer = self.Kp * error + self.Ki * self._error_integral + self.Kd * derivative
        return max(-1.0, min(1.0, steer))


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

        # Speed limits
        self._max_speed_kmh   = config.get("max_speed_kmh", 40.0)
        self._target_speed_kmh = 30.0  # current target, modified by RL action

        # Traffic density (configurable, used in reset)
        self._traffic_count = config.get("traffic_count", 15)

        # Internal state — populated in reset()
        self._client       = None
        self._world        = None
        self._map          = None
        self._ego          = None
        self._camera       = None
        self._traffic_mgr  = None
        self._collision_sensor = None
        self._collision_count  = 0
        self._total_distance   = 0.0
        self._last_transform   = None
        self._traffic_actors: list = []   # NPC vehicles managed by Traffic Manager

        # Thread-safe frame buffer
        self._frame_lock   = threading.Lock()
        self._latest_frame: np.ndarray | None = None  # shape (H, W, 3) float32

        # Waypoint navigation state
        self._waypoint_buffer: list = []     # upcoming waypoints to follow
        self._waypoint_spacing = 3.0         # metres between queued waypoints
        self._waypoint_lookahead = 5.0       # how far ahead to steer toward
        self._buffer_min_size = 10           # refill when below this count
        self._current_waypoint = None        # closest waypoint on the road
        self._lane_change_cooldown = 0       # ticks remaining before next lane change
        self._turn_preference = None         # "left", "right", or None (random)

        # PID lateral controller (auto-steering)
        self._lateral_pid = _PIDLateralController(
            Kp=config.get("pid_kp", 1.2),
            Ki=config.get("pid_ki", 0.0),
            Kd=config.get("pid_kd", 0.3),
            dt=self._fixed_delta,
        )

        # Traffic rule state
        self._stopped_for_red      = False
        self._running_red_light    = False  # True when moving through red
        self._red_light_violations = 0     # cumulative red-light runs
        self._red_light_count      = 0     # how many reds obeyed (stops)
        self._off_road_count       = 0     # ticks spent off-road
        self._is_off_road          = False
        self._lane_deviation       = 0.0   # lateral metres from road centre

        # Control smoothing (EMA filters — prevent jerky actuator changes)
        self._last_throttle  = 0.0
        self._last_steer     = 0.0
        self._last_brake     = 0.0
        self._smooth_alpha   = config.get("control_smooth_alpha", 0.6)
        # alpha=0.6 → new = 0.6*desired + 0.4*previous (smoothed)

        # Action repeat — hold the same RL decision for N simulator ticks
        self._action_repeat  = config.get("action_repeat", 4)

        # Temporal state for observation features
        self._prev_yaw        = 0.0    # degrees
        self._yaw_rate        = 0.0    # deg/s (smoothed)
        self._prev_speed_kmh  = 0.0
        self._acceleration    = 0.0    # m/s² (positive=accel, negative=decel)
        self._heading_error   = 0.0    # ego heading vs road direction (deg)
        self._lane_center_off = 0.0    # signed lateral offset from lane centre (m)
        self._dist_to_stop    = 50.0   # estimated distance to next stop line (m)
        self._tl_state_code   = 0.0    # 0=none, 0.33=green, 0.67=yellow, 1.0=red

        # Oscillation / stability tracking
        self._steer_history        = deque(maxlen=20)  # recent raw steers
        self._steer_sign_changes   = 0  # sign flips in recent history (oscillation)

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
            self._map    = self._world.get_map()
            server_ver   = self._client.get_server_version()
            logger.info("Connected — CARLA server version %s", server_ver)
        except Exception as exc:
            raise CarlaConnectionError(
                f"Cannot connect to CARLA at {self._host}:{self._port}. "
                f"Is the CARLA server running? Error: {exc}"
            ) from exc

        # Apply synchronous mode
        self._apply_world_settings()

        # Enable Traffic Manager in synchronous mode
        if self._sync:
            try:
                self._traffic_mgr = self._client.get_trafficmanager()
                self._traffic_mgr.set_synchronous_mode(True)
                # Make NPC traffic obey traffic lights and speed limits
                self._traffic_mgr.set_global_distance_to_leading_vehicle(2.5)
                logger.info("Traffic Manager configured (sync=True)")
            except Exception as exc:
                logger.warning("Traffic Manager unavailable: %s", exc)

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
        self._collision_count       = 0
        self._collision_detected    = False
        self._total_distance        = 0.0
        self._last_transform        = None
        self._stopped_for_red       = False
        self._running_red_light     = False
        self._red_light_violations  = 0
        self._is_off_road           = False
        self._off_road_count        = 0
        self._red_light_count       = 0
        self._lane_deviation        = 0.0
        self._lane_change_cooldown  = 0
        self._turn_preference       = None
        self._target_speed_kmh      = 30.0

        # Reset temporal / smoothing state
        self._last_throttle    = 0.0
        self._last_steer       = 0.0
        self._last_brake       = 0.0
        self._prev_yaw         = 0.0
        self._yaw_rate         = 0.0
        self._prev_speed_kmh   = 0.0
        self._acceleration     = 0.0
        self._heading_error    = 0.0
        self._lane_center_off  = 0.0
        self._dist_to_stop     = 50.0
        self._tl_state_code    = 0.0
        self._steer_history.clear()
        self._steer_sign_changes = 0

        # Reset PID
        self._lateral_pid.reset()

        self._spawn_ego_vehicle()
        self._init_waypoint_buffer()   # populate initial route waypoints
        self._set_spectator()
        self._attach_rgb_camera()
        self._attach_collision_sensor()
        self._spawn_traffic(num_vehicles=self._traffic_count)

        # Tick a few times so the camera buffer fills
        for _ in range(10):
            self.tick()

        return self.get_frame()

    def _spawn_ego_vehicle(self):
        """Spawn the ego vehicle at a random spawn point."""
        carla = _import_carla()
        bp_library = self._world.get_blueprint_library()
        ego_bp   = bp_library.find(self._ego_bp_name)

        spawn_points = self._map.get_spawn_points()
        if not spawn_points:
            raise CarlaActorError("No spawn points found in the current CARLA map.")

        spawn_tf = random.choice(spawn_points)

        self._ego = self._world.try_spawn_actor(ego_bp, spawn_tf)
        if self._ego is None:
            raise CarlaActorError(
                f"Failed to spawn ego vehicle '{self._ego_bp_name}'. "
                "Trying a different spawn point may help."
            )

        self._ego.set_autopilot(False)  # manual control — RL drives it
        print("[CARLA] Vehicle spawned")
        logger.info(
            "Ego vehicle spawned: %s  at %s",
            self._ego.type_id, spawn_tf.location
        )

    def _spawn_vehicle_ahead(self):
        """Spawn a vehicle directly ahead of the ego vehicle to force an interaction."""
        carla = _import_carla()
        if not self._ego: return
        
        ego_tf = self._ego.get_transform()
        fwd = ego_tf.get_forward_vector()
        distance_ahead = random.uniform(20.0, 40.0)
        spawn_loc = ego_tf.location + carla.Location(x=fwd.x * distance_ahead, y=fwd.y * distance_ahead, z=0.5)
        spawn_tf = carla.Transform(spawn_loc, ego_tf.rotation)
        
        bp_lib = self._world.get_blueprint_library()
        blueprints = [bp for bp in bp_lib.filter("vehicle.*")
                      if bp.id not in ("vehicle.carlamotors.carlacola",
                                       "vehicle.tesla.cybertruck")]
        bp = random.choice(blueprints)
        
        actor = self._world.try_spawn_actor(bp, spawn_tf)
        if actor:
            actor.set_autopilot(True, self._traffic_mgr.get_port() if self._traffic_mgr else 8000)
            self._traffic_actors.append(actor)
            print(f"[CARLA] Obstacle spawned exactly {distance_ahead:.1f}m ahead.")

    # ------------------------------------------------------------------
    # Waypoint-based navigation
    # ------------------------------------------------------------------

    def _init_waypoint_buffer(self):
        """Initialise the waypoint buffer from the ego vehicle's spawn location."""
        if self._ego is None or self._map is None:
            return
        ego_loc = self._ego.get_transform().location
        self._current_waypoint = self._map.get_waypoint(
            ego_loc, project_to_road=True,
            lane_type=_import_carla().LaneType.Driving
        )
        self._waypoint_buffer = []
        self._refill_waypoint_buffer()
        logger.info("Waypoint buffer initialised (%d waypoints)", len(self._waypoint_buffer))

    def _refill_waypoint_buffer(self):
        """
        Extend the waypoint buffer to keep at least _buffer_min_size waypoints
        ahead. At junctions, uses turn_preference if set, otherwise random.
        """
        if not self._current_waypoint:
            return

        # Start from the last waypoint in the buffer, or current
        if self._waypoint_buffer:
            wp = self._waypoint_buffer[-1]
        else:
            wp = self._current_waypoint

        while len(self._waypoint_buffer) < self._buffer_min_size + 15:
            next_wps = wp.next(self._waypoint_spacing)
            if not next_wps:
                break
            # At junctions — use turn preference or pick randomly
            if len(next_wps) > 1:
                wp = self._pick_junction_waypoint(wp, next_wps)
            else:
                wp = next_wps[0]
            self._waypoint_buffer.append(wp)

    def _pick_junction_waypoint(self, current_wp, candidates: list):
        """
        At a junction with multiple candidate waypoints, pick one based on
        self._turn_preference ('left', 'right', or None).
        DEFAULT behaviour (no preference): pick the STRAIGHTEST option.
        Uses the relative yaw angle to classify each candidate.
        """
        current_yaw = current_wp.transform.rotation.yaw
        scored = []
        for wp in candidates:
            wp_yaw = wp.transform.rotation.yaw
            # Normalise angle difference to [-180, 180]
            diff = (wp_yaw - current_yaw + 180) % 360 - 180
            scored.append((diff, wp))

        if self._turn_preference == "left":
            # Most negative yaw difference = leftmost turn
            scored.sort(key=lambda x: x[0])
            choice = scored[0][1]
            used_pref = "left"
            self._turn_preference = None
            logger.info("Junction turn executed: preference was %s", used_pref)
        elif self._turn_preference == "right":
            # Most positive yaw difference = rightmost turn
            scored.sort(key=lambda x: x[0], reverse=True)
            choice = scored[0][1]
            used_pref = "right"
            self._turn_preference = None
            logger.info("Junction turn executed: preference was %s", used_pref)
        else:
            # DEFAULT: pick the straightest option (smallest absolute yaw diff)
            scored.sort(key=lambda x: abs(x[0]))
            choice = scored[0][1]
            logger.debug("Junction: chose straightest branch (yaw diff=%.1f°)",
                         scored[0][0])

        return choice

    def _is_junction_ahead(self, look_ahead_m: float = 20.0) -> bool:
        """
        Check whether any waypoint in the buffer within look_ahead_m is at a junction.
        """
        if self._ego is None or not self._waypoint_buffer:
            return False
        ego_loc = self._ego.get_transform().location
        for wp in self._waypoint_buffer:
            wp_loc = wp.transform.location
            dist = math.sqrt(
                (ego_loc.x - wp_loc.x) ** 2 + (ego_loc.y - wp_loc.y) ** 2
            )
            if dist > look_ahead_m:
                break
            if wp.is_junction:
                return True
        return False

    def _is_dead_end_ahead(self) -> bool:
        """
        Check if the road ahead is a dead-end (no forward waypoints)
        or leads only to non-driving lanes (sidewalk).
        """
        if not self._waypoint_buffer:
            return True
        last_wp = self._waypoint_buffer[-1]
        next_wps = last_wp.next(self._waypoint_spacing)
        if not next_wps:
            return True
        return False

    def _advance_waypoint_buffer(self):
        """
        Remove waypoints the ego has already passed, keep buffer full.
        Also updates self._current_waypoint and detects off-road.
        """
        if self._ego is None or not self._waypoint_buffer:
            return

        ego_loc = self._ego.get_transform().location

        # Pop waypoints that are behind the vehicle (within threshold distance)
        while len(self._waypoint_buffer) > 1:
            wp_loc = self._waypoint_buffer[0].transform.location
            dist = math.sqrt(
                (ego_loc.x - wp_loc.x) ** 2 + (ego_loc.y - wp_loc.y) ** 2
            )
            if dist < self._waypoint_spacing * 1.2:
                self._current_waypoint = self._waypoint_buffer.pop(0)
            else:
                break

        # Refill if running low
        if len(self._waypoint_buffer) < self._buffer_min_size:
            self._refill_waypoint_buffer()

        # Off-road detection: check distance from nearest road waypoint
        nearest_wp = self._map.get_waypoint(
            ego_loc, project_to_road=True,
            lane_type=_import_carla().LaneType.Driving
        )
        if nearest_wp:
            d = math.sqrt(
                (ego_loc.x - nearest_wp.transform.location.x) ** 2 +
                (ego_loc.y - nearest_wp.transform.location.y) ** 2
            )
            self._lane_deviation = d
            self._is_off_road = d > 2.5  # more than 2.5m from road centre
            if self._is_off_road:
                self._off_road_count += 1
        else:
            self._lane_deviation = 99.0
            self._is_off_road = True
            self._off_road_count += 1

    def _get_target_waypoint(self):
        """
        Get the waypoint to steer toward (a few metres ahead in the buffer).
        """
        if not self._waypoint_buffer:
            return self._current_waypoint

        ego_loc = self._ego.get_transform().location
        # Find the first waypoint that is at least _waypoint_lookahead metres away
        for wp in self._waypoint_buffer:
            wp_loc = wp.transform.location
            dist = math.sqrt(
                (ego_loc.x - wp_loc.x) ** 2 + (ego_loc.y - wp_loc.y) ** 2
            )
            if dist >= self._waypoint_lookahead:
                return wp
        # Fallback: use the furthest waypoint
        return self._waypoint_buffer[-1]

    def _try_lane_change(self, direction: str) -> bool:
        """
        Attempt a lane change by switching the waypoint buffer to the
        adjacent lane. Returns True if lane change was possible.
        """
        if self._lane_change_cooldown > 0:
            return False
        if not self._current_waypoint:
            return False

        if direction == "left":
            new_wp = self._current_waypoint.get_left_lane()
        else:
            new_wp = self._current_waypoint.get_right_lane()

        carla = _import_carla()
        # Verify the new lane is a driving lane and same direction
        if (new_wp is not None and
                new_wp.lane_type == carla.LaneType.Driving and
                new_wp.lane_id * self._current_waypoint.lane_id > 0):
            self._current_waypoint = new_wp
            self._waypoint_buffer = []
            self._refill_waypoint_buffer()
            self._lane_change_cooldown = 40  # ~2 seconds at 20 Hz
            logger.info("Lane change %s successful", direction)
            return True
        else:
            logger.debug("Lane change %s not possible (no valid adjacent lane)", direction)
            return False

    # ------------------------------------------------------------------
    # Traffic light detection
    # ------------------------------------------------------------------

    def _check_traffic_light(self) -> bool:
        """
        Check if the ego vehicle is affected by a red or yellow traffic light.
        Returns True if the vehicle should stop.
        """
        if self._ego is None:
            return False

        carla = _import_carla()
        try:
            traffic_light = self._ego.get_traffic_light()
            if traffic_light is not None:
                state = traffic_light.get_state()
                must_stop = state in (
                    carla.TrafficLightState.Red,
                    carla.TrafficLightState.Yellow,
                )
                if must_stop:
                    current_speed = self.get_vehicle_speed_kmh()
                    # Detect red-light running: light is red but car is moving
                    if current_speed > 3.0:
                        if not self._running_red_light:
                            self._red_light_violations += 1
                            self._running_red_light = True
                            logger.warning("RED LIGHT VIOLATION — speed=%.1f km/h",
                                           current_speed)
                    else:
                        self._running_red_light = False
                        if not self._stopped_for_red:
                            self._red_light_count += 1
                            self._stopped_for_red = True
                    return True
                else:
                    self._stopped_for_red = False
                    self._running_red_light = False
                    return False
            else:
                self._stopped_for_red = False
                self._running_red_light = False
                return False
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Speed limit awareness
    # ------------------------------------------------------------------

    def _get_speed_limit(self) -> float:
        """Get the current road speed limit in km/h."""
        if self._ego is None:
            return self._max_speed_kmh
        try:
            limit = self._ego.get_speed_limit()  # km/h
            return min(limit, self._max_speed_kmh)
        except Exception:
            return self._max_speed_kmh

    def _set_spectator(self):
        """Position the CARLA spectator camera behind the ego (third-person chase view)."""
        self._update_spectator()

    def _update_spectator(self):
        """Move spectator to follow the ego vehicle from behind."""
        if self._ego is None or self._world is None:
            return
        try:
            carla = _import_carla()
            ego_tf  = self._ego.get_transform()
            fwd     = ego_tf.get_forward_vector()
            loc     = ego_tf.location
            # Place camera 8m behind and 4m above the vehicle
            cam_loc = carla.Location(
                x=loc.x - fwd.x * 8.0,
                y=loc.y - fwd.y * 8.0,
                z=loc.z + 4.0,
            )
            cam_rot = carla.Rotation(
                pitch=-15.0,
                yaw=ego_tf.rotation.yaw,
                roll=0.0,
            )
            self._world.get_spectator().set_transform(
                carla.Transform(cam_loc, cam_rot)
            )
        except Exception as exc:
            logger.warning("Could not update spectator: %s", exc)

    def _spawn_traffic(self, num_vehicles: int = 40):
        """
        Spawn NPC traffic vehicles managed by CARLA's Traffic Manager.
        All NPCs drive autonomously — the RL agent controls only the ego.
        """
        carla = _import_carla()
        bp_lib     = self._world.get_blueprint_library()
        blueprints = [bp for bp in bp_lib.filter("vehicle.*")
                      if bp.id not in ("vehicle.carlamotors.carlacola",
                                       "vehicle.tesla.cybertruck")]
        spawn_points = self._map.get_spawn_points()
        random.shuffle(spawn_points)

        spawned = 0
        for sp in spawn_points:
            if spawned >= num_vehicles:
                break
            bp = random.choice(blueprints)
            if bp.has_attribute("color"):
                bp.set_attribute("color", random.choice(
                    bp.get_attribute("color").recommended_values
                ))
            actor = self._world.try_spawn_actor(bp, sp)
            if actor is not None:
                actor.set_autopilot(True, self._traffic_mgr.get_port()
                                    if self._traffic_mgr else 8000)
                self._traffic_actors.append(actor)
                spawned += 1

        logger.info("Spawned %d NPC traffic vehicles", spawned)
        print(f"[CARLA] Traffic spawned: {spawned} vehicles")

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

        self._camera.listen(self._camera_callback)
        logger.info(
            "RGB camera attached (%dx%d, FOV=%d°) at (%.1f, %.1f, %.1f)",
            self._img_w, self._img_h, self._fov,
            self._cam_x, self._cam_y, self._cam_z
        )

    def _attach_collision_sensor(self):
        blueprint_library = self._world.get_blueprint_library()
        collision_bp = blueprint_library.find('sensor.other.collision')

        carla = _import_carla()
        transform = carla.Transform(carla.Location(x=0, z=0))

        self._collision_sensor = self._world.spawn_actor(
            collision_bp,
            transform,
            attach_to=self._ego
        )

        self._collision_detected = False

        def on_collision(event):
            self._collision_detected = True
            self._collision_count += 1
            logger.info("Collision detected with %s", event.other_actor.type_id)

        self._collision_sensor.listen(on_collision)
        logger.info("Collision sensor attached")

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
    # Action application (waypoint-based, traffic-law aware)
    # ------------------------------------------------------------------

    def apply_action(self, action: str) -> None:
        """
        Map a high-level RL action to vehicle control.

        Steering is ALWAYS computed by the PID lateral controller following
        the road waypoints. The RL agent only controls:
          - Speed (maintain / reduce / emergency brake)
          - Lane changes (left / right via waypoint lane system)

        Traffic lights override all actions — vehicle stops at red/yellow.
        Speed limit is respected — target speed is capped.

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

        if self._ego is None:
            return

        carla = _import_carla()

        # --- Handle lane changes via waypoint system ---
        if action == "change_lane_left":
            self._try_lane_change("left")
            action = "maintain_speed"  # after initiating, drive normally
        elif action == "change_lane_right":
            self._try_lane_change("right")
            action = "maintain_speed"

        # --- Handle turns at junctions ---
        # Only executed if a junction or dead-end is actually ahead;
        # otherwise the turn is ignored and the car keeps going straight.
        if action in ("turn_left", "turn_right"):
            junction_nearby = self._is_junction_ahead(25.0)
            dead_end        = self._is_dead_end_ahead()
            if junction_nearby or dead_end:
                self._turn_preference = "left" if action == "turn_left" else "right"
                self._waypoint_buffer = []
                self._refill_waypoint_buffer()
                logger.info("Turn %s accepted (junction=%s, dead_end=%s)",
                            action, junction_nearby, dead_end)
            else:
                logger.debug("Turn %s ignored — no junction or dead-end ahead", action)
            action = "maintain_speed"  # speed target after setting turn pref

        # Decrement lane change cooldown
        if self._lane_change_cooldown > 0:
            self._lane_change_cooldown -= 1

        # --- Traffic light override ---
        must_stop = self._check_traffic_light()

        # --- Speed target from RL action, capped by road speed limit ---
        speed_limit = self._get_speed_limit()
        target_speed = min(_SPEED_TARGETS.get(action, 40.0), speed_limit)
        self._target_speed_kmh = target_speed

        # --- If red/yellow light or emergency brake, force stop ---
        if must_stop or action == "emergency_brake":
            target_speed = 0.0

        # --- Longitudinal control: smooth P-controller ---
        current_speed = self.get_vehicle_speed_kmh()
        speed_error   = target_speed - current_speed  # positive = too slow

        if target_speed <= 0.0:
            desired_throttle = 0.0
            desired_brake    = 1.0
        elif speed_error > 5.0:
            # Accelerate — proportional, capped for smoothness
            desired_throttle = float(np.clip(speed_error / 40.0 + 0.3, 0.0, 0.7))
            desired_brake    = 0.0
        elif speed_error > 0.0:
            desired_throttle = float(np.clip(speed_error / 30.0 + 0.15, 0.0, 0.5))
            desired_brake    = 0.0
        elif speed_error > -5.0:
            # Slight overspeed — coast gently
            desired_throttle = 0.05
            desired_brake    = 0.0
        else:
            # Overspeed — gentle braking (never harsh unless emergency)
            desired_throttle = 0.0
            desired_brake    = float(np.clip(abs(speed_error) / 40.0, 0.0, 0.6))

        # --- Lateral control: PID toward next waypoint ---
        target_wp = self._get_target_waypoint()
        if target_wp is not None:
            ego_tf = self._ego.get_transform()
            raw_steer = self._lateral_pid.run_step(ego_tf, target_wp.transform)
        else:
            raw_steer = 0.0

        # Steer capping: tanh keeps it smooth + limits peak magnitude
        # Max steer = 0.45 (covers tight urban turns, prevents overcorrection)
        desired_steer = float(math.tanh(raw_steer * 2.5) * 0.45)

        # --- EMA smoothing: new = alpha * desired + (1-alpha) * previous ---
        # Prevents abrupt flips in steering/throttle/brake
        alpha = self._smooth_alpha
        steer    = alpha * desired_steer    + (1.0 - alpha) * self._last_steer
        throttle = alpha * desired_throttle + (1.0 - alpha) * self._last_throttle
        brake    = alpha * desired_brake    + (1.0 - alpha) * self._last_brake

        # Final clamp
        steer    = float(np.clip(steer,    -0.6, 0.6))
        throttle = float(np.clip(throttle,  0.0, 1.0))
        brake    = float(np.clip(brake,     0.0, 1.0))

        # Throttle-brake mutual exclusion
        if brake > 0.05:
            throttle = 0.0
        if throttle > 0.05:
            brake = 0.0

        # Apply to CARLA
        ctrl = carla.VehicleControl(
            throttle=throttle,
            steer=steer,
            brake=brake,
            hand_brake=False,
            reverse=False,
            manual_gear_shift=False
        )
        self._ego.apply_control(ctrl)

        # Store smoothed state
        self._last_throttle = throttle
        self._last_steer    = steer
        self._last_brake    = brake

        # Track steering for oscillation detection
        self._steer_history.append(steer)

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

        # Keep spectator following the ego vehicle
        self._update_spectator()

        # Advance waypoint buffer (pop passed waypoints, refill, detect off-road)
        self._advance_waypoint_buffer()

        # Calculate distance travelled + temporal features
        curr_transform = self.get_vehicle_transform()
        if curr_transform is not None:
            dx = 0.0
            dy = 0.0
            if self._last_transform is not None:
                dx = curr_transform.location.x - self._last_transform.location.x
                dy = curr_transform.location.y - self._last_transform.location.y
                self._total_distance += (dx**2 + dy**2)**0.5

            # Yaw rate (smoothed): deg/s
            curr_yaw = curr_transform.rotation.yaw
            raw_yaw_rate = ((curr_yaw - self._prev_yaw + 180) % 360 - 180) / self._fixed_delta
            self._yaw_rate  = 0.7 * self._yaw_rate + 0.3 * raw_yaw_rate  # EMA
            self._prev_yaw  = curr_yaw

            # Acceleration (smoothed): km/h/s → convert to m/s²
            curr_speed = self.get_vehicle_speed_kmh()
            raw_acc    = (curr_speed - self._prev_speed_kmh) / self._fixed_delta / 3.6
            self._acceleration  = 0.7 * self._acceleration + 0.3 * raw_acc
            self._prev_speed_kmh = curr_speed

            # Heading error vs road direction (using current waypoint)
            if self._current_waypoint is not None:
                road_yaw  = self._current_waypoint.transform.rotation.yaw
                raw_error = ((curr_yaw - road_yaw + 180) % 360 - 180)
                self._heading_error = raw_error  # degrees [-180, 180]

            # Lane centre offset (signed: + = right of centre, - = left)
            # Use lane_deviation with sign from cross product
            if self._current_waypoint is not None:
                wp_loc  = self._current_waypoint.transform.location
                wp_yaw  = math.radians(self._current_waypoint.transform.rotation.yaw)
                ego_loc = curr_transform.location
                # Vector from waypoint to ego
                ex = ego_loc.x - wp_loc.x
                ey = ego_loc.y - wp_loc.y
                # Road right vector (perpendicular to road forward)
                road_rx = math.sin(wp_yaw)
                road_ry = -math.cos(wp_yaw)
                # Signed lateral offset
                self._lane_center_off = ex * road_rx + ey * road_ry
            else:
                self._lane_center_off = self._lane_deviation

        # Oscillation: count sign changes in steer history
        if len(self._steer_history) >= 4:
            signs = [1 if s > 0.02 else (-1 if s < -0.02 else 0)
                     for s in self._steer_history]
            changes = sum(
                1 for i in range(1, len(signs))
                if signs[i] != 0 and signs[i-1] != 0 and signs[i] != signs[i-1]
            )
            self._steer_sign_changes = changes

        self._last_transform = curr_transform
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

        if hasattr(self, "collision_sensor"):
            try:
                self.collision_sensor.destroy()
            except Exception as exc:
                logger.warning("Error destroying collision sensor: %s", exc)

        if self._collision_sensor is not None:
            try:
                self._collision_sensor.stop()
                actors_to_destroy.append(self._collision_sensor)
            except Exception as exc:
                logger.warning("Error stopping _collision_sensor: %s", exc)
            self._collision_sensor = None

        # Destroy traffic NPC vehicles
        if self._traffic_actors:
            try:
                self._client.apply_batch_sync(
                    [_import_carla().command.DestroyActor(a)
                     for a in self._traffic_actors],
                    True
                )
                logger.info("Destroyed %d NPC traffic actors", len(self._traffic_actors))
            except Exception as exc:
                logger.warning("Error destroying traffic actors: %s", exc)
            self._traffic_actors.clear()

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

    def get_evaluation_metrics(self) -> dict:
        """Return metrics specific for evaluation."""
        return {
            "collisions":          self._collision_count,
            "distance":            self._total_distance,
            "red_lights_obeyed":   self._red_light_count,
            "red_light_violations": self._red_light_violations,
            "off_road_ticks":      self._off_road_count,
            "is_off_road":         self._is_off_road,
            "lane_deviation_avg":  self._lane_deviation,
        }

    def set_traffic_count(self, count: int):
        """Set the number of NPC vehicles to spawn on next reset()."""
        self._traffic_count = max(0, count)

    # ------------------------------------------------------------------
    # Observation vector (for hybrid CNN+MLP policy)
    # ------------------------------------------------------------------

    def get_observation_vector(self) -> np.ndarray:
        """
        Return a 13-dim normalised observation vector encoding:

        [0]  lane_center_offset / 3.0          signed lateral metres [-1,1]
        [1]  heading_error / 45.0              ego vs road heading  [-1,1]
        [2]  speed_kmh / 40.0                  normalised speed      [0,1]
        [3]  acceleration / 5.0               m/s²                  [-1,1]
        [4]  yaw_rate / 30.0                   deg/s                 [-1,1]
        [5]  tl_state_code                     0=none 0.33=grn 0.67=yel 1=red
        [6]  dist_to_stop / 50.0               metres to stop-line   [0,1]
        [7]  last_steer / 0.6                  normalised steer      [-1,1]
        [8]  last_throttle                     [0,1]
        [9]  last_brake                        [0,1]
        [10] junction_ahead (0 or 1)
        [11] is_off_road   (0 or 1)
        [12] steer_oscillation / 10.0          sign-change count     [0,1]
        """
        clamp = lambda v, lo, hi: max(lo, min(hi, v))
        obs = np.array([
            clamp(self._lane_center_off / 3.0,   -1.0, 1.0),
            clamp(self._heading_error  / 45.0,   -1.0, 1.0),
            clamp(self.get_vehicle_speed_kmh() / 40.0, 0.0, 1.5),
            clamp(self._acceleration / 5.0,      -1.0, 1.0),
            clamp(self._yaw_rate     / 30.0,     -1.0, 1.0),
            self._tl_state_code,
            clamp(self._dist_to_stop / 50.0,      0.0, 1.0),
            clamp(self._last_steer   / 0.6,      -1.0, 1.0),
            self._last_throttle,
            self._last_brake,
            1.0 if self._is_junction_ahead(20.0) else 0.0,
            1.0 if self._is_off_road else 0.0,
            clamp(self._steer_sign_changes / 10.0, 0.0, 1.0),
        ], dtype=np.float32)
        return obs

    def apply_action_repeat(self, action: str) -> None:
        """
        Apply the same RL action for self._action_repeat simulator ticks.
        This implements temporal abstraction: the policy runs at ~5 Hz
        while CARLA ticks at 20 Hz, making behavior smoother.
        """
        for _ in range(self._action_repeat):
            self.apply_action(action)
            self.tick()

    def get_traffic_state(self) -> dict:
        """Return current traffic rule compliance state (for reward shaping)."""
        return {
            "is_off_road":            self._is_off_road,
            "stopped_for_red":        self._stopped_for_red,
            "running_red_light":      self._running_red_light,
            "red_light_violations":   self._red_light_violations,
            "speed_limit_kmh":        self._get_speed_limit(),
            "current_speed_kmh":      self.get_vehicle_speed_kmh(),
            "target_speed_kmh":       self._target_speed_kmh,
            "lane_change_cooldown":   self._lane_change_cooldown,
            "lane_deviation":         self._lane_deviation,
            "lane_center_off":        self._lane_center_off,
            "heading_error":          self._heading_error,
            "yaw_rate":               self._yaw_rate,
            "acceleration":           self._acceleration,
            "junction_ahead":         self._is_junction_ahead(20.0),
            "dead_end_ahead":         self._is_dead_end_ahead(),
            "total_distance":         self._total_distance,
            "steer_oscillation":      self._steer_sign_changes,
            "last_steer":             self._last_steer,
            "last_throttle":          self._last_throttle,
            "last_brake":             self._last_brake,
        }

    def __repr__(self) -> str:
        connected = self._client is not None
        return (
            f"CarlaEnvironment("
            f"server={self._host}:{self._port}, "
            f"connected={connected}, "
            f"ticks={self._tick_count})"
        )
