"""
rl_visual_agent.py — Visual Reinforcement Learning Agent for ADAS
=================================================================
Provides VisualRLAgent, which drives the ADAS ego vehicle using camera
images as its primary input.

Two inference backends (hot-swappable):
  1. Heuristic policy (default, zero external deps) — < 1 ms per frame
  2. Optional CNN policy (PyTorch, GPU-accelerated)  — < 10 ms target

Action space (DQN training vocab — adas_rl_gui.ACTIONS):
    maintain_speed | accelerate | brake
    change_lane_left | change_lane_right

CARLA planner vocab (mapped via _Q_TO_CARLA):
    maintain_speed | reduce_speed | emergency_brake
    change_lane_left | change_lane_right

Architecture plug:
    Both the Q-table backend and the CNN backend produce raw actions in the
    GUI/DQN vocabulary, then translate to the planner vocabulary through
    _Q_TO_CARLA before returning. This means a model trained inside
    adas_rl_gui drops straight into CARLA with no extra wiring.

Usage (heuristic mode):
    agent = VisualRLAgent()
    action, confidence = agent.get_action(frame_84x84x3)

Usage (CNN mode):
    agent = VisualRLAgent(use_cnn=True, model_path="cnn_model_best.pt")
    action, confidence = agent.get_action(frame_84x84x3, aux={'speed': 55.0})
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Action vocabulary — mirrors adas_rl_gui.ACTIONS exactly so CNN models
# trained in the GUI transfer directly to CARLA without remapping.
ACTIONS = [
    "maintain_speed",   # 0
    "accelerate",       # 1
    "brake",            # 2
    "change_lane_left", # 3
    "change_lane_right",# 4
    "turn_left",        # 5
    "turn_right",       # 6
]

# Alias kept for backward compatibility with Q-table policy
_Q_ACTIONS = ACTIONS

# Mapping from GUI/DQN action → CARLA planner vocabulary
# CARLA planner understands: maintain_speed, reduce_speed, emergency_brake,
# change_lane_left, change_lane_right
_Q_TO_CARLA = {
    "maintain_speed":    "maintain_speed",
    "accelerate":        "maintain_speed",   # map accelerate → maintain in CARLA
    "brake":             "reduce_speed",
    "change_lane_left":  "change_lane_left",
    "change_lane_right": "change_lane_right",
    "turn_left":         "turn_left",
    "turn_right":        "turn_right",
}

# Brightness thresholds for heuristic (applied to centre ROI of image)
_BRIGHTNESS_EMERGENCY = 0.20   # below this  → emergency_brake
_BRIGHTNESS_REDUCE    = 0.42   # below this  → reduce_speed
# High-speed threshold (km/h) used with aux features
_HIGH_SPEED_THRESHOLD = 70.0

# ---------------------------------------------------------------------------
# VisualRLAgent
# ---------------------------------------------------------------------------


class VisualRLAgent:
    """
    Camera-based RL agent for autonomous driving.

    Parameters
    ----------
    model_path : str or None
        Path to a saved Keras model (.h5 or SavedModel dir).
        Ignored when use_cnn=False.
    use_cnn : bool
        If True, attempt to load / use the CNN policy.
        Falls back to heuristic if TensorFlow is unavailable or model fails.
    cooldown_ticks : int
        Number of inference cycles to lock the action after a lane change,
        preventing rapid oscillation.
    history_len : int
        Length of the rolling action-history deque (for diagnostics).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        use_cnn: bool = False,
        cooldown_ticks: int = 5,
        history_len: int = 10,
        q_table_path: Optional[str] = None,
    ):
        self._use_cnn        = use_cnn
        self._model_path     = model_path
        self._cooldown_ticks = cooldown_ticks

        # Runtime state
        self._cooldown_counter: int    = 0
        self._last_action: str         = "maintain_speed"
        self._last_confidence: float   = 0.5
        self.action_history: deque     = deque(maxlen=history_len)

        # CNN model (lazy-loaded)
        self._model = None

        # Q-table policy (loaded from adas_rl_gui training)
        self._q_table: dict          = {}
        self._q_mode_active: bool    = False

        # Performance counters
        self._call_count      = 0
        self._total_time_ms   = 0.0
        self._cnn_mode_active = False

        if q_table_path:
            self.load_q_table(q_table_path)

        if use_cnn and not self._q_mode_active:
            self._try_load_cnn(model_path)

        backend = ("Q-table" if self._q_mode_active
                   else "CNN" if self._cnn_mode_active else "heuristic")
        logger.info(
            "VisualRLAgent ready — backend=%s  cooldown=%d ticks",
            backend, self._cooldown_ticks,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_action(
        self,
        image: np.ndarray,
        aux: Optional[dict] = None
    ) -> tuple[str, float]:
        """
        Infer a driving action from a camera frame.

        Parameters
        ----------
        image : np.ndarray
            Shape (H, W, 3), float32, values in [0, 1].
            Recommended: 84×84 RGB from CARLA camera.
        aux : dict or None
            Optional auxiliary features, e.g. {'speed': 55.0}.
            Used only for heuristic speed override.

        Returns
        -------
        action : str
            One of the five action strings.
        confidence : float
            Confidence in [0, 1].
        """
        t0 = time.perf_counter()

        # --- Action-cooldown lock (prevents lane-oscillation) ---
        if self._cooldown_counter > 0:
            self._cooldown_counter -= 1
            return self._last_action, self._last_confidence

        # --- Validate / preprocess image ---
        image = self._preprocess(image)

        # --- Select inference backend (priority: Q-table > CNN > heuristic) ---
        if self._q_mode_active:
            action, confidence = self._qtable_policy(image, aux)
        elif self._cnn_mode_active and self._model is not None:
            action, confidence = self._cnn_policy(image)
        else:
            action, confidence = self._heuristic_policy(image, aux)

        # --- Apply cooldown after lane changes ---
        if action in ("change_lane_left", "change_lane_right"):
            self._cooldown_counter = self._cooldown_ticks

        # --- Update internal state ---
        self._last_action     = action
        self._last_confidence = confidence
        self.action_history.append((action, confidence))

        # --- Performance tracking ---
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self._call_count    += 1
        self._total_time_ms += elapsed_ms

        if elapsed_ms > 10.0:
            logger.warning(
                "Inference exceeded 10ms budget: %.2fms (call #%d)",
                elapsed_ms, self._call_count
            )

        return action, confidence

    def get_last_action(self) -> str:
        """Return the most recently committed action."""
        return self._last_action

    # ------------------------------------------------------------------
    # Heuristic policy (zero external dependencies)
    # ------------------------------------------------------------------

    def _heuristic_policy(
        self,
        image: np.ndarray,
        aux: Optional[dict]
    ) -> tuple[str, float]:
        """
        Lightweight rule-based policy operating on image statistics.

        Rules (in priority order):
        1. Centre-ROI mean brightness < EMERGENCY threshold
               → emergency_brake (confidence 0.95)
        2. Centre-ROI mean brightness < REDUCE threshold
               → reduce_speed    (confidence 0.80)
        3. High speed + moderately dark ROI
               → reduce_speed    (confidence 0.75)
        4. Default
               → maintain_speed  (confidence 0.60)

        The 'centre ROI' is the middle 40%×40% of the image — this region
        captures the road directly ahead and is most informative for
        obstacle/darkness detection.
        """
        h, w = image.shape[:2]

        # Extract centre region of interest (40% of each dimension)
        y0 = int(h * 0.30); y1 = int(h * 0.70)
        x0 = int(w * 0.30); x1 = int(w * 0.70)
        roi = image[y0:y1, x0:x1]

        mean_brightness = float(roi.mean())
        speed_kmh = float((aux or {}).get("speed", 0.0))

        # Priority 1: Very dark → probable obstacle / blocked road
        if mean_brightness < _BRIGHTNESS_EMERGENCY:
            return "emergency_brake", 0.95

        # Priority 2: Moderately dark → caution
        if mean_brightness < _BRIGHTNESS_REDUCE:
            return "reduce_speed", 0.80

        # Priority 3: High speed + somewhat dark
        if speed_kmh > _HIGH_SPEED_THRESHOLD and mean_brightness < 0.55:
            return "reduce_speed", 0.75

        # Default: road is clear
        return "maintain_speed", 0.60

    # ------------------------------------------------------------------
    # Q-table policy (trained in adas_rl_gui, evaluated in CARLA)
    # ------------------------------------------------------------------

    def load_q_table(self, path: str) -> None:
        """
        Load a Q-table saved by adas_rl_gui.save_q().
        After loading, get_action() uses greedy Q-table dispatch
        instead of heuristic or CNN.
        """
        try:
            data = np.load(path, allow_pickle=True).item()
            self._q_table = {k: np.array(v, dtype=np.float32) for k, v in data.items()}
            self._q_mode_active = True
            logger.info("Q-table loaded: %d states from '%s'", len(self._q_table), path)
            print(f"[Agent] Q-table loaded ({len(self._q_table)} states) -> greedy evaluation mode")
        except FileNotFoundError:
            logger.warning("Q-table file not found: '%s' — falling back to heuristic.", path)
        except Exception as exc:
            logger.warning("Q-table load failed (%s) — falling back to heuristic.", exc)

    def _encode_carla_state(self, speed_kmh: float, aux: Optional[dict]) -> tuple:
        """
        Map CARLA live telemetry to the same discrete state tuple used by
        adas_rl_gui.encode_state():

            (dist_bucket, lane, rel_speed_bucket, left_free, right_free)

        In CARLA mode we derive:
          - dist_bucket  from speed proxy (high speed → treat as far, low → clear)
          - lane         from aux['lane'] if provided, else default 1 (centre)
          - rel_speed    always bucket 1 (unknown without radar)
          - left/right   from aux if provided, else True
        """
        aux = aux or {}

        # Distance bucket: proxy via speed — faster ego = bigger gap assumed
        if speed_kmh > 70:   dist_bucket = 0   # clear
        elif speed_kmh > 50: dist_bucket = 1   # far
        elif speed_kmh > 25: dist_bucket = 2   # medium
        else:                dist_bucket = 3   # near / danger

        lane       = int(aux.get("lane", 1))        # 0=left, 1=centre, 2=right
        rspd       = 1                               # bucket 1 = similar speed
        left_free  = int(aux.get("left_free", 1))
        right_free = int(aux.get("right_free", 1))

        return (dist_bucket, lane, rspd, left_free, right_free)

    def _qtable_policy(
        self,
        image: np.ndarray,
        aux: Optional[dict],
    ) -> tuple[str, float]:
        """
        Greedy Q-table inference.
        CARLA = evaluation only; NO exploration (epsilon=0).
        """
        speed_kmh = float((aux or {}).get("speed", 50.0))
        state     = self._encode_carla_state(speed_kmh, aux)

        if state in self._q_table:
            q_vals  = self._q_table[state]
            best_i  = int(np.argmax(q_vals))
            best_q  = float(q_vals[best_i])
            # Normalise confidence: scale max Q to [0.6, 0.99]
            conf    = min(0.99, max(0.60, 0.60 + best_q / 50.0))
        else:
            # Unseen state: default to maintain_speed
            best_i = 0
            conf   = 0.60

        gui_action   = _Q_ACTIONS[best_i]
        carla_action = _Q_TO_CARLA[gui_action]
        return carla_action, conf

    # ------------------------------------------------------------------
    # CNN policy (optional, requires PyTorch)
    # ------------------------------------------------------------------

    def _try_load_cnn(self, model_path: Optional[str]) -> None:
        """
        Attempt to load a pre-trained CNN model (PyTorch .pt file).
        Silently falls back to heuristic on any failure.
        """
        try:
            import torch  # noqa: PLC0415
            self._torch = torch
            self._device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            model = self._build_cnn_model()
            if model_path:
                state = torch.load(model_path, map_location=self._device,
                                   weights_only=True)
                model.load_state_dict(state)
                logger.info("CNN model loaded from '%s' (device=%s)",
                            model_path, self._device)
            else:
                logger.info("Built fresh CNN model (no pre-trained weights).")
            model.eval()
            self._model = model.to(self._device)
            self._cnn_mode_active = True
        except ImportError:
            logger.warning(
                "PyTorch not found — falling back to heuristic policy. "
                "Install with: pip install torch torchvision"
            )
        except Exception as exc:
            logger.warning(
                "CNN load failed (%s) — falling back to heuristic.", exc
            )

    def _build_cnn_model(self):
        """
        Build a lightweight CNN for frame-based driving decisions (PyTorch).

        Architecture:
            Input (3, 84, 84)   ← channel-first
            → Conv2d(32, 3×3, relu, pad=1) → MaxPool2d(2)
            → Conv2d(64, 3×3, relu, pad=1) → MaxPool2d(2)
            → Conv2d(64, 3×3, relu, pad=1)
            → Flatten → Linear(128, relu)
            → Linear(5)          ← Q-values

        Total parameters: ~3.6 M — fast on GPU, < 10 ms on CPU.
        """
        import torch.nn as nn  # noqa: PLC0415

        class _Net(nn.Module):
            def __init__(self, n_actions):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
                )
                self.head = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(64 * 21 * 21, 128), nn.ReLU(),
                    nn.Linear(128, n_actions),
                )

            def forward(self, x):
                return self.head(self.features(x))

        return _Net(len(ACTIONS))

    def _cnn_policy(self, image: np.ndarray) -> tuple[str, float]:
        """
        Run the CNN and return (action, confidence).

        Uses PyTorch inference with GPU acceleration.
        Confidence is derived by softmax-normalising the raw Q-values
        so it stays in [0, 1].
        """
        try:
            torch = self._torch
            # (H, W, 3) → (1, 3, H, W) float32 tensor
            t = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()
            t = t.to(self._device)

            with torch.no_grad():
                raw = self._model(t).cpu().numpy()[0]  # shape (5,)

            action_idx = int(np.argmax(raw))

            # Normalise to probabilities regardless of output head type
            shifted = raw - raw.max()  # numerical stability
            exp_raw = np.exp(shifted)
            probs   = exp_raw / exp_raw.sum()
            confidence = float(probs[action_idx])

            # Translate GUI/DQN action vocab → CARLA planner vocab so the
            # downstream PathPlanner understands it without any changes.
            gui_action   = ACTIONS[action_idx]
            carla_action = _Q_TO_CARLA[gui_action]
            return carla_action, confidence
        except Exception as exc:
            logger.warning(
                "CNN inference failed (%s) — falling back to heuristic.", exc
            )
            return self._heuristic_policy(image, None)

    # ------------------------------------------------------------------
    # Offline training hooks
    # ------------------------------------------------------------------

    def record_transition(
        self,
        image: np.ndarray,
        action: str,
        reward: float
    ) -> None:
        """
        Store (image, action, reward) for offline supervised/RL training.
        Override or subclass to implement a replay buffer.
        """
        # Default: no-op (subclass to add storage)
        pass

    def train_offline(
        self,
        images: np.ndarray,
        actions: list[str],
        epochs: int = 10,
        batch_size: int = 32,
    ) -> dict:
        """
        Train the CNN on a collected dataset offline.

        Parameters
        ----------
        images  : np.ndarray  shape (N, 84, 84, 3)
        actions : list[str]   length N, each one of ACTIONS
        epochs  : int
        batch_size : int

        Returns
        -------
        dict with training history (loss, accuracy per epoch)
        """
        if not self._cnn_mode_active or self._model is None:
            raise RuntimeError("CNN model not available. Initialise with use_cnn=True.")

        try:
            import tensorflow as tf  # noqa: PLC0415

            # Convert action strings → one-hot labels
            action_idx = np.array([ACTIONS.index(a) for a in actions], dtype=np.int32)
            labels = tf.keras.utils.to_categorical(action_idx, num_classes=len(ACTIONS))

            history = self._model.fit(
                images, labels,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.1,
                verbose=1,
            )
            logger.info("Offline training complete — final loss: %.4f", history.history["loss"][-1])
            return history.history
        except ImportError:
            raise RuntimeError("TensorFlow required for offline training.")

    # ------------------------------------------------------------------
    # Model persistence
    # ------------------------------------------------------------------

    def save_model(self, path: str) -> None:
        """Save the CNN model to a file (.h5 or SavedModel directory)."""
        if self._model is None:
            raise RuntimeError("No CNN model to save.")
        self._model.save(path)
        logger.info("CNN model saved to '%s'", path)

    def load_model(self, path: str) -> None:
        """Load a CNN model from a file, switching to CNN inference mode."""
        self._try_load_cnn(path)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _preprocess(image: np.ndarray) -> np.ndarray:
        """
        Ensure the image is a valid float32 array in [0, 1].
        Accepts uint8 [0,255] and converts automatically.
        """
        if not isinstance(image, np.ndarray):
            image = np.asarray(image, dtype=np.float32)

        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        elif image.dtype != np.float32:
            image = image.astype(np.float32)

        # Clamp to [0, 1] just in case
        np.clip(image, 0.0, 1.0, out=image)
        return image

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_metrics(self) -> dict:
        """Return performance and policy statistics."""
        avg_ms = self._total_time_ms / max(1, self._call_count)
        recent_actions = [a for a, _ in self.action_history]
        action_counts  = {a: recent_actions.count(a) for a in ACTIONS}

        return {
            "backend":          "CNN" if self._cnn_mode_active else "heuristic",
            "total_inferences": self._call_count,
            "avg_inference_ms": round(avg_ms, 3),
            "last_action":      self._last_action,
            "last_confidence":  round(self._last_confidence, 3),
            "cooldown_active":  self._cooldown_counter > 0,
            "recent_actions":   action_counts,
        }

    def __repr__(self) -> str:
        return (
            f"VisualRLAgent("
            f"backend={'CNN' if self._cnn_mode_active else 'heuristic'}, "
            f"calls={self._call_count})"
        )
