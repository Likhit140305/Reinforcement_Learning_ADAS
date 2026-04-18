"""
rl_visual_agent.py — Visual Reinforcement Learning Agent for ADAS
=================================================================
Provides VisualRLAgent, which drives the ADAS ego vehicle using camera
images as its primary input.

Two inference backends (hot-swappable):
  1. Heuristic policy (default, zero external deps) — < 1 ms per frame
  2. Optional CNN policy (TensorFlow/Keras)         — < 10 ms target

Action space (mirrors LightweightRLAgent and planner):
    maintain_speed | reduce_speed | emergency_brake
    change_lane_left | change_lane_right

Architecture plug:
    The agent intentionally produces the same action-string vocabulary as
    LightweightRLAgent so it slots into the existing planner.plan_with_rl()
    pathway without any planner modifications.

Usage (heuristic mode):
    agent = VisualRLAgent()
    action, confidence = agent.get_action(frame_84x84x3)

Usage (CNN mode):
    agent = VisualRLAgent(use_cnn=True, model_path="models/visual_rl.h5")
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

ACTIONS = [
    "maintain_speed",
    "reduce_speed",
    "emergency_brake",
    "change_lane_left",
    "change_lane_right",
]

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

        # Performance counters
        self._call_count      = 0
        self._total_time_ms   = 0.0
        self._cnn_mode_active = False

        if use_cnn:
            self._try_load_cnn(model_path)

        logger.info(
            "VisualRLAgent ready — backend=%s  cooldown=%d ticks",
            "CNN" if self._cnn_mode_active else "heuristic",
            self._cooldown_ticks,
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

        # --- Select inference backend ---
        if self._cnn_mode_active and self._model is not None:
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
    # CNN policy (optional, requires TensorFlow ≥ 2.x)
    # ------------------------------------------------------------------

    def _try_load_cnn(self, model_path: Optional[str]) -> None:
        """
        Attempt to load a pre-trained CNN model.
        Silently falls back to heuristic on any failure.
        """
        try:
            import tensorflow as tf  # noqa: PLC0415
            if model_path:
                self._model = tf.keras.models.load_model(model_path)
                logger.info("CNN model loaded from '%s'", model_path)
            else:
                # Build a fresh untrained model (useful for training from scratch)
                self._model = self._build_cnn_model()
                logger.info("Built fresh CNN model (no pre-trained weights).")
            self._cnn_mode_active = True
        except ImportError:
            logger.warning(
                "TensorFlow not found — falling back to heuristic policy. "
                "Install with: pip install tensorflow"
            )
        except Exception as exc:
            logger.warning(
                "CNN load failed (%s) — falling back to heuristic.", exc
            )

    def _build_cnn_model(self):
        """
        Build a lightweight CNN for frame-based driving decisions.

        Architecture:
            Input (84, 84, 3)
            → Conv2D(32, 3×3, relu)
            → MaxPool2D(2×2)
            → Conv2D(64, 3×3, relu)
            → MaxPool2D(2×2)
            → Conv2D(64, 3×3, relu)
            → Flatten
            → Dense(128, relu)
            → Dropout(0.3)
            → Dense(5, softmax)   # one logit per action

        Total parameters: ~350 K — fast enough for < 10 ms inference on CPU.
        """
        try:
            import tensorflow as tf  # noqa: PLC0415

            inputs = tf.keras.Input(shape=(84, 84, 3), name="camera_input")
            x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
            x = tf.keras.layers.MaxPooling2D(2)(x)
            x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
            x = tf.keras.layers.MaxPooling2D(2)(x)
            x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
            x = tf.keras.layers.Flatten()(x)
            x = tf.keras.layers.Dense(128, activation="relu")(x)
            x = tf.keras.layers.Dropout(0.3)(x)
            outputs = tf.keras.layers.Dense(len(ACTIONS), activation="softmax",
                                            name="action_probs")(x)

            model = tf.keras.Model(inputs, outputs, name="visual_rl_cnn")
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
                loss="categorical_crossentropy",
                metrics=["accuracy"],
            )
            logger.info(
                "CNN built — parameters: %s",
                model.count_params()
            )
            return model
        except ImportError:
            return None

    def _cnn_policy(self, image: np.ndarray) -> tuple[str, float]:
        """
        Run the CNN and return (action, confidence).

        Confidence = the softmax probability of the selected action.
        """
        # Add batch dimension: (1, H, W, 3)
        batch = image[np.newaxis, ...]

        try:
            probs = self._model.predict(batch, verbose=0)[0]  # shape (5,)
            action_idx  = int(np.argmax(probs))
            confidence  = float(probs[action_idx])
            action      = ACTIONS[action_idx]
            return action, confidence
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
