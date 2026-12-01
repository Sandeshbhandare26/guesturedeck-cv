"""AirCommand - Thread-Safe Background CV & Trigger Service

Runs webcam capture, MediaPipe HandLandmarker, gesture classification,
stabilization/rearming, and non-blocking action execution on a worker thread,
providing thread-safe snapshots for the Desktop Overlay and Management UI.
"""

from __future__ import annotations

import threading
import time
from copy import deepcopy
from typing import Any, Callable, Dict, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from app_settings import AppSettings, LocalExecutionLogger, SettingsManager
from guesture_test import (
    CONFIG_PATH,
    DualHandControlManager,
    GestureStabilizer,
    HAND_COLORS,
    MAX_HANDS,
    MODEL_PATH,
    draw_hand,
    normalize_handedness,
    recognize_gesture,
)
from keyboard_engine import ExecutionResult
from shortcut_manager import ShortcutManager


class AirCommandService:
    """Coordinates CV processing, trigger state, and action dispatch off the UI thread."""

    def __init__(
        self,
        settings_manager: Optional[SettingsManager] = None,
        shortcut_manager: Optional[ShortcutManager] = None,
        logger: Optional[LocalExecutionLogger] = None,
    ) -> None:
        self.settings_manager = settings_manager or SettingsManager()
        self.settings: AppSettings = self.settings_manager.settings
        self.logger = logger or LocalExecutionLogger(enabled=self.settings.enable_local_logging)
        self.shortcut_manager = shortcut_manager or ShortcutManager(
            config_path=CONFIG_PATH,
            printer=self.logger.log,
            enforce_allowlist=False,
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

        # Safe startup defaults: STANDBY app_state & DRY_RUN mode
        self.mode: str = "DRY_RUN"  # "DRY_RUN" or "LIVE"
        self.is_paused: bool = False  # Emergency pause override
        self.testing_mode: bool = False  # Disables shortcut execution while testing gestures

        self.control_manager = DualHandControlManager(
            activation_hold_s=self.settings.activation_hold_ms / 1000.0,
            standby_hold_s=self.settings.standby_hold_ms / 1000.0,
            require_release=self.settings.require_control_release,
        )

        self.camera_status: str = "STOPPED"
        self.last_action_text: str = "NONE"
        self.last_action_success: Optional[bool] = None
        self.latest_frame_rgb: Optional[np.ndarray] = None

        self.hand_states: Dict[str, Dict[str, Any]] = self._empty_hand_states()
        self.stabilizers: Dict[str, GestureStabilizer] = self._build_stabilizers()

    def _empty_hand_states(self) -> Dict[str, Dict[str, Any]]:
        return {
            "Left": {
                "detected": False,
                "raw": "NONE",
                "stable": "NONE",
                "status": "IDLE",
                "progress": 0.0,
                "assigned_shortcut": "—",
            },
            "Right": {
                "detected": False,
                "raw": "NONE",
                "stable": "NONE",
                "status": "IDLE",
                "progress": 0.0,
                "assigned_shortcut": "—",
            },
        }

    def _build_stabilizers(self) -> Dict[str, GestureStabilizer]:
        hold_s = self.settings.global_hold_ms / 1000.0
        cooldown_s = self.settings.global_cooldown_ms / 1000.0
        release_s = self.settings.release_ms / 1000.0
        return {
            "Left": GestureStabilizer(
                stability_duration=hold_s,
                cooldown_duration=cooldown_s,
                release_duration=release_s,
            ),
            "Right": GestureStabilizer(
                stability_duration=hold_s,
                cooldown_duration=cooldown_s,
                release_duration=release_s,
            ),
        }

    def apply_settings(self, new_settings: AppSettings) -> None:
        restart_camera = new_settings.camera_index != self.settings.camera_index
        with self._lock:
            self.settings = new_settings
            self.settings_manager.save(new_settings)
            self.logger.enabled = new_settings.enable_local_logging
            for stab in self.stabilizers.values():
                stab.stability_duration = new_settings.global_hold_ms / 1000.0
                stab.cooldown_duration = new_settings.global_cooldown_ms / 1000.0
                stab.release_duration = new_settings.release_ms / 1000.0
            self.control_manager.activation_hold_s = max(0.2, new_settings.activation_hold_ms / 1000.0)
            self.control_manager.standby_hold_s = max(0.2, new_settings.standby_hold_ms / 1000.0)
            self.control_manager.require_release = new_settings.require_control_release

        if restart_camera and self.is_running():
            self.stop()
            self.start()

    def is_running(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def start(self) -> None:
        if self.is_running():
            return
        self._stop_event.clear()
        self.shortcut_manager.keyboard_engine.start_worker()
        self._worker = threading.Thread(
            target=self._run_loop,
            name="AirCommand-CVWorker",
            daemon=True,
        )
        self._worker.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout)
        self._worker = None
        self.shortcut_manager.keyboard_engine.stop_worker(timeout=1.0)
        with self._lock:
            self.camera_status = "STOPPED"

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self.is_paused = paused
            for stab in self.stabilizers.values():
                stab.reset(require_release=True)
            state_label = "PAUSED" if paused else f"ACTIVE ({self.mode})"
            self.logger.log(f"[CONTROL] Execution {state_label}; fresh release required.")

    def set_mode(self, mode: str) -> None:
        if mode not in {"DRY_RUN", "LIVE"}:
            raise ValueError("Mode must be DRY_RUN or LIVE")
        with self._lock:
            self.mode = mode
            self.is_paused = False
            for stab in self.stabilizers.values():
                stab.reset(require_release=True)
            self.logger.log(f"[CONTROL] Mode changed to {mode}; fresh release required.")

    def set_app_state(self, state: str) -> None:
        if state not in {"STANDBY", "ACTIVE"}:
            raise ValueError("State must be STANDBY or ACTIVE")
        with self._lock:
            self.control_manager.app_state = state
            self.control_manager.hold_start = None
            self.control_manager.control_status = "IDLE"
            self.control_manager.control_progress = 0.0
            if state == "STANDBY":
                self.shortcut_manager.keyboard_engine.cancel_pending()
            for stab in self.stabilizers.values():
                stab.reset(require_release=True)
            self.logger.log(f"[CONTROL] App state set to {state}.")

    def set_testing_mode(self, testing: bool) -> None:
        with self._lock:
            self.testing_mode = testing
            for stab in self.stabilizers.values():
                stab.reset(require_release=True)

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "app_state": self.control_manager.app_state,
                "control_status": self.control_manager.control_status,
                "control_progress": self.control_manager.control_progress,
                "mode": self.mode,
                "is_paused": self.is_paused,
                "testing_mode": self.testing_mode,
                "camera_status": self.camera_status,
                "last_action_text": self.last_action_text,
                "last_action_success": self.last_action_success,
                "hand_states": deepcopy(self.hand_states),
                "active_shortcuts": len(self.shortcut_manager.mappings),
                "history": list(self.logger.history[:20]),
            }

    def process_frame_gestures(self, detected_raw: Dict[str, str], current_time: float) -> None:
        """Process classified Left/Right raw gestures in strict priority order.

        1. Evaluate dual-hand system control gestures (ROCK -> ACTIVE, OK -> STANDBY).
        2. Update activation / standby hold timers & handle state transitions.
        3. Only if ACTIVE and not suppressed/paused, evaluate user-configured shortcuts.
        """
        left_detected = "Left" in detected_raw
        right_detected = "Right" in detected_raw
        left_raw = detected_raw.get("Left", "NONE")
        right_raw = detected_raw.get("Right", "NONE")

        new_states = self._empty_hand_states()

        with self._lock:
            transitioned_to, suppress_normal, ctrl_status, ctrl_progress = self.control_manager.evaluate(
                left_detected=left_detected,
                left_gesture=left_raw,
                right_detected=right_detected,
                right_gesture=right_raw,
                current_time=current_time,
            )

            if transitioned_to == "ACTIVE":
                for stab in self.stabilizers.values():
                    stab.reset(require_release=True)
                self.last_action_text = "[SYSTEM] Activated (ACTIVE mode)"
                self.last_action_success = True
                self.logger.log("[SYSTEM] Dual-hand ROCK confirmed -> ACTIVE mode.")
            elif transitioned_to == "STANDBY":
                cancelled = self.shortcut_manager.keyboard_engine.cancel_pending()
                for stab in self.stabilizers.values():
                    stab.reset(require_release=True)
                self.last_action_text = f"[SYSTEM] Entered STANDBY (cancelled {cancelled} pending)"
                self.last_action_success = True
                self.logger.log(f"[SYSTEM] Dual-hand OK confirmed -> STANDBY mode (cancelled {cancelled} pending).")

            is_active = (self.control_manager.app_state == "ACTIVE")
            paused = self.is_paused
            testing = self.testing_mode
            live_mode = (self.mode == "LIVE")

            events_to_dispatch: list[tuple[str, str]] = []

            for hand_name in ("Left", "Right"):
                if hand_name not in detected_raw:
                    self.stabilizers[hand_name].on_tracking_lost(current_time)
                    continue

                raw_gesture = detected_raw[hand_name]

                if not is_active or suppress_normal:
                    # Keep stabilizer reset so stale frames cannot leak into ACTIVE
                    self.stabilizers[hand_name].reset(require_release=False)
                    status_label = ctrl_status if suppress_normal else "STANDBY"
                    new_states[hand_name] = {
                        "detected": True,
                        "raw": raw_gesture,
                        "stable": "NONE",
                        "status": status_label,
                        "progress": ctrl_progress if suppress_normal else 0.0,
                        "assigned_shortcut": "Disabled (STANDBY)" if not is_active else "System Control",
                    }
                    continue

                mapping = self.shortcut_manager.get_mapping_for_gesture(hand_name, raw_gesture)
                hold_s = (mapping.hold_ms / 1000.0) if mapping else None
                cd_s = (mapping.cooldown_ms / 1000.0) if mapping else None
                trig_mode = mapping.trigger_mode if mapping else "once"

                stab = self.stabilizers[hand_name]
                stable_gesture, status, event = stab.update(
                    raw_gesture,
                    current_time,
                    hold_duration=hold_s,
                    cooldown_duration=cd_s,
                    trigger_mode=trig_mode,
                )
                active_mapping = self.shortcut_manager.get_mapping_for_gesture(
                    hand_name,
                    stable_gesture if stable_gesture != "NONE" else raw_gesture,
                )
                assigned_label = (
                    f"{active_mapping.name} ({active_mapping.hotkey})"
                    if active_mapping
                    else "Unmapped"
                )
                new_states[hand_name] = {
                    "detected": True,
                    "raw": raw_gesture,
                    "stable": stable_gesture,
                    "status": status,
                    "progress": stab.progress,
                    "assigned_shortcut": assigned_label,
                }
                if event is not None:
                    events_to_dispatch.append((hand_name, event))

            self.hand_states = new_states

        # Dispatch confirmed events outside lock, re-checking centralized ACTIVE state
        for hand_name, event in events_to_dispatch:
            with self._lock:
                still_active = (self.control_manager.app_state == "ACTIVE") and not self.is_paused
                testing = self.testing_mode
                live_mode = (self.mode == "LIVE")

            if not still_active:
                msg = f"[BLOCKED] Ignored {hand_name}:{event} (STANDBY/PAUSED)"
                self.logger.log(msg)
                with self._lock:
                    self.last_action_text = msg
                    self.last_action_success = None
                continue

            if testing:
                msg = f"[TEST MODE] {hand_name}:{event} (execution suppressed)"
                with self._lock:
                    self.last_action_text = msg
                    self.last_action_success = None
                continue

            res = self.shortcut_manager.handle_event(
                hand_name,
                event,
                live_execution=live_mode,
                async_exec=live_mode,
                callback=self._on_async_result if live_mode else None,
            )
            with self._lock:
                self.last_action_text = res.message
                if not live_mode:
                    self.last_action_success = (res.status == "DRY_RUN")

    def get_latest_frame_rgb(self) -> Optional[np.ndarray]:
        with self._lock:
            if self.latest_frame_rgb is None:
                return None
            return self.latest_frame_rgb.copy()

    def _on_async_result(self, res: ExecutionResult) -> None:
        with self._lock:
            self.last_action_success = res.success
            self.last_action_text = res.message

    def _run_loop(self) -> None:
        detector = None
        camera = None

        try:
            with self._lock:
                self.camera_status = "INITIALIZING"

            base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_hands=MAX_HANDS,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            detector = vision.HandLandmarker.create_from_options(options)

            camera = cv2.VideoCapture(self.settings.camera_index, cv2.CAP_DSHOW)
            if not camera.isOpened():
                with self._lock:
                    self.camera_status = "ERROR (Unavailable)"
                self.logger.log(f"[CAMERA ERROR] Failed to open camera index {self.settings.camera_index}.")
                return

            with self._lock:
                self.camera_status = "CONNECTED"
            self.logger.log(f"[CAMERA] Connected to camera index {self.settings.camera_index}.")

            consecutive_failures = 0
            while not self._stop_event.is_set():
                success, frame = camera.read()
                if not success:
                    consecutive_failures += 1
                    if consecutive_failures == 1:
                        with self._lock:
                            self.camera_status = "WARNING (Frame Drop)"
                        self.logger.log("[CAMERA WARNING] Temporary frame failure; retrying...")
                    if consecutive_failures >= 30:
                        with self._lock:
                            self.camera_status = "DISCONNECTED"
                        self.logger.log("[CAMERA ERROR] Camera disconnected after 30 failed frames.")
                        break
                    time.sleep(0.03)
                    continue

                consecutive_failures = 0
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(rgb_frame),
                )
                result = detector.detect(mp_image)
                current_time = time.monotonic()

                detected_raw: Dict[str, str] = {}

                if result.hand_landmarks:
                    for hand_index, landmarks in enumerate(result.hand_landmarks):
                        hand_name = normalize_handedness(result.handedness[hand_index][0].category_name)
                        if hand_name not in ("Left", "Right"):
                            continue
                        raw_gesture = recognize_gesture(landmarks)
                        detected_raw[hand_name] = raw_gesture
                        draw_hand(frame, landmarks, HAND_COLORS[hand_name])

                self.process_frame_gestures(detected_raw, current_time)

                with self._lock:
                    self.camera_status = "CONNECTED"
                    self.latest_frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                time.sleep(0.005)

        except Exception as exc:
            with self._lock:
                self.camera_status = f"ERROR: {exc}"
            self.logger.log(f"[CV WORKER ERROR] {exc}")
        finally:
            if camera is not None:
                camera.release()
            if detector is not None:
                detector.close()
