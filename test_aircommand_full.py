"""Comprehensive automated test suite for AirCommand (Phases 1–9).

Uses controlled test doubles for OS input/process execution and camera/MediaPipe
so no real keystrokes, app launches, or physical webcam are triggered.
"""

from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List
from unittest.mock import patch

import numpy as np

from aircommand_service import AirCommandService
from app_settings import AppSettings, LocalExecutionLogger, SettingsManager
from guesture_test import GestureStabilizer, SUPPORTED_GESTURES, normalize_handedness, recognize_gesture
from keyboard_engine import KeyboardEngine
from shortcut_manager import ShortcutManager


@dataclass
class FakeLandmark:
    x: float
    y: float
    z: float = 0.0


def _make_hand_landmarks(extended_map: dict[str, bool], thumb_up: bool = False, thumb_down: bool = False, pinch: bool = False) -> List[FakeLandmark]:
    """Generate 21 synthetic MediaPipe hand landmarks matching geometric classifier rules."""
    # Wrist at (0.5, 0.8), middle MCP (lm[9]) at (0.5, 0.6) -> palm_scale = 0.2
    lms = [FakeLandmark(0.5, 0.8) for _ in range(21)]
    lms[0] = FakeLandmark(0.5, 0.8)   # Wrist
    lms[9] = FakeLandmark(0.5, 0.6)   # Middle MCP

    # Index MCP (lm[5])
    lms[5] = FakeLandmark(0.45, 0.62)

    # Thumb: 1, 2(mcp), 3(ip), 4(tip)
    if pinch:
        # Pinch: tip 4 close to tip 8
        lms[2] = FakeLandmark(0.42, 0.70)
        lms[3] = FakeLandmark(0.43, 0.63)
        lms[4] = FakeLandmark(0.44, 0.45)
    elif thumb_up:
        lms[2] = FakeLandmark(0.42, 0.70)
        lms[3] = FakeLandmark(0.42, 0.60)
        lms[4] = FakeLandmark(0.42, 0.45)  # y < lm[2].y - 0.05
    elif thumb_down:
        lms[2] = FakeLandmark(0.42, 0.70)
        lms[3] = FakeLandmark(0.42, 0.78)
        lms[4] = FakeLandmark(0.42, 0.92)  # y > lm[2].y + 0.05
    elif extended_map.get("thumb", False):
        lms[2] = FakeLandmark(0.40, 0.72)
        lms[3] = FakeLandmark(0.35, 0.68)
        lms[4] = FakeLandmark(0.28, 0.64)
    else:
        lms[2] = FakeLandmark(0.43, 0.72)
        lms[3] = FakeLandmark(0.45, 0.73)
        lms[4] = FakeLandmark(0.46, 0.74)

    # Fingers: (mcp, pip, dip, tip)
    finger_defs = [
        ("index", 5, 6, 7, 8, 0.44),
        ("middle", 9, 10, 11, 12, 0.50),
        ("ring", 13, 14, 15, 16, 0.56),
        ("pinky", 17, 18, 19, 20, 0.62),
    ]
    for name, mcp, pip, dip, tip, x_pos in finger_defs:
        lms[mcp] = FakeLandmark(x_pos, 0.60)
        lms[pip] = FakeLandmark(x_pos, 0.50)
        if pinch and name == "index":
            lms[dip] = FakeLandmark(0.44, 0.47)
            lms[tip] = FakeLandmark(0.44, 0.45)
        elif extended_map.get(name, False):
            lms[dip] = FakeLandmark(x_pos, 0.40)
            lms[tip] = FakeLandmark(x_pos, 0.30)  # dist to wrist 0.50 > pip dist 0.30 * 1.12
        else:
            lms[dip] = FakeLandmark(x_pos, 0.58)
            lms[tip] = FakeLandmark(x_pos, 0.68)  # dist to wrist 0.12 < pip dist 0.30

    return lms


class FakeBackend:
    """Controlled test double recording all OS action invocations."""

    def __init__(self) -> None:
        self.calls: List[tuple] = []
        self.should_fail = False

    def press_key(self, key: str) -> None:
        if self.should_fail:
            raise RuntimeError("Simulated press_key error")
        self.calls.append(("key", key))

    def hotkey(self, keys: List[str]) -> None:
        if self.should_fail:
            raise RuntimeError("Simulated hotkey error")
        self.calls.append(("hotkey", list(keys)))

    def open_url(self, url: str) -> None:
        if self.should_fail:
            raise RuntimeError("Simulated open_url error")
        self.calls.append(("open_url", url))

    def open_path(self, target: str) -> None:
        if self.should_fail:
            raise RuntimeError("Simulated open_path error")
        self.calls.append(("open_path", target))

    def launch_process(self, exe_path: str, args: List[str]) -> None:
        if self.should_fail:
            raise RuntimeError("Simulated launch_process error")
        self.calls.append(("launch_process", exe_path, list(args)))


class TestAirCommandComprehensive(unittest.TestCase):
    """Covers Phases 1–9 without touching physical hardware or OS desktop."""

    def setUp(self) -> None:
        self.backend = FakeBackend()
        self.logs: List[str] = []
        self.engine = KeyboardEngine(
            backend=self.backend,
            printer=self.logs.append,
            enforce_allowlist=False,
        )

    # -------------------------------------------------------------------------
    # Gesture Classification (Scenario 6)
    # -------------------------------------------------------------------------
    def test_supported_gesture_classification(self):
        cases = [
            ("OPEN PALM", _make_hand_landmarks({"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True})),
            ("CLOSED FIST", _make_hand_landmarks({"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False})),
            ("PEACE SIGN", _make_hand_landmarks({"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False})),
            ("POINTING UP", _make_hand_landmarks({"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False})),
            ("THREE FINGERS", _make_hand_landmarks({"thumb": False, "index": True, "middle": True, "ring": True, "pinky": False})),
            ("FOUR FINGERS", _make_hand_landmarks({"thumb": False, "index": True, "middle": True, "ring": True, "pinky": True})),
            ("ROCK SIGN", _make_hand_landmarks({"thumb": False, "index": True, "middle": False, "ring": False, "pinky": True})),
            ("SHAKA", _make_hand_landmarks({"thumb": True, "index": False, "middle": False, "ring": False, "pinky": True})),
            ("THUMBS UP", _make_hand_landmarks({}, thumb_up=True)),
            ("THUMBS DOWN", _make_hand_landmarks({}, thumb_down=True)),
            ("PINCH", _make_hand_landmarks({}, pinch=True)),
            ("OK SIGN", _make_hand_landmarks({"middle": True, "ring": True, "pinky": True}, pinch=True)),
        ]
        for expected, lms in cases:
            self.assertIn(expected, SUPPORTED_GESTURES)
            self.assertEqual(recognize_gesture(lms), expected)

    def test_mirrored_handedness_normalization(self):
        """Verify MediaPipe mirrored-frame labels map Left<->Right without altering preview flip."""
        self.assertEqual(normalize_handedness("Left"), "Right")
        self.assertEqual(normalize_handedness("Right"), "Left")
        self.assertEqual(normalize_handedness("Unknown"), "Unknown")

    # -------------------------------------------------------------------------
    # Phase 2: Multi-Action Engine (Scenarios 12, 13, 18)
    # -------------------------------------------------------------------------
    def test_all_action_types_with_mock_backend(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_file = Path(tmpdir) / "note.txt"
            tmp_file.write_text("hello", encoding="utf-8")

            # Single key
            self.assertTrue(self.engine.execute_action({"type": "key", "key": "space"}).success)
            # Hotkey
            self.assertTrue(self.engine.execute_action({"type": "hotkey", "keys": ["ctrl", "c"]}).success)
            # Sequence
            self.assertTrue(self.engine.execute_action({
                "type": "sequence",
                "steps": [{"type": "key", "key": "a"}, {"type": "delay", "ms": 1}, {"type": "hotkey", "keys": ["ctrl", "a"]}],
            }).success)
            # Media
            self.assertTrue(self.engine.execute_action({"type": "media", "command": "play_pause"}).success)
            # Volume
            self.assertTrue(self.engine.execute_action({"type": "volume", "command": "up", "steps": 2}).success)
            # Window
            self.assertTrue(self.engine.execute_action({"type": "window", "command": "show_desktop"}).success)
            # URL
            self.assertTrue(self.engine.execute_action({"type": "open_url", "url": "https://example.com"}).success)
            # Folder & File
            self.assertTrue(self.engine.execute_action({"type": "open_folder", "path": tmpdir}).success)
            self.assertTrue(self.engine.execute_action({"type": "open_file", "path": str(tmp_file)}).success)
            # App & Authorized custom exe (using python executable as real existing binary)
            import sys
            self.assertTrue(self.engine.execute_action({"type": "open_app", "path": sys.executable}).success)
            self.assertTrue(self.engine.execute_action({"type": "custom_exe", "path": sys.executable, "authorized": True}).success)

            # Unauthorized custom_exe rejected
            res_unauth = self.engine.execute_action({"type": "custom_exe", "path": sys.executable, "authorized": False})
            self.assertFalse(res_unauth.success)
            self.assertEqual(res_unauth.error, "INVALID_PARAMS")

            # Invalid paths rejected cleanly
            self.assertFalse(self.engine.execute_action({"type": "open_file", "path": str(Path(tmpdir) / "missing.txt")}).success)
            self.assertFalse(self.engine.execute_action({"type": "open_folder", "path": str(Path(tmpdir) / "missing_dir")}).success)
            self.assertFalse(self.engine.execute_action({"type": "open_url", "url": "ftp://invalid.com"}).success)

    def test_async_non_blocking_execution(self):
        done_results = []
        self.engine.execute_async({"type": "volume", "command": "up"}, callback=done_results.append)
        deadline = time.monotonic() + 2.0
        while not done_results and time.monotonic() < deadline:
            time.sleep(0.01)
        self.engine.stop_worker()
        self.assertEqual(len(done_results), 1)
        self.assertTrue(done_results[0].success)
        self.assertEqual(self.backend.calls, [("key", "volumeup")])

    # -------------------------------------------------------------------------
    # Phase 3: Continuous Trigger & Per-Mapping Hold/Cooldown (Scenarios 8–11, 23)
    # -------------------------------------------------------------------------
    def test_continuous_trigger_mode_and_simultaneous_hands(self):
        left_stab = GestureStabilizer(stability_duration=0.2, cooldown_duration=0.3, release_duration=0.5, repeat_interval=0.1)
        right_stab = GestureStabilizer(stability_duration=0.2, cooldown_duration=0.3, release_duration=0.5, repeat_interval=0.1)

        # Both hands trigger simultaneously
        for i in range(5):
            left_stab.update("PEACE SIGN", 1.0 + i * 0.02, hold_duration=0.2, trigger_mode="once")
            right_stab.update("THUMBS UP", 1.0 + i * 0.02, hold_duration=0.2, trigger_mode="continuous")

        _, _, l_ev = left_stab.update("PEACE SIGN", 1.30, hold_duration=0.2, trigger_mode="once")
        _, _, r_ev = right_stab.update("THUMBS UP", 1.30, hold_duration=0.2, trigger_mode="continuous")
        self.assertEqual(l_ev, "PEACE SIGN")
        self.assertEqual(r_ev, "THUMBS UP")

        # Hold both at 1.45 -> Left stays silent (once), Right repeats (continuous)
        _, _, l_ev2 = left_stab.update("PEACE SIGN", 1.45, hold_duration=0.2, trigger_mode="once")
        _, _, r_ev2 = right_stab.update("THUMBS UP", 1.45, hold_duration=0.2, trigger_mode="continuous")
        self.assertIsNone(l_ev2)
        self.assertEqual(r_ev2, "THUMBS UP")

    # -------------------------------------------------------------------------
    # Phase 4: CRUD, Conflicts, Persistence (Scenarios 7, 14–18)
    # -------------------------------------------------------------------------
    def test_shortcut_crud_conflicts_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Path(tmpdir) / "shortcuts.json"
            mgr = ShortcutManager(config_path=cfg, keyboard_engine=self.engine, printer=self.logs.append)
            self.assertEqual(len(mgr.entries), 0)

            e1 = mgr.create_mapping("Vol Up", "Right", "THUMBS UP", {"type": "volume", "command": "up"}, hold_ms=300, cooldown_ms=200, trigger_mode="continuous")
            e2 = mgr.create_mapping("Copy", "Left", "CLOSED FIST", {"type": "hotkey", "keys": ["ctrl", "c"]})
            self.assertEqual(len(mgr.entries), 2)
            self.assertTrue(cfg.exists())

            # Edit
            mgr.update_mapping(e2.id, name="Copy Selection", hold_ms=450)
            self.assertEqual(mgr.get_mapping_for_gesture("Left", "CLOSED FIST").name, "Copy Selection")

            # Disable
            mgr.set_mapping_enabled(e2.id, False)
            self.assertIsNone(mgr.get_mapping_for_gesture("Left", "CLOSED FIST"))
            mgr.set_mapping_enabled(e2.id, True)

            # Conflict detection
            e3 = mgr.create_mapping("Duplicate Vol Up", "Right", "THUMBS UP", {"type": "volume", "command": "down"})
            conflicts = mgr.detect_conflicts()
            self.assertEqual(len(conflicts), 1)
            self.assertEqual(conflicts[0][0], "Right:THUMBS UP")

            # Explicit test action
            test_res = mgr.test_mapping(e1.id)
            self.assertTrue(test_res.success)
            self.assertIn(("key", "volumeup"), self.backend.calls)

            # Delete
            self.assertTrue(mgr.delete_mapping(e3.id))
            self.assertEqual(len(mgr.detect_conflicts()), 0)

            # Reload from persisted JSON
            mgr2 = ShortcutManager(config_path=cfg, keyboard_engine=self.engine, printer=self.logs.append)
            self.assertEqual(len(mgr2.entries), 2)
            self.assertEqual(mgr2.get_mapping_for_gesture("Right", "THUMBS UP").trigger_mode, "continuous")

    # -------------------------------------------------------------------------
    # Phase 5–8: Settings, Service Startup, Pause, Shutdown, Camera Disconnect (Scenarios 1, 2, 19–22)
    # -------------------------------------------------------------------------
    def test_settings_persistence_and_service_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            s_path = Path(tmpdir) / "settings.json"
            sm = SettingsManager(s_path)
            s = sm.settings
            s.global_hold_ms = 650
            s.overlay_opacity = 0.85
            sm.save(s)

            sm2 = SettingsManager(s_path)
            self.assertEqual(sm2.settings.global_hold_ms, 650)
            self.assertEqual(sm2.settings.overlay_opacity, 0.85)

            cfg = Path(tmpdir) / "shortcuts.json"
            mgr = ShortcutManager(config_path=cfg, keyboard_engine=self.engine, printer=self.logs.append)
            logger = LocalExecutionLogger(log_path=Path(tmpdir) / "air.log", enabled=True)
            svc = AirCommandService(settings_manager=sm2, shortcut_manager=mgr, logger=logger)

            # Safe startup state: STANDBY, DRY_RUN, not paused
            snap = svc.get_snapshot()
            self.assertEqual(snap["app_state"], "STANDBY")
            self.assertFalse(snap["is_paused"])
            self.assertEqual(snap["mode"], "DRY_RUN")
            self.assertEqual(snap["camera_status"], "STOPPED")

            # Mode & Emergency Pause controls
            svc.set_mode("LIVE")
            self.assertFalse(svc.get_snapshot()["is_paused"])
            self.assertEqual(svc.get_snapshot()["mode"], "LIVE")

            svc.set_paused(True)
            self.assertTrue(svc.get_snapshot()["is_paused"])
            svc.stop()

    def test_camera_disconnection_in_service(self):
        """Verify AirCommandService handles camera unavailable/disconnection without crashing."""
        class FakeCap:
            def isOpened(self):
                return True
            def read(self):
                return False, None
            def release(self):
                pass

        class FakeDetector:
            def detect(self, img):
                return None
            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmpdir:
            sm = SettingsManager(Path(tmpdir) / "settings.json")
            mgr = ShortcutManager(config_path=Path(tmpdir) / "shortcuts.json", keyboard_engine=self.engine, printer=self.logs.append)
            logger = LocalExecutionLogger(log_path=Path(tmpdir) / "air.log", enabled=False)
            svc = AirCommandService(settings_manager=sm, shortcut_manager=mgr, logger=logger)

            with patch("aircommand_service.cv2.VideoCapture", return_value=FakeCap()), \
                 patch("aircommand_service.vision.HandLandmarker.create_from_options", return_value=FakeDetector()):
                svc.start()
                deadline = time.monotonic() + 3.0
                while svc.is_running() and time.monotonic() < deadline:
                    time.sleep(0.05)
                snap = svc.get_snapshot()
                svc.stop()
                self.assertEqual(snap["camera_status"], "DISCONNECTED")

    # -------------------------------------------------------------------------
    # Dual-Hand Activation & Standby System (All 16 Scenarios)
    # -------------------------------------------------------------------------
    def _build_live_service(self, tmpdir: str) -> AirCommandService:
        sm = SettingsManager(Path(tmpdir) / "settings.json")
        cfg = Path(tmpdir) / "shortcuts.json"
        mgr = ShortcutManager(config_path=cfg, keyboard_engine=self.engine, printer=self.logs.append)
        mgr.create_mapping("Copy", "Left", "PEACE SIGN", {"type": "hotkey", "keys": ["ctrl", "c"]}, hold_ms=150, cooldown_ms=100)
        mgr.create_mapping("Left Rock Shortcut", "Left", "ROCK SIGN", {"type": "key", "key": "a"}, hold_ms=150, cooldown_ms=100)
        logger = LocalExecutionLogger(log_path=Path(tmpdir) / "air.log", enabled=False)
        svc = AirCommandService(settings_manager=sm, shortcut_manager=mgr, logger=logger)
        svc.set_mode("LIVE")
        return svc

    def test_dual_hand_activation_and_standby_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            svc = self._build_live_service(tmpdir)

            # 1. Application startup -> STANDBY
            self.assertEqual(svc.get_snapshot()["app_state"], "STANDBY")

            # 2. Normal gestures during standby -> No action executed
            for i in range(6):
                svc.process_frame_gestures({"Left": "PEACE SIGN"}, 1.0 + i * 0.1)
            self.assertEqual(len(self.backend.calls), 0)

            # 3. Single-hand ROCK -> No activation
            for i in range(15):
                svc.process_frame_gestures({"Left": "ROCK SIGN"}, 2.0 + i * 0.1)
            self.assertEqual(svc.get_snapshot()["app_state"], "STANDBY")
            self.assertEqual(len(self.backend.calls), 0)

            # 4. Both hands ROCK for < 1 second (0.7s) -> No activation
            svc.process_frame_gestures({"Left": "ROCK SIGN", "Right": "ROCK SIGN"}, 4.0)
            svc.process_frame_gestures({"Left": "ROCK SIGN", "Right": "ROCK SIGN"}, 4.7)
            snap = svc.get_snapshot()
            self.assertEqual(snap["app_state"], "STANDBY")
            self.assertEqual(snap["control_status"], "ACTIVATING")
            self.assertAlmostEqual(snap["control_progress"], 0.7, places=2)

            # 13. One hand disappears during confirmation -> timer resets
            svc.process_frame_gestures({"Left": "ROCK SIGN"}, 4.8)
            snap = svc.get_snapshot()
            self.assertEqual(snap["control_status"], "IDLE")
            self.assertEqual(snap["control_progress"], 0.0)

            # 5. Both hands ROCK for 1 second -> ACTIVE
            svc.process_frame_gestures({"Left": "ROCK SIGN", "Right": "ROCK SIGN"}, 5.0)
            svc.process_frame_gestures({"Left": "ROCK SIGN", "Right": "ROCK SIGN"}, 6.05)
            snap = svc.get_snapshot()
            self.assertEqual(snap["app_state"], "ACTIVE")

            # 6. Continue holding both ROCK gestures -> no shortcut execution or repeated transition
            for i in range(10):
                svc.process_frame_gestures({"Left": "ROCK SIGN", "Right": "ROCK SIGN"}, 6.1 + i * 0.1)
            self.assertEqual(svc.get_snapshot()["app_state"], "ACTIVE")
            self.assertEqual(len(self.backend.calls), 0)

            # 7. Release activation gestures -> normal gesture commands enabled
            svc.process_frame_gestures({"Left": "OPEN PALM", "Right": "OPEN PALM"}, 7.5)
            self.assertEqual(svc.get_snapshot()["control_status"], "IDLE")

            # 8. Configured gesture in ACTIVE mode -> assigned action executes
            for i in range(6):
                svc.process_frame_gestures({"Left": "PEACE SIGN"}, 8.0 + i * 0.05)
            # Wait briefly for async worker
            deadline = time.monotonic() + 2.0
            while not self.backend.calls and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(self.backend.calls, [("hotkey", ["ctrl", "c"])])

            # 9. Single-hand OK -> No standby transition
            for i in range(15):
                svc.process_frame_gestures({"Right": "OK SIGN"}, 9.0 + i * 0.1)
            self.assertEqual(svc.get_snapshot()["app_state"], "ACTIVE")

            # 10. Both hands OK for < 1 second -> No standby transition
            svc.process_frame_gestures({"Left": "OK SIGN", "Right": "OK SIGN"}, 11.0)
            svc.process_frame_gestures({"Left": "OK SIGN", "Right": "OK SIGN"}, 11.6)
            snap = svc.get_snapshot()
            self.assertEqual(snap["app_state"], "ACTIVE")
            self.assertEqual(snap["control_status"], "ENTERING_STANDBY")
            self.assertAlmostEqual(snap["control_progress"], 0.6, places=2)

            # 14. Queue a pending shortcut, then complete standby transition -> cancelled
            self.engine._queue.put(({"type": "key", "key": "z"}, None))
            svc.process_frame_gestures({"Left": "OK SIGN", "Right": "OK SIGN"}, 12.05)
            # 11. Both hands OK for 1 second -> STANDBY
            self.assertEqual(svc.get_snapshot()["app_state"], "STANDBY")
            self.assertTrue(self.engine._queue.empty(), "Pending shortcut must be cancelled on STANDBY")

            # 12. Normal gestures after deactivation -> No action executed
            self.backend.calls.clear()
            svc.process_frame_gestures({"Left": "OPEN PALM", "Right": "OPEN PALM"}, 12.5)
            for i in range(8):
                svc.process_frame_gestures({"Left": "PEACE SIGN"}, 13.0 + i * 0.05)
            time.sleep(0.05)
            self.assertEqual(len(self.backend.calls), 0)

            # 15. Repeated activation and deactivation
            svc.process_frame_gestures({"Left": "ROCK SIGN", "Right": "ROCK SIGN"}, 14.0)
            svc.process_frame_gestures({"Left": "ROCK SIGN", "Right": "ROCK SIGN"}, 15.05)
            self.assertEqual(svc.get_snapshot()["app_state"], "ACTIVE")
            svc.process_frame_gestures({"Left": "OPEN PALM", "Right": "OPEN PALM"}, 15.2)
            svc.process_frame_gestures({"Left": "OK SIGN", "Right": "OK SIGN"}, 16.0)
            svc.process_frame_gestures({"Left": "OK SIGN", "Right": "OK SIGN"}, 17.05)
            self.assertEqual(svc.get_snapshot()["app_state"], "STANDBY")

            svc.stop()

            # 16. Application restart -> STANDBY
            svc2 = self._build_live_service(tmpdir)
            self.assertEqual(svc2.get_snapshot()["app_state"], "STANDBY")
            svc2.stop()


if __name__ == "__main__":
    unittest.main()
