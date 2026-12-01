"""Automated unit and integration boundary tests for AirCommand keyboard action engine and shortcut manager.

Requires no webcam, GUI, or physical keyboard; runs fully in offline headless environments.
Mocks the keyboard executor to verify security allowlist, rearm logic, and execution boundaries.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from guesture_test import GestureStabilizer
from keyboard_engine import DEFAULT_KEYBOARD_ALLOWLIST, KeyboardEngine
from shortcut_manager import (
    DEFAULT_CONFIG_PATH,
    EventResult,
    ShortcutManager,
)


class TestAirCommandMilestone4(unittest.TestCase):
    """Test suite covering safe keyboard execution, allowlisting, rearming, and mode controls."""

    def setUp(self):
        self.output_buffer = io.StringIO()
        self.executed_keys: list[list[str]] = []
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.fixture_config_path = Path(self._tmp_dir.name) / "shortcuts.json"
        self.fixture_config_path.write_text(
            json.dumps({
                "version": "1.0",
                "mappings": {
                    "Left:PEACE SIGN": {"name": "Copy", "action_type": "hotkey", "hotkey": "ctrl+c"},
                    "Right:PEACE SIGN": {"name": "Paste", "action_type": "hotkey", "hotkey": "ctrl+v"},
                    "Right:THUMBS UP": {"name": "Save", "action_type": "hotkey", "hotkey": "ctrl+s"},
                },
            }),
            encoding="utf-8",
        )

    def tearDown(self):
        self._tmp_dir.cleanup()

    def _mock_executor(self, keys: list[str]) -> None:
        """Mock keyboard executor capturing sent key combinations."""
        self.executed_keys.append(keys)

    def _create_engine(self, allowlist=None, executor=None):
        return KeyboardEngine(
            allowlist=allowlist,
            executor=executor or self._mock_executor,
            printer=lambda msg: self.output_buffer.write(msg + "\n"),
        )

    def _create_manager(self, config_path=None, keyboard_engine=None):
        engine = keyboard_engine or self._create_engine()
        return ShortcutManager(
            config_path=config_path or self.fixture_config_path,
            printer=lambda msg: self.output_buffer.write(msg + "\n"),
            keyboard_engine=engine,
        )

    # -------------------------------------------------------------------------
    # Milestone 3 Baseline Regressions
    # -------------------------------------------------------------------------

    def test_default_config_loading(self):
        """Verify the repository's default shortcuts.json and fixture config load cleanly."""
        self.assertTrue(DEFAULT_CONFIG_PATH.exists(), "Default shortcuts.json must exist")
        user_manager = self._create_manager(config_path=DEFAULT_CONFIG_PATH)
        self.assertIsInstance(user_manager.mappings, dict)

        manager = self._create_manager()
        self.assertIn("Left:PEACE SIGN", manager.mappings)
        self.assertIn("Right:PEACE SIGN", manager.mappings)
        self.assertIn("Right:THUMBS UP", manager.mappings)

        self.assertEqual(manager.mappings["Left:PEACE SIGN"].hotkey, "ctrl+c")
        self.assertEqual(manager.mappings["Right:PEACE SIGN"].hotkey, "ctrl+v")
        self.assertEqual(manager.mappings["Right:THUMBS UP"].hotkey, "ctrl+s")

    def test_dry_run_is_default(self):
        """Verify that dry-run mode is the default and does not invoke the keyboard backend."""
        manager = self._create_manager()

        res = manager.handle_event("Left", "PEACE SIGN")
        self.assertEqual(res.status, "DRY_RUN")
        self.assertEqual(len(self.executed_keys), 0, "Dry-run must never call keyboard executor")
        self.assertIn("[DRY RUN] Left:PEACE SIGN -> Copy (ctrl+c)", self.output_buffer.getvalue())

    def test_unmapped_gestures(self):
        """Verify unmapped gestures produce [UNMAPPED] diagnostics without executing."""
        manager = self._create_manager()

        result = manager.handle_event("Left", "OPEN PALM", live_execution=True)
        self.assertEqual(result.status, "UNMAPPED")
        self.assertIsNone(result.action)
        self.assertEqual(len(self.executed_keys), 0)
        self.assertIn("[UNMAPPED] Left:OPEN PALM", self.output_buffer.getvalue())

    def test_missing_config_file(self):
        """Verify missing config handles gracefully with clear diagnostic and empty mappings."""
        non_existent_path = Path("non_existent_shortcuts_config_12345.json")
        manager = self._create_manager(config_path=non_existent_path)

        self.assertEqual(len(manager.mappings), 0)
        output = self.output_buffer.getvalue()
        self.assertIn("[CONFIG WARNING] Configuration file not found", output)

        result = manager.handle_event("Right", "THUMBS UP", live_execution=True)
        self.assertEqual(result.status, "UNMAPPED")
        self.assertEqual(len(self.executed_keys), 0)

    def test_malformed_json(self):
        """Verify malformed JSON syntax is caught with a clear diagnostic without crashing."""
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json", encoding="utf-8") as f:
            f.write("{ invalid json: this is broken, ")
            temp_path = Path(f.name)

        try:
            manager = self._create_manager(config_path=temp_path)
            self.assertEqual(len(manager.mappings), 0)
            output = self.output_buffer.getvalue()
            self.assertIn("[CONFIG ERROR] Malformed JSON", output)
        finally:
            temp_path.unlink(missing_ok=True)

    def test_invalid_json_root_and_mappings_type(self):
        """Verify non-dictionary root or mappings field is reported clearly."""
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json", encoding="utf-8") as f:
            json.dump(["not", "a", "dict"], f)
            temp_path = Path(f.name)

        try:
            manager = self._create_manager(config_path=temp_path)
            self.assertEqual(len(manager.mappings), 0)
            self.assertIn("[CONFIG ERROR] Invalid root", self.output_buffer.getvalue())
        finally:
            temp_path.unlink(missing_ok=True)

    def test_invalid_entries_and_unsupported_actions(self):
        """Verify malformed keys, empty hotkeys, and unsupported action types are skipped with warnings."""
        test_data = {
            "mappings": {
                "NO_COLON_KEY": {"hotkey": "ctrl+c"},
                "UnknownHand:PEACE SIGN": {"hotkey": "ctrl+c"},
                "Left:": {"hotkey": "ctrl+c"},
                ":PEACE SIGN": {"hotkey": "ctrl+c"},
                "Left:POINTING UP": {
                    "name": "Run Terminal",
                    "action_type": "launch_app",
                    "hotkey": "cmd.exe",
                },
                "Left:ROCK SIGN": {
                    "name": "Invalid Hotkey",
                    "action_type": "hotkey",
                    "hotkey": "",
                },
                "Left:SHAKA": {
                    "name": "Bad Plus",
                    "action_type": "hotkey",
                    "hotkey": "ctrl+",
                },
                "Right:OK SIGN": {
                    "name": "Valid Action",
                    "action_type": "hotkey",
                    "hotkey": "ctrl+s",
                },
            }
        }

        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json", encoding="utf-8") as f:
            json.dump(test_data, f)
            temp_path = Path(f.name)

        try:
            manager = self._create_manager(config_path=temp_path)
            # Only Right:OK SIGN is valid
            self.assertEqual(len(manager.mappings), 1)
            self.assertIn("Right:OK SIGN", manager.mappings)

            output = self.output_buffer.getvalue()
            self.assertIn("Invalid mapping key 'NO_COLON_KEY'", output)
            self.assertIn("Unrecognized hand 'UnknownHand'", output)
            self.assertIn("Empty hand or gesture", output)
            self.assertIn("Unsupported action type 'launch_app'", output)
            self.assertIn("Missing or invalid hotkey", output)
            self.assertIn("Invalid hotkey syntax 'ctrl+'", output)
        finally:
            temp_path.unlink(missing_ok=True)

    # -------------------------------------------------------------------------
    # Milestone 4: Keyboard Action Engine & Allowlist Security
    # -------------------------------------------------------------------------

    def test_allowlist_enforcement_allowed_hotkeys(self):
        """Verify only allowlisted hotkeys (ctrl+c, ctrl+v, ctrl+s) execute."""
        engine = self._create_engine()

        for hotkey, expected_keys in [
            ("ctrl+c", ["ctrl", "c"]),
            ("ctrl+v", ["ctrl", "v"]),
            ("ctrl+s", ["ctrl", "s"]),
        ]:
            res = engine.execute_hotkey(hotkey)
            self.assertTrue(res.success)
            self.assertIsNone(res.error)

        self.assertEqual(self.executed_keys, [["ctrl", "c"], ["ctrl", "v"], ["ctrl", "s"]])

    def test_allowlist_rejection_of_unauthorized_hotkeys(self):
        """Verify dangerous or arbitrary hotkeys outside the allowlist are blocked with diagnostics."""
        engine = self._create_engine()

        unauthorized_hotkeys = [
            "alt+f4",
            "ctrl+alt+del",
            "win+r",
            "cmd.exe",
            "ctrl+shift+esc",
            "rm -rf",
        ]

        for hotkey in unauthorized_hotkeys:
            res = engine.execute_hotkey(hotkey)
            self.assertFalse(res.success)
            self.assertEqual(res.error, "NOT_IN_ALLOWLIST")
            self.assertIn("[BLOCKED]", res.message)

        # Must never have invoked executor
        self.assertEqual(len(self.executed_keys), 0)

    def test_backend_failure_handling(self):
        """Verify OS keyboard execution exceptions are caught and reported without terminating."""
        def broken_executor(keys):
            raise OSError("Synthetic Windows input injection failure")

        engine = self._create_engine(executor=broken_executor)
        res = engine.execute_hotkey("ctrl+c")

        self.assertFalse(res.success)
        self.assertIn("Synthetic Windows input injection failure", res.error)
        self.assertIn("[KEYBOARD ERROR]", self.output_buffer.getvalue())

    def test_live_execution_through_shortcut_manager(self):
        """Verify ShortcutManager dispatches to KeyboardEngine in live mode."""
        manager = self._create_manager()

        res = manager.handle_event("Right", "PEACE SIGN", live_execution=True)
        self.assertEqual(res.status, "EXECUTED")
        self.assertEqual(self.executed_keys, [["ctrl", "v"]])
        self.assertIn("[LIVE EXEC] Right:PEACE SIGN -> Paste (ctrl+v)", self.output_buffer.getvalue())

    def test_live_execution_blocked_mapping(self):
        """Verify mappings pointing to non-allowlisted hotkeys are blocked in live mode."""
        test_data = {
            "mappings": {
                "Left:POINTING UP": {
                    "name": "Close Window",
                    "action_type": "hotkey",
                    "hotkey": "alt+f4",
                }
            }
        }

        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json", encoding="utf-8") as f:
            json.dump(test_data, f)
            temp_path = Path(f.name)

        try:
            manager = self._create_manager(config_path=temp_path)
            res = manager.handle_event("Left", "POINTING UP", live_execution=True)
            self.assertEqual(res.status, "BLOCKED")
            self.assertEqual(len(self.executed_keys), 0)
            self.assertIn("[BLOCKED]", self.output_buffer.getvalue())
        finally:
            temp_path.unlink(missing_ok=True)

    # -------------------------------------------------------------------------
    # Milestone 4: Stabilizer Rearming, Tracking Loss & Continuous Hold
    # -------------------------------------------------------------------------

    def test_one_execution_per_deliberate_gesture_and_continuous_hold(self):
        """Verify holding a gesture continuously emits exactly one event."""
        stabilizer = GestureStabilizer(release_duration=0.5)

        # Candidate recognized at t=1.10, stabilized at t=1.65
        for i in range(5):
            stabilizer.update("PEACE SIGN", 1.00 + i * 0.05)
        _, _, event = stabilizer.update("PEACE SIGN", 1.65)
        self.assertEqual(event, "PEACE SIGN")

        # Hold gesture for 30 consecutive frames across 3 seconds
        emitted_events = []
        for i in range(30):
            t = 1.70 + i * 0.10
            stable, status, ev = stabilizer.update("PEACE SIGN", t)
            self.assertEqual(status, "LATCHED")
            if ev is not None:
                emitted_events.append(ev)

        self.assertEqual(len(emitted_events), 0, "No events should fire while holding latched gesture")

    def test_sustained_neutral_release_rearms_gesture(self):
        """Verify that sustained neutral (>= 500 ms) is required to rearm the same gesture."""
        stabilizer = GestureStabilizer(release_duration=0.5)

        # Fire PEACE SIGN at t=1.65
        for i in range(5):
            stabilizer.update("PEACE SIGN", 1.00 + i * 0.05)
        stabilizer.update("PEACE SIGN", 1.65)

        # 1. Brief neutral flicker (200 ms: t=2.00 to t=2.20 < 500 ms)
        for i in range(5):
            stabilizer.update("UNKNOWN", 2.00 + i * 0.04)
        # Return to PEACE SIGN immediately at t=2.25
        for i in range(5):
            _, _, ev = stabilizer.update("PEACE SIGN", 2.25 + i * 0.05)
            self.assertIsNone(ev)
        _, _, ev = stabilizer.update("PEACE SIGN", 2.80)
        self.assertIsNone(ev, "Brief neutral flickers (< 500 ms) must not rearm the gesture")

        # 2. Sustained deliberate release (600 ms: t=3.00 to t=3.60 >= 500 ms)
        for i in range(10):
            stabilizer.update("UNKNOWN", 3.00 + i * 0.06)

        # Now resume PEACE SIGN at t=4.00
        for i in range(5):
            stabilizer.update("PEACE SIGN", 4.00 + i * 0.05)
        _, status, ev = stabilizer.update("PEACE SIGN", 4.65)
        self.assertEqual(ev, "PEACE SIGN", "Sustained neutral release must rearm the gesture successfully")

    def test_tracking_dropout_does_not_rearm(self):
        """Verify brief tracking dropout (< 500 ms) does not rearm a held gesture."""
        stabilizer = GestureStabilizer(release_duration=0.5)

        # Fire gesture at t=1.65
        for i in range(5):
            stabilizer.update("PEACE SIGN", 1.00 + i * 0.05)
        stabilizer.update("PEACE SIGN", 1.65)

        # Tracking dropout for 150 ms (t=2.00 to t=2.15 < 500 ms)
        stabilizer.on_tracking_lost(2.00)
        stabilizer.on_tracking_lost(2.10)
        stabilizer.on_tracking_lost(2.15)

        # Hand returns still showing PEACE SIGN at t=2.20
        for i in range(5):
            stabilizer.update("PEACE SIGN", 2.20 + i * 0.05)
        _, status, ev = stabilizer.update("PEACE SIGN", 2.80)
        self.assertIsNone(ev, "Brief tracking dropout must preserve latch and not rearm")

        # Sustained absence (>= 500 ms: t=3.00 to t=3.60)
        stabilizer.on_tracking_lost(3.00)
        stabilizer.on_tracking_lost(3.60)

        # Hand returns at t=4.00
        for i in range(5):
            stabilizer.update("PEACE SIGN", 4.00 + i * 0.05)
        _, status, ev = stabilizer.update("PEACE SIGN", 4.65)
        self.assertEqual(ev, "PEACE SIGN", "Sustained absence (>= 500 ms) must rearm the gesture")

    def test_gesture_transitions(self):
        """Verify transitioning between different gestures confirms the new gesture."""
        stabilizer = GestureStabilizer(release_duration=0.5, cooldown_duration=0.8)

        # Fire PEACE SIGN at t=1.65
        for i in range(5):
            stabilizer.update("PEACE SIGN", 1.00 + i * 0.05)
        _, _, ev1 = stabilizer.update("PEACE SIGN", 1.65)
        self.assertEqual(ev1, "PEACE SIGN")

        # Transition directly to THUMBS UP at t=2.60 (after cooldown of 0.8s)
        for i in range(5):
            stabilizer.update("THUMBS UP", 2.60 + i * 0.05)
        _, status, ev2 = stabilizer.update("THUMBS UP", 3.25)
        self.assertEqual(ev2, "THUMBS UP", "Transitioning to a distinct gesture confirms the new gesture")

    def test_hand_independence(self):
        """Verify Left and Right hand stabilizers maintain independent latch and rearm state."""
        left_stab = GestureStabilizer(release_duration=0.5)
        right_stab = GestureStabilizer(release_duration=0.5)

        # Left hand fires PEACE SIGN at t=1.65
        for i in range(5):
            left_stab.update("PEACE SIGN", 1.00 + i * 0.05)
        _, _, left_ev = left_stab.update("PEACE SIGN", 1.65)
        self.assertEqual(left_ev, "PEACE SIGN")

        # Right hand performs PEACE SIGN independently at t=1.00..1.65
        for i in range(5):
            right_stab.update("PEACE SIGN", 1.00 + i * 0.05)
        _, _, right_ev = right_stab.update("PEACE SIGN", 1.65)
        self.assertEqual(right_ev, "PEACE SIGN")

        # Left hand releases (sustained neutral) while Right hand remains held
        for i in range(10):
            left_stab.update("UNKNOWN", 2.00 + i * 0.06)
            _, right_status, right_ev2 = right_stab.update("PEACE SIGN", 2.00 + i * 0.06)
            self.assertEqual(right_status, "LATCHED")
            self.assertIsNone(right_ev2)

        # Left hand can now re-fire while Right hand was held continuously
        for i in range(5):
            left_stab.update("PEACE SIGN", 3.00 + i * 0.05)
        _, _, left_ev2 = left_stab.update("PEACE SIGN", 3.65)
        self.assertEqual(left_ev2, "PEACE SIGN")

    def test_require_release_after_mode_change_or_unpause(self):
        """Verify that reset(require_release=True) prevents instant firing until released."""
        stabilizer = GestureStabilizer()

        # Simulate user holding PEACE SIGN when mode switches to LIVE
        stabilizer.reset(require_release=True)

        # Hand continues holding PEACE SIGN
        for i in range(10):
            stable, status, ev = stabilizer.update("PEACE SIGN", 1.00 + i * 0.05)
            self.assertEqual(status, "AWAITING_RELEASE")
            self.assertIsNone(ev)

        # User deliberately releases hand (sustained neutral >= 500 ms)
        for i in range(10):
            stabilizer.update("UNKNOWN", 2.00 + i * 0.06)

        # Now forming gesture fires
        for i in range(5):
            stabilizer.update("PEACE SIGN", 3.00 + i * 0.05)
        _, _, ev = stabilizer.update("PEACE SIGN", 3.65)
        self.assertEqual(ev, "PEACE SIGN")


if __name__ == "__main__":
    unittest.main()
