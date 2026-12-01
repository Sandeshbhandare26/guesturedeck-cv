"""AirCommand - Customizable Shortcut Manager

Manages loading, validating, CRUD editing, conflict detection, atomic persistence,
and event dispatching of gesture-to-action mappings.
Supports both legacy dict-keyed mappings ("Left:PEACE SIGN") and rich Phase 4 list/dict entries.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from keyboard_engine import ExecutionResult, KeyboardEngine, SUPPORTED_ACTION_TYPES

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "shortcuts.json"
KNOWN_HANDS: Set[str] = {"Left", "Right"}
VALID_TRIGGER_MODES: Set[str] = {"once", "continuous"}


@dataclass
class ShortcutAction:
    """Represents a validated shortcut mapping."""
    id: str
    name: str
    hand: str
    gesture: str
    action: Dict[str, Any]
    hold_ms: int = 500
    cooldown_ms: int = 800
    trigger_mode: str = "once"
    enabled: bool = True

    @property
    def mapping_key(self) -> str:
        return f"{self.hand}:{self.gesture}"

    @property
    def action_type(self) -> str:
        return str(self.action.get("type", "hotkey"))

    @property
    def hotkey(self) -> str:
        if self.action_type == "hotkey":
            keys = self.action.get("keys", [])
            if isinstance(keys, list):
                return "+".join(str(k) for k in keys)
            return str(keys)
        if self.action_type == "key":
            return str(self.action.get("key", ""))
        if self.action_type in {"open_app", "open_file", "open_folder", "custom_exe"}:
            return str(self.action.get("path", ""))
        if self.action_type == "open_url":
            return str(self.action.get("url", ""))
        if self.action_type in {"media", "volume", "window"}:
            return str(self.action.get("command", ""))
        return self.action_type

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "hand": self.hand,
            "gesture": self.gesture,
            "action": dict(self.action),
            "hold_ms": self.hold_ms,
            "cooldown_ms": self.cooldown_ms,
            "trigger_mode": self.trigger_mode,
            "enabled": self.enabled,
        }


@dataclass(frozen=True)
class EventResult:
    """Result of processing a confirmed gesture event."""
    status: str  # "DRY_RUN", "EXECUTED", "BLOCKED", "EXEC_ERROR", "UNMAPPED", "DISABLED"
    hand: str
    gesture: str
    mapping_key: str
    action: Optional[ShortcutAction]
    message: str
    execution_result: Optional[ExecutionResult] = None


class ShortcutManager:
    """Manages shortcut configurations, CRUD operations, and event consumption."""

    def __init__(
        self,
        config_path: Optional[Path | str] = None,
        printer: Optional[Callable[[str], None]] = None,
        keyboard_engine: Optional[KeyboardEngine] = None,
        enforce_allowlist: bool = False,
    ) -> None:
        self.config_path: Path = (
            Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        )
        self.printer: Callable[[str], None] = printer or print
        self.keyboard_engine: KeyboardEngine = (
            keyboard_engine
            or KeyboardEngine(printer=self.printer, enforce_allowlist=enforce_allowlist)
        )
        self.entries: List[ShortcutAction] = []
        self.mappings: Dict[str, ShortcutAction] = {}
        self.load_config(self.config_path)

    def _rebuild_index(self) -> None:
        """Rebuild fast lookup index of enabled mappings keyed by '<Hand>:<GESTURE>'."""
        self.mappings = {}
        for entry in self.entries:
            if entry.enabled:
                self.mappings[entry.mapping_key] = entry

    def _next_id(self) -> str:
        existing = {e.id for e in self.entries}
        idx = 1
        while f"shortcut_{idx:03d}" in existing:
            idx += 1
        return f"shortcut_{idx:03d}"

    def load_config(self, path: Optional[Path | str] = None) -> int:
        """Load and validate shortcut mappings from a JSON file."""
        target_path = Path(path) if path is not None else self.config_path
        self.config_path = target_path
        self.entries = []
        self.mappings = {}

        if not target_path.exists():
            self.printer(
                f"[CONFIG WARNING] Configuration file not found at '{target_path}'. "
                "Continuing with empty shortcut mappings."
            )
            return 0

        try:
            with open(target_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as exc:
            self.printer(
                f"[CONFIG ERROR] Malformed JSON in '{target_path}': {exc}. "
                "Continuing with empty shortcut mappings."
            )
            return 0
        except OSError as exc:
            self.printer(
                f"[CONFIG ERROR] Failed to read '{target_path}': {exc}. "
                "Continuing with empty shortcut mappings."
            )
            return 0

        if not isinstance(data, dict):
            self.printer(
                f"[CONFIG ERROR] Invalid root in '{target_path}': expected JSON object, "
                f"got {type(data).__name__}. Continuing with empty shortcut mappings."
            )
            return 0

        raw_mappings = data.get("mappings", data)

        if isinstance(raw_mappings, list):
            for idx, item in enumerate(raw_mappings):
                if not isinstance(item, dict):
                    self.printer(f"[CONFIG WARNING] Mapping at index {idx} is not an object. Skipping.")
                    continue
                entry = self._parse_rich_entry(item)
                if entry is not None:
                    self.entries.append(entry)
        elif isinstance(raw_mappings, dict):
            for key, value in raw_mappings.items():
                if key == "version":
                    continue
                entry = self._parse_legacy_or_keyed_entry(key, value)
                if entry is not None:
                    self.entries.append(entry)
        else:
            self.printer(
                f"[CONFIG ERROR] 'mappings' in '{target_path}' must be a JSON object or list, "
                f"got {type(raw_mappings).__name__}. Continuing with empty shortcut mappings."
            )
            return 0

        self._rebuild_index()
        return len(self.mappings)

    def _parse_rich_entry(self, item: Dict[str, Any]) -> Optional[ShortcutAction]:
        hand = str(item.get("hand") or "").strip()
        gesture = str(item.get("gesture") or "").strip()
        if not hand or not gesture:
            self.printer("[CONFIG WARNING] Mapping missing 'hand' or 'gesture'. Skipping.")
            return None
        if hand not in KNOWN_HANDS:
            self.printer(f"[CONFIG WARNING] Unrecognized hand '{hand}'. Skipping.")
            return None

        action_spec = item.get("action")
        if not isinstance(action_spec, dict):
            self.printer(f"[CONFIG WARNING] Mapping '{hand}:{gesture}' missing 'action' object. Skipping.")
            return None

        ok, err = self.keyboard_engine.validate_action(action_spec)
        if not ok:
            self.printer(f"[CONFIG WARNING] Invalid action for '{hand}:{gesture}': {err}. Skipping.")
            return None

        entry_id = str(item.get("id") or "").strip() or self._next_id()
        name = str(item.get("name") or f"{hand}:{gesture}").strip()
        hold_ms = max(50, int(item.get("hold_ms", 500)))
        cooldown_ms = max(0, int(item.get("cooldown_ms", 800)))
        trigger_mode = str(item.get("trigger_mode") or "once").strip().lower()
        if trigger_mode not in VALID_TRIGGER_MODES:
            trigger_mode = "once"
        enabled = bool(item.get("enabled", True))

        return ShortcutAction(
            id=entry_id,
            name=name,
            hand=hand,
            gesture=gesture,
            action=dict(action_spec),
            hold_ms=hold_ms,
            cooldown_ms=cooldown_ms,
            trigger_mode=trigger_mode,
            enabled=enabled,
        )

    def _parse_legacy_or_keyed_entry(self, key: Any, value: Any) -> Optional[ShortcutAction]:
        if not isinstance(key, str) or ":" not in key:
            self.printer(
                f"[CONFIG WARNING] Invalid mapping key '{key}': expected '<Hand>:<GESTURE>' format. Skipping."
            )
            return None

        hand_part, gesture_part = (p.strip() for p in key.split(":", 1))
        if not hand_part or not gesture_part:
            self.printer(f"[CONFIG WARNING] Empty hand or gesture in mapping key '{key}'. Skipping.")
            return None

        if hand_part not in KNOWN_HANDS:
            self.printer(
                f"[CONFIG WARNING] Unrecognized hand '{hand_part}' in key '{key}'. "
                f"Expected one of {sorted(KNOWN_HANDS)}. Skipping."
            )
            return None

        normalized_key = f"{hand_part}:{gesture_part}"

        if isinstance(value, str):
            hotkey_str = value.strip()
            if not self._is_valid_hotkey(hotkey_str):
                self.printer(f"[CONFIG WARNING] Invalid hotkey syntax '{hotkey_str}' for '{normalized_key}'. Skipping.")
                return None
            keys = [k.strip().lower() for k in hotkey_str.split("+")]
            return ShortcutAction(
                id=self._next_id(),
                name=hotkey_str,
                hand=hand_part,
                gesture=gesture_part,
                action={"type": "hotkey", "keys": keys},
            )

        if not isinstance(value, dict):
            self.printer(f"[CONFIG WARNING] Invalid entry format for '{normalized_key}': expected dict or string. Skipping.")
            return None

        # Check if nested 'action' dict is used
        if isinstance(value.get("action"), dict):
            merged = dict(value)
            merged.setdefault("hand", hand_part)
            merged.setdefault("gesture", gesture_part)
            return self._parse_rich_entry(merged)

        # Legacy flat dict format: {"name": ..., "action_type": "hotkey", "hotkey": "ctrl+c"}
        action_type = str(value.get("action_type") or value.get("action") or "hotkey").strip().lower()
        name = str(value.get("name") or value.get("label") or "").strip()

        if action_type not in SUPPORTED_ACTION_TYPES:
            self.printer(
                f"[CONFIG WARNING] Unsupported action type '{action_type}' for '{normalized_key}'. "
                f"Supported types: {sorted(SUPPORTED_ACTION_TYPES)}. Skipping."
            )
            return None

        if action_type == "hotkey":
            hotkey_raw = value.get("hotkey") or value.get("shortcut")
            if not hotkey_raw or not isinstance(hotkey_raw, str):
                self.printer(f"[CONFIG WARNING] Missing or invalid hotkey in mapping '{normalized_key}'. Skipping.")
                return None
            hotkey_str = hotkey_raw.strip()
            if not self._is_valid_hotkey(hotkey_str):
                self.printer(f"[CONFIG WARNING] Invalid hotkey syntax '{hotkey_str}' for '{normalized_key}'. Skipping.")
                return None
            keys = [k.strip().lower() for k in hotkey_str.split("+")]
            action_spec: Dict[str, Any] = {"type": "hotkey", "keys": keys}
            if not name:
                name = hotkey_str
        else:
            action_spec = {k: v for k, v in value.items() if k not in {"id", "name", "label", "action_type", "hold_ms", "cooldown_ms", "trigger_mode", "enabled"}}
            action_spec["type"] = action_type
            ok, err = self.keyboard_engine.validate_action(action_spec)
            if not ok:
                self.printer(f"[CONFIG WARNING] Invalid action for '{normalized_key}': {err}. Skipping.")
                return None
            if not name:
                name = f"{hand_part}:{gesture_part}"

        return ShortcutAction(
            id=str(value.get("id") or "").strip() or self._next_id(),
            name=name,
            hand=hand_part,
            gesture=gesture_part,
            action=action_spec,
            hold_ms=max(50, int(value.get("hold_ms", 500))),
            cooldown_ms=max(0, int(value.get("cooldown_ms", 800))),
            trigger_mode=str(value.get("trigger_mode") or "once").strip().lower()
            if str(value.get("trigger_mode") or "once").strip().lower() in VALID_TRIGGER_MODES
            else "once",
            enabled=bool(value.get("enabled", True)),
        )

    @staticmethod
    def _is_valid_hotkey(hotkey: str) -> bool:
        if not hotkey or not isinstance(hotkey, str):
            return False
        tokens = [t.strip() for t in hotkey.split("+")]
        if not tokens or any(not t for t in tokens):
            return False
        return True

    # -------------------------------------------------------------------------
    # CRUD & Persistence Operations
    # -------------------------------------------------------------------------

    def get_mapping_for_gesture(self, hand: str, gesture: str) -> Optional[ShortcutAction]:
        return self.mappings.get(f"{hand}:{gesture}")

    def detect_conflicts(self) -> List[Tuple[str, List[str]]]:
        """Return list of (mapping_key, [ids]) for enabled entries sharing the same hand+gesture."""
        seen: Dict[str, List[str]] = {}
        for entry in self.entries:
            if entry.enabled:
                seen.setdefault(entry.mapping_key, []).append(entry.id)
        return [(k, ids) for k, ids in seen.items() if len(ids) > 1]

    def create_mapping(
        self,
        name: str,
        hand: str,
        gesture: str,
        action: Dict[str, Any],
        hold_ms: int = 500,
        cooldown_ms: int = 800,
        trigger_mode: str = "once",
        enabled: bool = True,
        save: bool = True,
    ) -> ShortcutAction:
        if hand not in KNOWN_HANDS:
            raise ValueError(f"Invalid hand '{hand}'. Expected Left or Right.")
        if not gesture.strip():
            raise ValueError("Gesture cannot be empty.")
        ok, err = self.keyboard_engine.validate_action(action)
        if not ok:
            raise ValueError(err or "Invalid action specification.")

        entry = ShortcutAction(
            id=self._next_id(),
            name=name.strip() or f"{hand}:{gesture}",
            hand=hand,
            gesture=gesture.strip(),
            action=dict(action),
            hold_ms=max(50, int(hold_ms)),
            cooldown_ms=max(0, int(cooldown_ms)),
            trigger_mode=trigger_mode if trigger_mode in VALID_TRIGGER_MODES else "once",
            enabled=bool(enabled),
        )
        self.entries.append(entry)
        self._rebuild_index()
        if save:
            self.save_config()
        return entry

    def update_mapping(self, mapping_id: str, save: bool = True, **updates: Any) -> ShortcutAction:
        for entry in self.entries:
            if entry.id == mapping_id:
                new_hand = updates.get("hand", entry.hand)
                new_gesture = updates.get("gesture", entry.gesture)
                new_action = updates.get("action", entry.action)
                if new_hand not in KNOWN_HANDS:
                    raise ValueError(f"Invalid hand '{new_hand}'.")
                ok, err = self.keyboard_engine.validate_action(new_action)
                if not ok:
                    raise ValueError(err or "Invalid action.")

                entry.name = str(updates.get("name", entry.name)).strip() or entry.name
                entry.hand = new_hand
                entry.gesture = str(new_gesture).strip()
                entry.action = dict(new_action)
                entry.hold_ms = max(50, int(updates.get("hold_ms", entry.hold_ms)))
                entry.cooldown_ms = max(0, int(updates.get("cooldown_ms", entry.cooldown_ms)))
                tm = str(updates.get("trigger_mode", entry.trigger_mode)).lower()
                entry.trigger_mode = tm if tm in VALID_TRIGGER_MODES else entry.trigger_mode
                entry.enabled = bool(updates.get("enabled", entry.enabled))

                self._rebuild_index()
                if save:
                    self.save_config()
                return entry
        raise KeyError(f"Mapping '{mapping_id}' not found.")

    def delete_mapping(self, mapping_id: str, save: bool = True) -> bool:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.id != mapping_id]
        if len(self.entries) < before:
            self._rebuild_index()
            if save:
                self.save_config()
            return True
        return False

    def set_mapping_enabled(self, mapping_id: str, enabled: bool, save: bool = True) -> ShortcutAction:
        return self.update_mapping(mapping_id, enabled=enabled, save=save)

    def save_config(self, path: Optional[Path | str] = None) -> None:
        """Atomically save configuration to JSON so crashes never corrupt shortcuts.json."""
        target_path = Path(path) if path is not None else self.config_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "2.0",
            "mappings": [e.to_dict() for e in self.entries],
        }
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target_path.parent),
            prefix=".shortcuts_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_name, target_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def test_mapping(self, mapping_id: str) -> ExecutionResult:
        """Explicitly test a configured mapping's action."""
        for entry in self.entries:
            if entry.id == mapping_id:
                return self.keyboard_engine.execute_action(entry.action)
        return ExecutionResult(success=False, error="NOT_FOUND", message=f"Mapping '{mapping_id}' not found.")

    # -------------------------------------------------------------------------
    # Event Dispatch
    # -------------------------------------------------------------------------

    def handle_event(
        self,
        hand: str,
        gesture: str,
        live_execution: bool = False,
        async_exec: bool = False,
        callback: Optional[Callable[[ExecutionResult], None]] = None,
    ) -> EventResult:
        """Process a single confirmed gesture event."""
        mapping_key = f"{hand}:{gesture}"

        if mapping_key not in self.mappings:
            message = f"[UNMAPPED] {mapping_key}"
            self.printer(message)
            return EventResult(
                status="UNMAPPED",
                hand=hand,
                gesture=gesture,
                mapping_key=mapping_key,
                action=None,
                message=message,
            )

        action = self.mappings[mapping_key]

        if not live_execution:
            message = f"[DRY RUN] {mapping_key} -> {action.name} ({action.hotkey})"
            self.printer(message)
            return EventResult(
                status="DRY_RUN",
                hand=hand,
                gesture=gesture,
                mapping_key=mapping_key,
                action=action,
                message=message,
            )

        if async_exec:
            self.keyboard_engine.execute_async(action.action, callback=callback)
            message = f"[LIVE QUEUED] {mapping_key} -> {action.name} ({action.hotkey})"
            self.printer(message)
            return EventResult(
                status="EXECUTED",
                hand=hand,
                gesture=gesture,
                mapping_key=mapping_key,
                action=action,
                message=message,
            )

        exec_res = self.keyboard_engine.execute_action(action.action)

        if exec_res.success:
            status = "EXECUTED"
            message = f"[LIVE EXEC] {mapping_key} -> {action.name} ({action.hotkey})"
        elif exec_res.error == "NOT_IN_ALLOWLIST":
            status = "BLOCKED"
            message = exec_res.message
        else:
            status = "EXEC_ERROR"
            message = exec_res.message

        self.printer(message)

        return EventResult(
            status=status,
            hand=hand,
            gesture=gesture,
            mapping_key=mapping_key,
            action=action,
            message=message,
            execution_result=exec_res,
        )
