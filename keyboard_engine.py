"""AirCommand - Action & Keyboard Execution Engine

Executes validated operating system actions on Windows without blocking the CV pipeline:
- key: Single keyboard key
- hotkey: Keyboard shortcut combination
- sequence: Sequential keyboard actions
- open_app: Launch installed application
- open_file: Open a local file
- open_folder: Open a local folder
- open_url: Open an http/https URL in default browser
- media: Media playback controls (play_pause, next, prev, stop)
- volume: Volume controls (up, down, mute)
- window: Window management shortcuts (minimize, maximize, close, switch, show_desktop, snap_left, snap_right)
- custom_exe: User-defined executable with explicit authorization (no shell=True)
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    import pyautogui
    PYAUTOGUI_AVAILABLE = True
except ImportError:
    pyautogui = None
    PYAUTOGUI_AVAILABLE = False


# Backwards-compatible default allowlist for legacy callers
DEFAULT_KEYBOARD_ALLOWLIST: Set[str] = {
    "ctrl+c",
    "ctrl+v",
    "ctrl+s",
}

SUPPORTED_ACTION_TYPES: Set[str] = {
    "key",
    "hotkey",
    "sequence",
    "open_app",
    "open_file",
    "open_folder",
    "open_url",
    "media",
    "volume",
    "window",
    "custom_exe",
}

MEDIA_KEY_MAP: Dict[str, str] = {
    "play_pause": "playpause",
    "playpause": "playpause",
    "next": "nexttrack",
    "prev": "prevtrack",
    "previous": "prevtrack",
    "stop": "stop",
}

VOLUME_KEY_MAP: Dict[str, str] = {
    "up": "volumeup",
    "down": "volumedown",
    "mute": "volumemute",
}

WINDOW_HOTKEY_MAP: Dict[str, List[str]] = {
    "minimize": ["win", "down"],
    "maximize": ["win", "up"],
    "close": ["alt", "f4"],
    "switch": ["alt", "tab"],
    "show_desktop": ["win", "d"],
    "snap_left": ["win", "left"],
    "snap_right": ["win", "right"],
    "task_view": ["win", "tab"],
}

DANGEROUS_HOTKEYS: Set[str] = {
    "ctrl+alt+del",
    "ctrl+alt+delete",
}


@dataclass(frozen=True)
class ExecutionResult:
    """Result of an execution attempt by the ActionEngine / KeyboardEngine."""
    success: bool
    hotkey: str = ""
    action_type: str = "hotkey"
    error: Optional[str] = None
    message: str = ""


class KeyboardBackend:
    """Default PyAutoGUI backend wrapper with key-release safety."""

    def __init__(self) -> None:
        if PYAUTOGUI_AVAILABLE:
            pyautogui.PAUSE = 0.03
            pyautogui.FAILSAFE = True

    def press_key(self, key: str) -> None:
        if not PYAUTOGUI_AVAILABLE:
            raise RuntimeError("PyAutoGUI is not installed.")
        pyautogui.press(key)

    def hotkey(self, keys: List[str]) -> None:
        if not PYAUTOGUI_AVAILABLE:
            raise RuntimeError("PyAutoGUI is not installed.")
        # Press and explicitly release in reverse order to prevent stuck modifier keys
        pressed: List[str] = []
        try:
            for k in keys:
                pyautogui.keyDown(k)
                pressed.append(k)
        finally:
            for k in reversed(pressed):
                try:
                    pyautogui.keyUp(k)
                except Exception:
                    pass

    def open_url(self, url: str) -> None:
        webbrowser.open(url, new=2)

    def open_path(self, target: str) -> None:
        if hasattr(os, "startfile"):
            os.startfile(target)  # type: ignore[attr-defined]
        else:
            subprocess.Popen([target], shell=False)

    def launch_process(self, exe_path: str, args: List[str]) -> None:
        subprocess.Popen([exe_path, *args], shell=False)


class KeyboardEngine:
    """Validates and executes all supported OS actions safely.

    Maintains backwards compatibility with Milestone 4 `execute_hotkey` while
    supporting all Phase 2 action types and optional non-blocking worker execution.
    """

    def __init__(
        self,
        allowlist: Optional[Set[str]] = None,
        executor: Optional[Callable[[List[str]], None]] = None,
        printer: Optional[Callable[[str], None]] = None,
        backend: Optional[Any] = None,
        enforce_allowlist: bool = True,
    ) -> None:
        self.enforce_allowlist = enforce_allowlist or (allowlist is not None)
        self.allowlist: Optional[Set[str]] = (
            {k.strip().lower() for k in allowlist}
            if allowlist is not None
            else (set(DEFAULT_KEYBOARD_ALLOWLIST) if self.enforce_allowlist else None)
        )
        self.printer: Callable[[str], None] = printer or print
        self.backend = backend or KeyboardBackend()
        self._custom_hotkey_executor = executor

        # Non-blocking async worker queue
        self._queue: queue.Queue[Tuple[Dict[str, Any], Optional[Callable[[ExecutionResult], None]]]] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

    def start_worker(self) -> None:
        """Start the background action worker thread if not already running."""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="AirCommand-ActionWorker",
            daemon=True,
        )
        self._worker_thread.start()

    def stop_worker(self, timeout: float = 1.0) -> None:
        """Stop the background action worker thread cleanly."""
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=timeout)
        self._worker_thread = None

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                action_spec, callback = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                res = self.execute_action(action_spec)
                if callback is not None:
                    callback(res)
            except Exception as exc:
                self.printer(f"[ACTION WORKER ERROR] {exc}")
            finally:
                self._queue.task_done()

    def execute_async(
        self,
        action_spec: Dict[str, Any],
        callback: Optional[Callable[[ExecutionResult], None]] = None,
    ) -> None:
        """Queue an action for non-blocking background execution."""
        self.start_worker()
        self._queue.put((action_spec, callback))

    def cancel_pending(self) -> int:
        """Drain any queued but not-yet-started actions (e.g. on STANDBY transition)."""
        cancelled = 0
        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
                cancelled += 1
            except queue.Empty:
                break
        return cancelled

    def execute_hotkey(self, hotkey: str) -> ExecutionResult:
        """Legacy helper: execute a hotkey string."""
        return self.execute_action({"type": "hotkey", "keys": [k.strip() for k in hotkey.split("+") if k.strip()]})

    @staticmethod
    def validate_action(action_spec: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Validate action type and required parameters without executing."""
        if not isinstance(action_spec, dict):
            return False, "Action specification must be a dictionary."

        action_type = str(action_spec.get("type") or action_spec.get("action_type") or "").strip().lower()
        if action_type not in SUPPORTED_ACTION_TYPES:
            return False, f"Unsupported action type '{action_type}'."

        if action_type == "key":
            key = str(action_spec.get("key") or "").strip().lower()
            if not key:
                return False, "Missing 'key' parameter for 'key' action."
            return True, None

        if action_type == "hotkey":
            keys = action_spec.get("keys")
            if isinstance(keys, str):
                keys = [k.strip().lower() for k in keys.split("+") if k.strip()]
            if not isinstance(keys, list) or not keys or any(not isinstance(k, str) or not k.strip() for k in keys):
                return False, "Missing or invalid 'keys' list for 'hotkey' action."
            combo = "+".join(k.strip().lower() for k in keys)
            return True, None

        if action_type == "sequence":
            steps = action_spec.get("steps")
            if not isinstance(steps, list) or not steps:
                return False, "Missing or empty 'steps' list for 'sequence' action."
            for idx, step in enumerate(steps):
                if not isinstance(step, dict):
                    return False, f"Sequence step {idx} must be a dictionary."
                sub_type = str(step.get("type") or "key").strip().lower()
                if sub_type not in {"key", "hotkey", "delay"}:
                    return False, f"Unsupported sequence step type '{sub_type}' at index {idx}."
                if sub_type in {"key", "hotkey"}:
                    ok, err = KeyboardEngine.validate_action(step)
                    if not ok:
                        return False, f"Sequence step {idx}: {err}"
            return True, None

        if action_type in {"open_app", "open_file", "open_folder", "custom_exe"}:
            path_val = str(action_spec.get("path") or "").strip()
            if not path_val:
                return False, f"Missing 'path' parameter for '{action_type}' action."
            if action_type == "custom_exe" and not bool(action_spec.get("authorized", False)):
                return False, "Custom executable actions require explicit 'authorized: true' confirmation."
            return True, None

        if action_type == "open_url":
            url = str(action_spec.get("url") or "").strip()
            if not url or not (url.startswith("http://") or url.startswith("https://")):
                return False, "URL must start with 'http://' or 'https://'."
            return True, None

        if action_type == "media":
            cmd = str(action_spec.get("command") or "").strip().lower()
            if cmd not in MEDIA_KEY_MAP:
                return False, f"Unsupported media command '{cmd}'. Allowed: {sorted(MEDIA_KEY_MAP)}."
            return True, None

        if action_type == "volume":
            cmd = str(action_spec.get("command") or "").strip().lower()
            if cmd not in VOLUME_KEY_MAP:
                return False, f"Unsupported volume command '{cmd}'. Allowed: {sorted(VOLUME_KEY_MAP)}."
            return True, None

        if action_type == "window":
            cmd = str(action_spec.get("command") or "").strip().lower()
            if cmd not in WINDOW_HOTKEY_MAP:
                return False, f"Unsupported window command '{cmd}'. Allowed: {sorted(WINDOW_HOTKEY_MAP)}."
            return True, None

        return False, f"Unhandled action type '{action_type}'."

    def execute_action(self, action_spec: Dict[str, Any]) -> ExecutionResult:
        """Validate and execute a single action specification synchronously."""
        ok, err = self.validate_action(action_spec)
        action_type = str(action_spec.get("type") or action_spec.get("action_type") or "").strip().lower() if isinstance(action_spec, dict) else "unknown"

        if not ok:
            msg = f"[ACTION INVALID] {err}"
            self.printer(msg)
            return ExecutionResult(success=False, action_type=action_type, error="INVALID_PARAMS", message=msg)

        try:
            if action_type == "key":
                key = str(action_spec["key"]).strip().lower()
                if self.enforce_allowlist and self.allowlist is not None and key not in self.allowlist:
                    msg = f"[BLOCKED] Key '{key}' is not in the security allowlist."
                    self.printer(msg)
                    return ExecutionResult(success=False, hotkey=key, action_type=action_type, error="NOT_IN_ALLOWLIST", message=msg)
                self.backend.press_key(key)
                msg = f"[EXEC] key: {key}"
                self.printer(msg)
                return ExecutionResult(success=True, hotkey=key, action_type=action_type, message=msg)

            if action_type == "hotkey":
                raw_keys = action_spec["keys"]
                keys = [k.strip().lower() for k in (raw_keys.split("+") if isinstance(raw_keys, str) else raw_keys) if k.strip()]
                combo = "+".join(keys)
                if combo in DANGEROUS_HOTKEYS or (self.enforce_allowlist and self.allowlist is not None and combo not in self.allowlist):
                    msg = f"[BLOCKED] Hotkey '{combo}' is not allowed. Execution rejected."
                    self.printer(msg)
                    return ExecutionResult(success=False, hotkey=combo, action_type=action_type, error="NOT_IN_ALLOWLIST", message=msg)

                if self._custom_hotkey_executor is not None:
                    self._custom_hotkey_executor(keys)
                else:
                    self.backend.hotkey(keys)
                msg = f"[KEYBOARD EXEC] Executed hotkey: {combo}"
                self.printer(msg)
                return ExecutionResult(success=True, hotkey=combo, action_type=action_type, message=msg)

            if action_type == "sequence":
                for step in action_spec["steps"]:
                    sub_type = str(step.get("type") or "key").strip().lower()
                    if sub_type == "delay":
                        ms = float(step.get("ms", 100))
                        time.sleep(max(0.0, min(ms / 1000.0, 5.0)))
                    else:
                        sub_res = self.execute_action(step)
                        if not sub_res.success:
                            return sub_res
                msg = f"[EXEC] sequence ({len(action_spec['steps'])} steps)"
                self.printer(msg)
                return ExecutionResult(success=True, hotkey="sequence", action_type=action_type, message=msg)

            if action_type == "media":
                cmd = str(action_spec["command"]).strip().lower()
                mapped_key = MEDIA_KEY_MAP[cmd]
                self.backend.press_key(mapped_key)
                msg = f"[EXEC] media: {cmd}"
                self.printer(msg)
                return ExecutionResult(success=True, hotkey=mapped_key, action_type=action_type, message=msg)

            if action_type == "volume":
                cmd = str(action_spec["command"]).strip().lower()
                mapped_key = VOLUME_KEY_MAP[cmd]
                steps = max(1, min(int(action_spec.get("steps", 1)), 10))
                for _ in range(steps):
                    self.backend.press_key(mapped_key)
                msg = f"[EXEC] volume: {cmd} (x{steps})"
                self.printer(msg)
                return ExecutionResult(success=True, hotkey=mapped_key, action_type=action_type, message=msg)

            if action_type == "window":
                cmd = str(action_spec["command"]).strip().lower()
                keys = WINDOW_HOTKEY_MAP[cmd]
                self.backend.hotkey(keys)
                msg = f"[EXEC] window: {cmd}"
                self.printer(msg)
                return ExecutionResult(success=True, hotkey="+".join(keys), action_type=action_type, message=msg)

            if action_type == "open_url":
                url = str(action_spec["url"]).strip()
                self.backend.open_url(url)
                msg = f"[EXEC] open_url: {url}"
                self.printer(msg)
                return ExecutionResult(success=True, hotkey=url, action_type=action_type, message=msg)

            if action_type == "open_folder":
                folder = str(action_spec["path"]).strip()
                if not Path(folder).is_dir():
                    msg = f"[EXEC ERROR] Folder not found: '{folder}'"
                    self.printer(msg)
                    return ExecutionResult(success=False, hotkey=folder, action_type=action_type, error="PATH_NOT_FOUND", message=msg)
                self.backend.open_path(folder)
                msg = f"[EXEC] open_folder: {folder}"
                self.printer(msg)
                return ExecutionResult(success=True, hotkey=folder, action_type=action_type, message=msg)

            if action_type == "open_file":
                file_path = str(action_spec["path"]).strip()
                if not Path(file_path).is_file():
                    msg = f"[EXEC ERROR] File not found: '{file_path}'"
                    self.printer(msg)
                    return ExecutionResult(success=False, hotkey=file_path, action_type=action_type, error="PATH_NOT_FOUND", message=msg)
                self.backend.open_path(file_path)
                msg = f"[EXEC] open_file: {file_path}"
                self.printer(msg)
                return ExecutionResult(success=True, hotkey=file_path, action_type=action_type, message=msg)

            if action_type in {"open_app", "custom_exe"}:
                raw_path = str(action_spec["path"]).strip()
                args = action_spec.get("args") or []
                if not isinstance(args, list) or any(not isinstance(a, str) for a in args):
                    msg = f"[EXEC ERROR] Invalid 'args' list for '{action_type}'."
                    self.printer(msg)
                    return ExecutionResult(success=False, hotkey=raw_path, action_type=action_type, error="INVALID_ARGS", message=msg)

                resolved = shutil.which(raw_path) or (raw_path if Path(raw_path).is_file() else None)
                if resolved is None:
                    msg = f"[EXEC ERROR] Executable not found: '{raw_path}'"
                    self.printer(msg)
                    return ExecutionResult(success=False, hotkey=raw_path, action_type=action_type, error="PATH_NOT_FOUND", message=msg)

                self.backend.launch_process(resolved, args)
                msg = f"[EXEC] {action_type}: {resolved}"
                self.printer(msg)
                return ExecutionResult(success=True, hotkey=resolved, action_type=action_type, message=msg)

        except Exception as exc:
            msg = f"[KEYBOARD ERROR] Failed to execute {action_type}: {exc}"
            self.printer(msg)
            return ExecutionResult(success=False, action_type=action_type, error=str(exc), message=msg)

        return ExecutionResult(success=False, action_type=action_type, error="UNHANDLED", message="Unhandled action")
