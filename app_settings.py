"""AirCommand - Application Settings & Local Execution Logger

Manages persistent user preferences in settings.json and local execution logging
(never logs unrelated keyboard input or camera footage).
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SETTINGS_PATH = BASE_DIR / "settings.json"
DEFAULT_LOG_PATH = BASE_DIR / "aircommand.log"


@dataclass
class AppSettings:
    camera_index: int = 0
    global_hold_ms: int = 500
    global_cooldown_ms: int = 800
    release_ms: int = 500
    overlay_x: int = 40
    overlay_y: int = 40
    overlay_opacity: float = 0.92
    overlay_compact: bool = False
    overlay_click_through: bool = False
    show_camera_preview: bool = False
    start_minimized: bool = False
    pause_hotkey: str = "ctrl+shift+p"
    enable_local_logging: bool = True
    activation_hold_ms: int = 1000
    standby_hold_ms: int = 1000
    default_app_state: str = "STANDBY"
    require_control_release: bool = True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppSettings":
        defaults = cls()
        return cls(
            camera_index=max(0, int(data.get("camera_index", defaults.camera_index))),
            global_hold_ms=max(50, int(data.get("global_hold_ms", defaults.global_hold_ms))),
            global_cooldown_ms=max(0, int(data.get("global_cooldown_ms", defaults.global_cooldown_ms))),
            release_ms=max(100, int(data.get("release_ms", defaults.release_ms))),
            overlay_x=int(data.get("overlay_x", defaults.overlay_x)),
            overlay_y=int(data.get("overlay_y", defaults.overlay_y)),
            overlay_opacity=max(0.3, min(1.0, float(data.get("overlay_opacity", defaults.overlay_opacity)))),
            overlay_compact=bool(data.get("overlay_compact", defaults.overlay_compact)),
            overlay_click_through=bool(data.get("overlay_click_through", defaults.overlay_click_through)),
            show_camera_preview=bool(data.get("show_camera_preview", defaults.show_camera_preview)),
            start_minimized=bool(data.get("start_minimized", defaults.start_minimized)),
            pause_hotkey=str(data.get("pause_hotkey", defaults.pause_hotkey)),
            enable_local_logging=bool(data.get("enable_local_logging", defaults.enable_local_logging)),
            activation_hold_ms=max(200, int(data.get("activation_hold_ms", defaults.activation_hold_ms))),
            standby_hold_ms=max(200, int(data.get("standby_hold_ms", defaults.standby_hold_ms))),
            default_app_state="STANDBY",
            require_control_release=bool(data.get("require_control_release", defaults.require_control_release)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SettingsManager:
    """Loads and atomically saves AppSettings to settings.json."""

    def __init__(self, path: Optional[Path | str] = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
        self.settings = self.load()

    def load(self) -> AppSettings:
        if not self.path.exists():
            return AppSettings()
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return AppSettings.from_dict(data)
        except Exception:
            pass
        return AppSettings()

    def save(self, settings: Optional[AppSettings] = None) -> None:
        if settings is not None:
            self.settings = settings
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent),
            prefix=".settings_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.settings.to_dict(), f, indent=2)
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise


class LocalExecutionLogger:
    """Writes local-only AirCommand execution events and maintains in-memory recent history."""

    def __init__(
        self,
        log_path: Optional[Path | str] = None,
        enabled: bool = True,
        max_history: int = 50,
    ) -> None:
        self.log_path = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
        self.enabled = enabled
        self.max_history = max_history
        self.history: List[str] = []

    def log(self, message: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {message}"
        self.history.insert(0, line)
        if len(self.history) > self.max_history:
            self.history = self.history[: self.max_history]

        if not self.enabled:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass
