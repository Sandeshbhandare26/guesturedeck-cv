# PROJECT_CONTEXT.md — AirCommand

## Project Objective
AirCommand is a local, offline-first, computer vision-powered desktop utility for Windows that converts real-time webcam hand gestures into customizable operating system actions through a persistent desktop overlay and management interface.

## Technology Stack
- **Language:** Python 3.10+ (running inside `venv/`)
- **Computer Vision:** OpenCV (`opencv-python`), MediaPipe (`mediapipe` HandLandmarker), NumPy, Pillow (`PIL.ImageTk`)
- **Action Execution:** PyAutoGUI (`pyautogui`), Python standard library (`subprocess`, `webbrowser`, `os.startfile`, `ctypes`)
- **UI & Overlay:** `tkinter` + Windows `ctypes` (`WS_EX_NOACTIVATE`, `WS_EX_LAYERED`, `WS_EX_TRANSPARENT`)
- **Testing:** `unittest` (25 automated headless tests with controlled test doubles)

## Architecture
```text
Webcam Capture (AirCommandService worker thread)
→ Hand Landmark Detection (MediaPipe HandLandmarker)
→ Hand Identification (Left / Right)
→ Gesture Classification (12 static gestures via recognize_gesture)
→ Gesture Stabilization & Trigger Management (IDLE → DETECTED → STABILIZING → TRIGGERED → COOLDOWN → REARMED)
→ Shortcut Mapping (ShortcutManager + shortcuts.json)
→ Trigger Validation & Action Execution (KeyboardEngine async worker)
→ Local Logging & Thread-Safe Snapshots
→ Desktop Overlay + Management Interface (aircommand_app.py)
```

## Important Modules
- `aircommand_app.py`: Desktop Overlay (`DesktopOverlay`) and 4-tab Management UI (`AirCommandApp`: Dashboard, Shortcut Manager, Gesture Monitor, Settings).
- `aircommand_service.py`: Thread-safe background CV & trigger coordinator (`AirCommandService`).
- `guesture_test.py`: Core CV pipeline, `SUPPORTED_GESTURES` registry, `recognize_gesture`, `GestureStabilizer`, and standalone OpenCV CLI/HUD entry point.
- `keyboard_engine.py`: Multi-action execution engine (`KeyboardEngine`) with validation, key-release safety, async worker, and security guards.
- `shortcut_manager.py`: Configurable shortcut manager (`ShortcutManager`) with CRUD, conflict detection, atomic JSON persistence, and event dispatch.
- `app_settings.py`: `AppSettings`, `SettingsManager` (`settings.json`), and `LocalExecutionLogger` (`aircommand.log`).
- `shortcuts.json` / `settings.json`: Local configuration files.
- `start_aircommand.bat`: Windows launcher script.

## Design Decisions
1. **Local & Offline-First:** Zero cloud APIs, zero external telemetry, no camera footage saved by default.
2. **Non-Focus-Stealing Overlay:** Uses `WS_EX_NOACTIVATE` (and optional `WS_EX_TRANSPARENT` click-through) via Windows `ctypes` so users can trigger actions in target apps without losing focus.
3. **Safe Startup:** Always starts `PAUSED` in `DRY_RUN` mode; gestures never enable live execution.
4. **Non-Blocking Execution:** Both CV inference (`AirCommandService`) and OS action execution (`KeyboardEngine` worker) run off the UI thread.
