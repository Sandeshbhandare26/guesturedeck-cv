# CHANGELOG.md — AirCommand

## 2026-12-01 (Handedness Label Fix for Mirrored Preview)
- Added `normalize_handedness` in `guesture_test.py` and applied it in both `guesture_test.py` and `aircommand_service.py` so physical Left/Right hands match their labels while keeping the mirrored camera preview (`cv2.flip(frame, 1)`).
- Added `test_mirrored_handedness_normalization` to `test_aircommand_full.py` (26/26 tests passing).

## 2026-12-01 (Phases 1–10 Continuation & Completion)
- **Phase 1:** Added `SUPPORTED_GESTURES` registry and temporary camera frame-failure retry/disconnect handling to `guesture_test.py`.
- **Phase 2:** Expanded `keyboard_engine.py` to support `key`, `hotkey`, `sequence`, `open_app`, `open_file`, `open_folder`, `open_url`, `media`, `volume`, `window`, and `custom_exe` (with explicit `authorized: true`), key-release safety (`keyDown`/`keyUp`), dangerous hotkey blocking, and non-blocking async worker (`execute_async`).
- **Phase 3:** Upgraded `GestureStabilizer` in `guesture_test.py` with explicit state tracking (`IDLE`/`DETECTED`/`STABILIZING`/`TRIGGERED`/`COOLDOWN`/`REARMED`), per-mapping `hold_duration`/`cooldown_duration`, `once` vs `continuous` trigger modes, and `progress` reporting.
- **Phase 4:** Upgraded `shortcut_manager.py` with full CRUD (`create_mapping`, `update_mapping`, `delete_mapping`, `set_mapping_enabled`), `detect_conflicts`, atomic `save_config`, `test_mapping`, and backwards compatibility with legacy `shortcuts.json`.
- **Phase 5 & 6:** Created `app_settings.py`, `aircommand_service.py`, and `aircommand_app.py` providing the persistent always-on-top non-focus-stealing `DesktopOverlay` (compact/expandable, draggable, optional Windows click-through) and 4-tab `AirCommandApp` (Dashboard, Shortcut Manager, Gesture Monitor, Settings).
- **Phase 9 & 10:** Added `test_aircommand_full.py` (25/25 tests passing), `start_aircommand.bat`, updated `requirements.txt` (`pillow>=10.0.0`), `README.md`, `PROJECT_CONTEXT.md`, `DEVELOPMENT_STATUS.md`, and `CHANGELOG.md`.

## 2026-11-27 (Milestone 4)
- Added `keyboard_engine.py` (PyAutoGUI + allowlist), `E`/`D`/`P`/`Space`/`R`/`Q` controls, and 18 unit tests.

## 2026-11-27 (Milestone 3)
- Added `shortcut_manager.py` and `shortcuts.json` for dry-run shortcut mapping.

## 2026-11-20 (Milestones 1 & 2)
- Initial repository setup with `camera_test.py`, `guesture_test.py`, `models/hand_landmarker.task`, and `requirements.txt`.
