
import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path

from collections import deque, Counter
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from shortcut_manager import ShortcutManager


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = str(BASE_DIR / "models" / "hand_landmarker.task")
CONFIG_PATH = BASE_DIR / "shortcuts.json"
CAMERA_INDEX = 0
MAX_HANDS = 2

PINCH_THRESHOLD = 0.30

SUPPORTED_GESTURES = (
    "OK SIGN",
    "PINCH",
    "OPEN PALM",
    "CLOSED FIST",
    "THUMBS UP",
    "THUMBS DOWN",
    "PEACE SIGN",
    "POINTING UP",
    "THREE FINGERS",
    "FOUR FINGERS",
    "ROCK SIGN",
    "SHAKA",
)

HISTORY_SIZE = 5
STABILITY_DURATION = 0.5
COOLDOWN_DURATION = 0.8
RELEASE_DURATION = 0.5  # Configurable sustained neutral/absence interval for rearming (initial tuning value)

HAND_COLORS = {
    "Left": (0, 255, 0),
    "Right": (255, 0, 255)
}

MIRRORED_HAND_MAP = {
    "Left": "Right",
    "Right": "Left",
}


def normalize_handedness(raw_name: str) -> str:
    """Correct MediaPipe handedness labels for horizontally mirrored (selfie) webcam frames."""
    return MIRRORED_HAND_MAP.get(raw_name, raw_name)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ==========================================
# DISTANCE CALCULATION
# ==========================================

def distance(p1, p2):
    return np.linalg.norm(
        np.array([p1.x, p1.y]) -
        np.array([p2.x, p2.y])
    )


# ==========================================
# FINGER EXTENSION DETECTION
# ==========================================

def get_finger_states(lm):

    wrist = lm[0]

    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    fingers = []

    for tip, pip in zip(finger_tips, finger_pips):

        tip_distance = distance(lm[tip], wrist)
        pip_distance = distance(lm[pip], wrist)

        extended = tip_distance > pip_distance * 1.12

        fingers.append(extended)

    # Thumb extension

    thumb_tip = lm[4]
    thumb_ip = lm[3]
    thumb_mcp = lm[2]

    tip_distance = distance(thumb_tip, wrist)
    ip_distance = distance(thumb_ip, wrist)

    thumb_extended = (
        tip_distance > ip_distance * 1.12
        and distance(thumb_tip, lm[5])
        > distance(thumb_mcp, lm[5]) * 1.05
    )

    return thumb_extended, fingers


# ==========================================
# GESTURE RECOGNITION ENGINE
# ==========================================

def recognize_gesture(lm):

    thumb, fingers = get_finger_states(lm)

    index, middle, ring, pinky = fingers

    extended_count = sum(fingers)

    palm_scale = distance(lm[0], lm[9])

    if palm_scale < 0.001:
        return "UNKNOWN"

    pinch_distance = distance(lm[4], lm[8]) / palm_scale

    # 1. OK SIGN

    if pinch_distance < PINCH_THRESHOLD and middle and ring and pinky:
        return "OK SIGN"

    # 2. PINCH

    if pinch_distance < PINCH_THRESHOLD:
        return "PINCH"

    # 3. OPEN PALM

    if thumb and all(fingers):
        return "OPEN PALM"

    # 4. CLOSED FIST

    if not thumb and extended_count == 0:
        return "CLOSED FIST"

    # 5. THUMBS UP / DOWN

    if thumb and extended_count == 0:

        thumb_direction = lm[4].y - lm[2].y

        if thumb_direction < -0.05:
            return "THUMBS UP"

        elif thumb_direction > 0.05:
            return "THUMBS DOWN"

    # 6. PEACE SIGN

    if index and middle and not ring and not pinky:
        return "PEACE SIGN"

    # 7. POINTING UP

    if (
        index and not middle and not ring
        and not pinky and not thumb
    ):
        return "POINTING UP"

    # 8. THREE FINGERS

    if index and middle and ring and not pinky and not thumb:
        return "THREE FINGERS"

    # 9. FOUR FINGERS

    if all(fingers) and not thumb:
        return "FOUR FINGERS"

    # 10. ROCK SIGN

    if index and pinky and not middle and not ring:
        return "ROCK SIGN"

    # 11. SHAKA

    if thumb and pinky and not index and not middle and not ring:
        return "SHAKA"

    return "UNKNOWN"


# ==========================================
# GESTURE STABILIZATION & REARM ENGINE
# ==========================================

class GestureStabilizer:

    def __init__(
        self,
        history_size=HISTORY_SIZE,
        stability_duration=STABILITY_DURATION,
        cooldown_duration=COOLDOWN_DURATION,
        release_duration=RELEASE_DURATION,
        repeat_interval=0.25,
    ):
        self.history_size = history_size
        self.stability_duration = stability_duration
        self.cooldown_duration = cooldown_duration
        self.release_duration = release_duration
        self.repeat_interval = repeat_interval

        self.history = deque(maxlen=self.history_size)

        self.candidate = None
        self.candidate_start = 0.0

        self.latched_gesture = None
        self.release_start = None

        self.last_event_time = 0.0
        self.last_repeat_time = 0.0
        self.must_release = False
        self.just_rearmed = False
        self.progress = 0.0
        self.state = "IDLE"

    def update(
        self,
        raw_gesture,
        current_time,
        hold_duration=None,
        cooldown_duration=None,
        trigger_mode="once",
    ):
        eff_hold = self.stability_duration if hold_duration is None else max(0.05, float(hold_duration))
        eff_cooldown = self.cooldown_duration if cooldown_duration is None else max(0.0, float(cooldown_duration))

        self.history.append(raw_gesture)

        # Majority filter across recent frame history
        counts = Counter(self.history)
        filtered_gesture, count = counts.most_common(1)[0]

        if count < (self.history_size // 2 + 1):
            self.progress = 0.0
            if self.must_release:
                self.state = "AWAITING_RELEASE"
                return (raw_gesture, "AWAITING_RELEASE", None)
            self.state = "DETECTED" if raw_gesture != "UNKNOWN" else "IDLE"
            return (
                self.latched_gesture or "NONE",
                "WAITING",
                None,
            )

        # Handle neutral / unrecognized postures
        if filtered_gesture == "UNKNOWN":
            self.candidate = None
            self.progress = 0.0
            if self.release_start is None:
                self.release_start = current_time

            # Check if sustained neutral duration reached
            if current_time - self.release_start >= self.release_duration:
                was_latched = self.latched_gesture is not None or self.must_release
                self.latched_gesture = None
                self.must_release = False
                if was_latched:
                    self.just_rearmed = True
                self.state = "REARMED" if self.just_rearmed else "IDLE"
                return ("NONE", "RELEASED", None)

            self.state = "RELEASING"
            return (
                self.latched_gesture or "NONE",
                "RELEASING",
                None,
            )

        # Recognized gesture posture
        if self.release_start is not None:
            if current_time - self.release_start >= self.release_duration:
                was_latched = self.latched_gesture is not None or self.must_release
                self.latched_gesture = None
                self.must_release = False
                if was_latched:
                    self.just_rearmed = True
            self.release_start = None

        # Guard: if a fresh release is required (e.g. after mode change or unpause)
        if self.must_release:
            self.progress = 0.0
            self.state = "AWAITING_RELEASE"
            return (
                filtered_gesture,
                "AWAITING_RELEASE",
                None,
            )

        # If this gesture is already latched (fired and currently held)
        if filtered_gesture == self.latched_gesture:
            self.candidate = None
            self.progress = 1.0
            if trigger_mode == "continuous":
                if current_time - self.last_repeat_time >= self.repeat_interval:
                    self.last_repeat_time = current_time
                    self.last_event_time = current_time
                    self.state = "TRIGGERED"
                    return (
                        self.latched_gesture,
                        "CONTINUOUS",
                        self.latched_gesture,
                    )
            self.state = "COOLDOWN" if (current_time - self.last_event_time < eff_cooldown) else "LATCHED"
            return (
                self.latched_gesture,
                "LATCHED",
                None,
            )

        # New candidate gesture detected
        if filtered_gesture != self.candidate:
            self.candidate = filtered_gesture
            self.candidate_start = current_time

        # Check stability duration
        stable_time = current_time - self.candidate_start
        self.progress = min(1.0, stable_time / eff_hold) if eff_hold > 0 else 1.0

        if stable_time < eff_hold:
            self.state = "STABILIZING"
            return (
                self.latched_gesture or "NONE",
                "STABILIZING",
                None,
            )

        # Check cooldown duration
        if current_time - self.last_event_time < eff_cooldown:
            self.state = "COOLDOWN"
            return (
                self.latched_gesture or "NONE",
                "COOLDOWN",
                None,
            )

        # Confirm and latch gesture (single-shot fire)
        self.latched_gesture = filtered_gesture
        self.last_event_time = current_time
        self.last_repeat_time = current_time
        self.candidate = None
        self.just_rearmed = False
        self.progress = 1.0
        self.state = "TRIGGERED"

        return (
            self.latched_gesture,
            "CONFIRMED",
            self.latched_gesture,
        )

    def on_tracking_lost(self, current_time):
        """Called when hand tracking drops out.

        A brief dropout (< release_duration) preserves latched_gesture to prevent
        flicker re-triggers. Sustained absence (>= release_duration) rearms.
        """
        self.history.clear()
        self.candidate = None
        self.progress = 0.0

        if self.release_start is None:
            self.release_start = current_time

        if current_time - self.release_start >= self.release_duration:
            self.latched_gesture = None
            self.must_release = False
            self.just_rearmed = True
            self.state = "IDLE"

    def reset(self, require_release=False):
        """Reset history and candidate.

        If require_release is True, a sustained neutral/absence condition
        is enforced before any subsequent gesture can fire.
        """
        self.history.clear()
        self.candidate = None
        self.candidate_start = 0.0
        self.release_start = None
        self.latched_gesture = None
        self.must_release = require_release
        self.just_rearmed = False
        self.progress = 0.0
        self.state = "AWAITING_RELEASE" if require_release else "IDLE"


# ==========================================
# DUAL-HAND ACTIVATION & STANDBY CONTROLLER
# ==========================================

ACTIVATION_HOLD_DURATION = 1.0  # 1000 ms
STANDBY_HOLD_DURATION = 1.0     # 1000 ms


class DualHandControlManager:
    """Centralized STANDBY <-> ACTIVE state machine using dual-hand ROCK / OK gestures."""

    def __init__(
        self,
        activation_hold_s: float = ACTIVATION_HOLD_DURATION,
        standby_hold_s: float = STANDBY_HOLD_DURATION,
        require_release: bool = True,
        activation_gesture: str = "ROCK SIGN",
        standby_gesture: str = "OK SIGN",
    ) -> None:
        self.activation_hold_s = max(0.2, float(activation_hold_s))
        self.standby_hold_s = max(0.2, float(standby_hold_s))
        self.require_release = bool(require_release)
        self.activation_gesture = activation_gesture
        self.standby_gesture = standby_gesture

        # Always start in STANDBY
        self.app_state: str = "STANDBY"
        self.hold_start: float | None = None
        self.pending_target_state: str | None = None
        self.awaiting_release_gesture: str | None = None
        self.control_status: str = "IDLE"
        self.control_progress: float = 0.0

    def evaluate(
        self,
        left_detected: bool,
        left_gesture: str,
        right_detected: bool,
        right_gesture: str,
        current_time: float,
    ) -> tuple[str | None, bool, str, float]:
        """Evaluate dual-hand system control gestures in priority order.

        Returns:
            (transitioned_to, suppress_normal_shortcuts, control_status, control_progress)
        """
        # 1. Enforce release of previous control gesture on both hands before normal shortcuts
        if self.awaiting_release_gesture is not None:
            still_holding_left = left_detected and left_gesture == self.awaiting_release_gesture
            still_holding_right = right_detected and right_gesture == self.awaiting_release_gesture
            if still_holding_left or still_holding_right:
                self.control_status = "AWAITING_RELEASE"
                self.control_progress = 1.0
                return (None, True, self.control_status, self.control_progress)
            self.awaiting_release_gesture = None

        # 2. Determine which dual-hand control gesture applies in the current state
        if self.app_state == "STANDBY":
            target_gesture = self.activation_gesture
            target_state = "ACTIVE"
            hold_required = self.activation_hold_s
            active_status = "ACTIVATING"
        else:
            target_gesture = self.standby_gesture
            target_state = "STANDBY"
            hold_required = self.standby_hold_s
            active_status = "ENTERING_STANDBY"

        both_matching = (
            left_detected
            and right_detected
            and left_gesture == target_gesture
            and right_gesture == target_gesture
        )

        if not both_matching:
            self.hold_start = None
            self.pending_target_state = None
            self.control_status = "IDLE"
            self.control_progress = 0.0
            return (None, False, self.control_status, self.control_progress)

        # 3. Both hands hold the control gesture -> update monotonic elapsed timer
        if self.hold_start is None or self.pending_target_state != target_state:
            self.hold_start = current_time
            self.pending_target_state = target_state

        elapsed = max(0.0, current_time - self.hold_start)
        progress = min(1.0, elapsed / hold_required)

        if elapsed >= hold_required:
            self.app_state = target_state
            self.hold_start = None
            self.pending_target_state = None
            if self.require_release:
                self.awaiting_release_gesture = target_gesture
                self.control_status = "AWAITING_RELEASE"
            else:
                self.control_status = "IDLE"
            self.control_progress = 1.0
            return (target_state, True, self.control_status, self.control_progress)

        self.control_status = active_status
        self.control_progress = progress
        return (None, True, self.control_status, self.control_progress)


# ==========================================
# DRAW HAND LANDMARKS
# ==========================================

def draw_hand(frame, landmarks, color):

    height, width, _ = frame.shape

    for point in landmarks:

        x = int(point.x * width)
        y = int(point.y * height)

        cv2.circle(frame, (x, y), 5, color, -1)

    for start, end in CONNECTIONS:

        p1 = landmarks[start]
        p2 = landmarks[end]

        x1 = int(p1.x * width)
        y1 = int(p1.y * height)

        x2 = int(p2.x * width)
        y2 = int(p2.y * height)

        cv2.line(frame, (x1, y1), (x2, y2), color, 2)


# ==========================================
# DRAW STATUS PANEL
# ==========================================

def draw_status_panel(frame, hand_states, last_event, mode, is_paused):

    cv2.rectangle(
        frame,
        (10, 10),
        (850, 275),
        (25, 25, 25),
        -1
    )

    cv2.putText(
        frame,
        "AIRCOMMAND - GESTURE SHORTCUT CONTROLLER",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    # Mode / Status banner
    if is_paused:
        mode_text = f"[PAUSED] Mode: {mode} (Execution Disabled)"
        mode_color = (0, 165, 255)  # Amber
    elif mode == "LIVE":
        mode_text = "[ACTIVE] LIVE EXECUTION (Keystrokes Enabled)"
        mode_color = (0, 255, 0)    # Green
    else:
        mode_text = "[ACTIVE] DRY-RUN MODE (Keystrokes Disabled)"
        mode_color = (255, 255, 0)  # Cyan

    cv2.putText(
        frame,
        mode_text,
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        mode_color,
        2
    )

    for i, hand_name in enumerate(["Left", "Right"]):

        state = hand_states[hand_name]

        color = HAND_COLORS[hand_name]

        y = 115 + i * 65

        if state["detected"]:

            cv2.putText(
                frame,
                f"{hand_name} Hand",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Raw: {state['raw']}",
                (200, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 200, 200),
                2
            )

            cv2.putText(
                frame,
                f"Stable: {state['stable']}",
                (200, y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Status: {state['status']}",
                (500, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                f"{hand_name} Hand: NOT DETECTED",
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

    cv2.putText(
        frame,
        f"Last Event: {last_event}",
        (20, 245),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "Keys: [E] Live Mode | [D] Dry-Run | [P / Space] Pause | [R] Reload | [Q] Quit",
        (20, 268),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (180, 180, 180),
        1
    )


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    detector = None
    camera = None

    shortcut_manager = ShortcutManager(CONFIG_PATH)

    stabilizers = {
        "Left": GestureStabilizer(),
        "Right": GestureStabilizer()
    }

    # Explicit controls state: starts paused and in dry-run mode
    mode = "DRY_RUN"
    is_paused = True
    last_event = "PAUSED (Press E for Live, D for Dry-Run)"

    try:

        # Initialize MediaPipe

        base_options = python.BaseOptions(
            model_asset_path=MODEL_PATH
        )

        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        detector = vision.HandLandmarker.create_from_options(options)

        # Initialize webcam

        camera = cv2.VideoCapture(
            CAMERA_INDEX,
            cv2.CAP_DSHOW
        )

        if not camera.isOpened():
            raise RuntimeError("Webcam initialization failed.")

        print("=" * 60)
        print("AIRCOMMAND - SAFE KEYBOARD SHORTCUT CONTROLLER")
        print("=" * 60)
        print("Startup Mode: DRY-RUN (PAUSED)")
        print("Controls:")
        print("  [E] Enable Live Execution Mode (Active)")
        print("  [D] Switch to Dry-Run Mode (Active)")
        print("  [P / Space] Pause Execution Immediately")
        print("  [R] Reload shortcuts.json")
        print("  [Q] Quit AirCommand")
        print("=" * 60)

        consecutive_failures = 0
        max_consecutive_failures = 30

        while True:

            success, frame = camera.read()

            if not success:
                consecutive_failures += 1
                if consecutive_failures == 1:
                    print("[CAMERA WARNING] Temporary frame read failure; retrying...")
                if consecutive_failures >= max_consecutive_failures:
                    print("[CAMERA ERROR] Camera disconnected or unavailable after retries.")
                    break
                time.sleep(0.03)
                continue

            consecutive_failures = 0

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_frame)
            )

            result = detector.detect(mp_image)

            current_time = time.monotonic()

            hand_states = {

                "Left": {
                    "detected": False,
                    "raw": "NONE",
                    "stable": "NONE",
                    "status": "NOT DETECTED"
                },

                "Right": {
                    "detected": False,
                    "raw": "NONE",
                    "stable": "NONE",
                    "status": "NOT DETECTED"
                }
            }

            detected_hands = set()

            if result.hand_landmarks:

                for hand_index, landmarks in enumerate(
                    result.hand_landmarks
                ):

                    handedness = result.handedness[hand_index][0]

                    hand_name = normalize_handedness(handedness.category_name)

                    if hand_name not in hand_states:
                        continue

                    detected_hands.add(hand_name)

                    # Raw gesture recognition
                    raw_gesture = recognize_gesture(landmarks)

                    mapping = shortcut_manager.get_mapping_for_gesture(hand_name, raw_gesture)
                    hold_s = (mapping.hold_ms / 1000.0) if mapping else None
                    cd_s = (mapping.cooldown_ms / 1000.0) if mapping else None
                    trig_mode = mapping.trigger_mode if mapping else "once"

                    # Stabilization
                    stable_gesture, status, event = (
                        stabilizers[hand_name].update(
                            raw_gesture,
                            current_time,
                            hold_duration=hold_s,
                            cooldown_duration=cd_s,
                            trigger_mode=trig_mode,
                        )
                    )

                    hand_states[hand_name] = {
                        "detected": True,
                        "raw": raw_gesture,
                        "stable": stable_gesture,
                        "status": status
                    }

                    # New confirmed gesture event
                    if event is not None:

                        if is_paused:
                            print(
                                f"[PAUSED] Ignored gesture event: {hand_name} -> {event}"
                            )
                            last_event = f"{hand_name} -> {event} [PAUSED]"
                        else:
                            live_exec = (mode == "LIVE")
                            res = shortcut_manager.handle_event(
                                hand_name, event, live_execution=live_exec
                            )
                            last_event = res.message

                    # Draw hand
                    draw_hand(
                        frame,
                        landmarks,
                        HAND_COLORS[hand_name]
                    )

            # Track absence / dropout for lost hands
            for hand_name in ["Left", "Right"]:

                if hand_name not in detected_hands:

                    stabilizers[hand_name].on_tracking_lost(current_time)

            # Draw interface
            draw_status_panel(
                frame,
                hand_states,
                last_event,
                mode,
                is_paused,
            )

            hand_count = len(detected_hands)

            cv2.putText(
                frame,
                f"Hands Detected: {hand_count}/{MAX_HANDS}",
                (20, 310),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "AirCommand - Stabilized Recognition",
                frame
            )

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key in (ord("p"), ord("P"), 32):  # P or Space: pause immediately
                is_paused = True
                last_event = "PAUSED (Execution Suspended)"
                stabilizers["Left"].reset(require_release=True)
                stabilizers["Right"].reset(require_release=True)
                print("[CONTROL] Execution PAUSED. Pending events discarded; fresh release required.")
            elif key in (ord("e"), ord("E")):  # E: enable live mode
                mode = "LIVE"
                is_paused = False
                last_event = "LIVE EXECUTION ENABLED"
                stabilizers["Left"].reset(require_release=True)
                stabilizers["Right"].reset(require_release=True)
                print("[CONTROL] Switched to LIVE EXECUTION mode. Fresh gesture required after release.")
            elif key in (ord("d"), ord("D")):  # D: switch to dry-run mode
                mode = "DRY_RUN"
                is_paused = False
                last_event = "DRY-RUN MODE ENABLED"
                stabilizers["Left"].reset(require_release=True)
                stabilizers["Right"].reset(require_release=True)
                print("[CONTROL] Switched to DRY-RUN mode. Fresh gesture required after release.")
            elif key in (ord("r"), ord("R")):  # R: reload configuration
                count = shortcut_manager.load_config()
                last_event = f"CONFIG RELOADED ({count} mappings)"
                stabilizers["Left"].reset(require_release=True)
                stabilizers["Right"].reset(require_release=True)
                print(f"[CONTROL] Shortcuts configuration reloaded ({count} mappings).")

    except Exception as error:

        print("ERROR:", error)

    finally:

        if camera is not None:
            camera.release()

        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()

        print("AirCommand closed successfully.")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
