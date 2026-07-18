import math
import time

import cv2
import mediapipe as mp

from calibration import Calibration
from camera import Camera
from config import (
    CALIBRATION_SECONDS,
    CENTER_LINE_OFFSET,
    CROUCH_LINE_OFFSET,
    CROUCH_THRESHOLD,
    DEBUG_WINDOW_NAME,
    HAND_RAISE_OFFSET,
    HEAD_LINE_OFFSET,
    LINE_ADJUST_STEP,
    LEFT_RIGHT_THRESHOLD,
)
from game_controller import GameController
from gesture_detector import GestureDetector
from pose_tracker import PoseTracker
from ui_overlay import UIOverlay

PoseLandmark = mp.solutions.pose.PoseLandmark


def clamp_normalized(value):
    if value is None:
        return None
    return max(0.0, min(1.0, value))


def create_state():
    return {
        "mode": "CALIBRATION",
        "tracking_ok": False,
        "current_gesture": None,
        "last_command": None,
        "fps": 0.0,
        "cooldown_ready": True,
        "command_sending_enabled": True,
        "base_center_x": None,
        "current_center_x": None,
        "base_head_y": None,
        "crouch_threshold_y": None,
        "calibration_time_left": CALIBRATION_SECONDS,
        "gesture_armed": True,
        "last_key": None,
        "target_lane": 0,
        "game_lane": 0,
        "head_line_offset": HEAD_LINE_OFFSET,
        "center_line_offset": CENTER_LINE_OFFSET,
        "crouch_line_offset": CROUCH_LINE_OFFSET,
        "hand_raise_offset": HAND_RAISE_OFFSET,
    }


def current_center_x(landmarks):
    if not landmarks:
        return None

    try:
        left_hip = landmarks[PoseLandmark.LEFT_HIP]
        right_hip = landmarks[PoseLandmark.RIGHT_HIP]
    except (IndexError, TypeError):
        return None

    return (left_hip.x + right_hip.x) / 2


def lane_name(lane):
    if lane is None:
        return "unknown"
    if lane < 0:
        return "left"
    if lane > 0:
        return "right"
    return "center"


def target_lane_from_center(center_x, base_center_x):
    if center_x is None or base_center_x is None:
        return None
    if center_x < base_center_x - LEFT_RIGHT_THRESHOLD:
        return -1
    if center_x > base_center_x + LEFT_RIGHT_THRESHOLD:
        return 1
    return 0


def lane_sync_command(game_lane, target_lane):
    if target_lane is None:
        return None
    if game_lane < target_lane:
        return "right"
    if game_lane > target_lane:
        return "left"
    return None


def apply_lane_command(game_lane, command):
    if command == "left":
        return max(-1, game_lane - 1)
    if command == "right":
        return min(1, game_lane + 1)
    return game_lane


def apply_calibration_to_state(state, calibration):
    state["base_center_x"] = clamp_normalized(calibration.base_center_x + state["center_line_offset"])
    state["base_head_y"] = clamp_normalized(calibration.base_head_y + state["head_line_offset"])
    if calibration.base_head_y is None:
        state["crouch_threshold_y"] = None
    else:
        state["crouch_threshold_y"] = clamp_normalized(
            calibration.base_head_y + CROUCH_THRESHOLD + state["crouch_line_offset"]
        )


def start_calibration(state):
    state["mode"] = "CALIBRATION"
    state["current_gesture"] = None
    state["last_command"] = None
    state["base_center_x"] = None
    state["base_head_y"] = None
    state["crouch_threshold_y"] = None
    state["calibration_time_left"] = CALIBRATION_SECONDS
    state["gesture_armed"] = True
    state["target_lane"] = 0
    state["game_lane"] = 0
    return Calibration(), time.time(), None


def update_line_positions(state, calibration):
    if calibration is None or not calibration.is_ready:
        return
    apply_calibration_to_state(state, calibration)


def normalize_key(key):
    if key < 0:
        return None

    try:
        char = chr(key).lower()
    except (OverflowError, ValueError):
        return None

    russian_layout = {
        "й": "q",
        "з": "p",
        "к": "r",
        "е": "t",
        "в": "d",
    }
    return russian_layout.get(char, char)


def handle_key(key, state, calibration=None):
    normalized_key = normalize_key(key)
    if normalized_key is None:
        return None

    state["last_key"] = normalized_key

    if normalized_key == "q":
        return "quit"
    if normalized_key == "p" and state["mode"] != "CALIBRATION":
        state["mode"] = "ACTIVE" if state["mode"] == "PAUSED" else "PAUSED"
    elif normalized_key == "r":
        return "recalibrate"
    elif normalized_key == "t":
        state["command_sending_enabled"] = not state["command_sending_enabled"]
    elif normalized_key == "d":
        return "toggle_overlay"
    elif normalized_key == "1":
        state["head_line_offset"] -= LINE_ADJUST_STEP
        update_line_positions(state, calibration)
    elif normalized_key == "2":
        state["head_line_offset"] += LINE_ADJUST_STEP
        update_line_positions(state, calibration)
    elif normalized_key == "3":
        state["crouch_line_offset"] -= LINE_ADJUST_STEP
        update_line_positions(state, calibration)
    elif normalized_key == "4":
        state["crouch_line_offset"] += LINE_ADJUST_STEP
        update_line_positions(state, calibration)
    elif normalized_key == "5":
        state["center_line_offset"] -= LINE_ADJUST_STEP
        update_line_positions(state, calibration)
    elif normalized_key == "6":
        state["center_line_offset"] += LINE_ADJUST_STEP
        update_line_positions(state, calibration)
    elif normalized_key == "7":
        state["hand_raise_offset"] = max(0.0, state["hand_raise_offset"] - LINE_ADJUST_STEP)
    elif normalized_key == "8":
        state["hand_raise_offset"] += LINE_ADJUST_STEP
    elif normalized_key == "9":
        state["game_lane"] = 0
    elif normalized_key == "0":
        state["head_line_offset"] = HEAD_LINE_OFFSET
        state["center_line_offset"] = CENTER_LINE_OFFSET
        state["crouch_line_offset"] = CROUCH_LINE_OFFSET
        state["hand_raise_offset"] = HAND_RAISE_OFFSET
        update_line_positions(state, calibration)
    return None


def read_key():
    try:
        return cv2.waitKeyEx(1)
    except cv2.error as error:
        print(f"OpenCV waitKey failed: {error}")
        return ord("q")


def main():
    camera = Camera()
    pose_tracker = PoseTracker()
    overlay = UIOverlay()
    game_controller = GameController()
    state = create_state()
    calibration, calibration_started_at, gesture_detector = start_calibration(state)
    overlay_enabled = True
    last_frame_time = time.time()

    try:
        camera.open()
        cv2.namedWindow(DEBUG_WINDOW_NAME, cv2.WINDOW_NORMAL)

        while True:
            frame = camera.read()
            if frame is None:
                continue

            now = time.time()
            elapsed = max(now - last_frame_time, 0.0001)
            last_frame_time = now
            state["fps"] = 1.0 / elapsed

            debug_frame = frame.copy()
            landmarks = pose_tracker.process(frame, debug_frame if overlay_enabled else None)
            state["tracking_ok"] = landmarks is not None
            state["current_center_x"] = current_center_x(landmarks)
            state["cooldown_ready"] = game_controller.is_cooldown_ready()

            if state["mode"] == "CALIBRATION":
                if landmarks:
                    calibration.collect_sample(landmarks)

                remaining = CALIBRATION_SECONDS - (now - calibration_started_at)
                state["calibration_time_left"] = max(0, math.ceil(remaining))

                if remaining <= 0:
                    try:
                        calibration.finish()
                    except RuntimeError:
                        calibration, calibration_started_at, gesture_detector = start_calibration(state)
                    else:
                        apply_calibration_to_state(state, calibration)
                        gesture_detector = GestureDetector(calibration)
                        state["mode"] = "ACTIVE"
                        state["calibration_time_left"] = 0

            elif state["mode"] == "PAUSED":
                state["current_gesture"] = None
                state["gesture_armed"] = True

            elif gesture_detector is not None:
                vertical_gesture = gesture_detector.detect_vertical(
                    landmarks,
                    state["crouch_threshold_y"],
                    state["hand_raise_offset"],
                )
                target_lane = target_lane_from_center(state["current_center_x"], state["base_center_x"])
                if target_lane is not None:
                    state["target_lane"] = target_lane

                lane_command = lane_sync_command(state["game_lane"], target_lane)
                command = vertical_gesture or lane_command
                state["current_gesture"] = vertical_gesture or f"lane:{lane_name(state['target_lane'])}"

                if vertical_gesture is None:
                    state["gesture_armed"] = True
                elif state["gesture_armed"] and state["command_sending_enabled"]:
                    if game_controller.send_command(vertical_gesture):
                        state["last_command"] = vertical_gesture
                        state["gesture_armed"] = False
                elif vertical_gesture and state["gesture_armed"] and not state["command_sending_enabled"]:
                    state["gesture_armed"] = False

                if (
                    vertical_gesture is None
                    and lane_command
                    and state["command_sending_enabled"]
                    and game_controller.send_command(lane_command)
                ):
                    state["last_command"] = lane_command
                    state["game_lane"] = apply_lane_command(state["game_lane"], lane_command)

                state["cooldown_ready"] = game_controller.is_cooldown_ready()

            if overlay_enabled:
                display_frame = overlay.draw_all(debug_frame, state)
            else:
                display_frame = debug_frame

            cv2.imshow(DEBUG_WINDOW_NAME, display_frame)
            key = read_key()
            action = handle_key(key, state, calibration)

            if action == "quit":
                break
            if action == "recalibrate":
                calibration, calibration_started_at, gesture_detector = start_calibration(state)
            elif action == "toggle_overlay":
                overlay_enabled = not overlay_enabled

    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        pose_tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
