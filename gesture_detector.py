import mediapipe as mp

from config import CROUCH_THRESHOLD, HAND_RAISE_OFFSET, LEFT_RIGHT_THRESHOLD

PoseLandmark = mp.solutions.pose.PoseLandmark


class GestureDetector:
    """Converts current pose landmarks into Subway Surfers commands."""

    def __init__(self, calibration):
        self.calibration = calibration

    def detect(self, landmarks, base_center_x=None, crouch_threshold_y=None, hand_raise_offset=HAND_RAISE_OFFSET):
        if not landmarks or not self.calibration.is_ready:
            return None

        body = self._get_required_landmarks(landmarks)
        if body is None:
            return None

        center_x = (body["left_hip"].x + body["right_hip"].x) / 2
        vertical_gesture = self.detect_vertical(landmarks, crouch_threshold_y, hand_raise_offset)
        if vertical_gesture:
            return vertical_gesture

        if base_center_x is None:
            base_center_x = self.calibration.base_center_x

        if center_x < base_center_x - LEFT_RIGHT_THRESHOLD:
            return "left"

        if center_x > base_center_x + LEFT_RIGHT_THRESHOLD:
            return "right"

        return None

    def detect_vertical(self, landmarks, crouch_threshold_y=None, hand_raise_offset=HAND_RAISE_OFFSET):
        if not landmarks or not self.calibration.is_ready:
            return None

        body = self._get_required_landmarks(landmarks)
        if body is None:
            return None

        nose_y = body["nose"].y
        shoulder_y = (body["left_shoulder"].y + body["right_shoulder"].y) / 2

        # Jump takes priority because raised arms may move the torso slightly.
        if (
            body["left_wrist"].y < shoulder_y + hand_raise_offset
            and body["right_wrist"].y < shoulder_y + hand_raise_offset
        ):
            return "up"

        if crouch_threshold_y is None:
            crouch_threshold_y = self.calibration.base_head_y + CROUCH_THRESHOLD

        if nose_y > crouch_threshold_y:
            return "down"

        return None

    def _get_required_landmarks(self, landmarks):
        try:
            return {
                "nose": landmarks[PoseLandmark.NOSE],
                "left_shoulder": landmarks[PoseLandmark.LEFT_SHOULDER],
                "right_shoulder": landmarks[PoseLandmark.RIGHT_SHOULDER],
                "left_wrist": landmarks[PoseLandmark.LEFT_WRIST],
                "right_wrist": landmarks[PoseLandmark.RIGHT_WRIST],
                "left_hip": landmarks[PoseLandmark.LEFT_HIP],
                "right_hip": landmarks[PoseLandmark.RIGHT_HIP],
            }
        except (IndexError, TypeError):
            return None
