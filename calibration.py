import math
import time

import mediapipe as mp
import numpy as np

from config import CALIBRATION_SECONDS

PoseLandmark = mp.solutions.pose.PoseLandmark


class Calibration:
    """Collects a neutral standing pose and stores baseline body positions."""

    def __init__(self):
        self.base_center_x = None
        self.base_head_y = None
        self.base_shoulder_y = None
        self.base_hip_y = None

    @property
    def is_ready(self):
        return self.base_center_x is not None

    def collect_sample(self, landmarks):
        values = self._extract_values(landmarks)
        if values is None:
            return False

        if not hasattr(self, "_samples"):
            self._samples = []
        self._samples.append(values)
        return True

    def finish(self):
        samples = getattr(self, "_samples", [])
        if not samples:
            raise RuntimeError("Calibration failed: no body was detected.")

        self.base_center_x = float(np.mean([sample["center_x"] for sample in samples]))
        self.base_head_y = float(np.mean([sample["head_y"] for sample in samples]))
        self.base_shoulder_y = float(np.mean([sample["shoulder_y"] for sample in samples]))
        self.base_hip_y = float(np.mean([sample["hip_y"] for sample in samples]))

    def seconds_remaining(self, start_time, duration=CALIBRATION_SECONDS):
        remaining = duration - (time.time() - start_time)
        return max(0, math.ceil(remaining))

    def _extract_values(self, landmarks):
        if not landmarks:
            return None

        try:
            nose = landmarks[PoseLandmark.NOSE]
            left_shoulder = landmarks[PoseLandmark.LEFT_SHOULDER]
            right_shoulder = landmarks[PoseLandmark.RIGHT_SHOULDER]
            left_hip = landmarks[PoseLandmark.LEFT_HIP]
            right_hip = landmarks[PoseLandmark.RIGHT_HIP]
        except (IndexError, TypeError):
            return None

        center_x = (left_hip.x + right_hip.x) / 2
        shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
        hip_y = (left_hip.y + right_hip.y) / 2

        return {
            "center_x": center_x,
            "head_y": nose.y,
            "shoulder_y": shoulder_y,
            "hip_y": hip_y,
        }
