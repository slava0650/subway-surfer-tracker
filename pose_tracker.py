import cv2
import mediapipe as mp


class PoseTracker:
    """Runs MediaPipe Pose and optionally draws landmarks on a frame."""

    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def process(self, frame, debug_frame=None):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.pose.process(rgb_frame)

        if debug_frame is not None and results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                debug_frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
            )

        if not results.pose_landmarks:
            return None

        return results.pose_landmarks.landmark

    def close(self):
        self.pose.close()
