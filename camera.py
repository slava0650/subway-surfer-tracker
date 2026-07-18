import cv2

from config import CAMERA_INDEX


class Camera:
    """Small wrapper around OpenCV webcam capture."""

    def __init__(self, index=CAMERA_INDEX):
        self.index = index
        self.capture = None

    def open(self):
        self.capture = cv2.VideoCapture(self.index)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open camera at index {self.index}")

    def read(self):
        if self.capture is None:
            raise RuntimeError("Camera is not open")

        success, frame = self.capture.read()
        if not success:
            return None
        return frame

    def release(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None
