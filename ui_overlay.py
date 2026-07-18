import cv2
import numpy as np

from config import UI_CAMERA_DISPLAY_WIDTH, UI_CAMERA_MIN_HEIGHT, UI_PANEL_WIDTH


class UIOverlay:
    """Draws a lightweight OpenCV debug interface on top of the webcam frame."""

    def __init__(
        self,
        panel_width=UI_PANEL_WIDTH,
        camera_width=UI_CAMERA_DISPLAY_WIDTH,
        camera_min_height=UI_CAMERA_MIN_HEIGHT,
    ):
        self.panel_width = panel_width
        self.camera_width = camera_width
        self.camera_min_height = camera_min_height
        self.panel_bg = (20, 20, 20)
        self.panel_border = (70, 70, 70)
        self.text = (245, 245, 245)
        self.ok = (70, 220, 120)
        self.warn = (80, 180, 255)
        self.bad = (80, 80, 255)
        self.base_line = (255, 180, 60)
        self.current_line = (60, 220, 255)
        self.threshold_line = (80, 80, 255)

    def draw_status_panel(self, frame, state):
        h, w = frame.shape[:2]

        tracking = "OK" if state["tracking_ok"] else "LOST"
        tracking_color = self.ok if state["tracking_ok"] else self.bad
        sending = "ON" if state["command_sending_enabled"] else "OFF"
        sending_color = self.ok if state["command_sending_enabled"] else self.warn

        self._section_title(frame, "STATUS", 20)
        self._text(frame, f"Tracking: {tracking}", (10, 43), tracking_color, scale=0.45)
        self._text(frame, f"Mode: {state['mode']}", (10, 63), self.text, scale=0.45)
        self._text(frame, f"Commands: {sending}", (10, 83), sending_color, scale=0.45)

        if state["mode"] == "CALIBRATION":
            detected = "YES" if state["tracking_ok"] else "NO"
            self._text(frame, "Stand normally", (10, 113), self.text, scale=0.45)
            self._text(frame, f"Countdown: {state['calibration_time_left']}s", (10, 133), self.text, scale=0.45)
            self._text(frame, f"Body: {detected}", (10, 153), self.text, scale=0.45)

    def draw_center_lines(self, frame, state):
        h, w = frame.shape[:2]
        base_center_x = state.get("base_center_x")
        current_center_x = state.get("current_center_x")

        if base_center_x is not None:
            x = int(base_center_x * w)
            cv2.line(frame, (x, 0), (x, h), self.base_line, 2)
            self._label(frame, "BASE CENTER", (x + 6, 24), self.base_line)

        if current_center_x is not None:
            x = int(current_center_x * w)
            cv2.line(frame, (x, 0), (x, h), self.current_line, 2)
            self._label(frame, "CURRENT CENTER", (x + 6, 48), self.current_line)

    def draw_calibration_lines(self, frame, state):
        h, w = frame.shape[:2]
        base_head_y = state.get("base_head_y")
        crouch_threshold_y = state.get("crouch_threshold_y")

        if base_head_y is not None:
            y = int(base_head_y * h)
            cv2.line(frame, (0, y), (w, y), self.base_line, 2)
            self._label(frame, "BASE HEAD", (w - 150, max(20, y - 8)), self.base_line)

        if crouch_threshold_y is not None:
            y = int(crouch_threshold_y * h)
            cv2.line(frame, (0, y), (w, y), self.threshold_line, 2)
            self._label(frame, "CROUCH", (w - 150, max(20, y - 8)), self.threshold_line)

    def draw_command_info(self, frame, state):
        h, w = frame.shape[:2]
        top = 110

        cooldown = "READY" if state["cooldown_ready"] else "WAIT"
        armed = "READY" if state.get("gesture_armed") else "RESET"
        gesture = state["current_gesture"] or "None"
        command = state["last_command"] or "None"
        current_center = self._format_float(state.get("current_center_x"))
        base_center = self._format_float(state.get("base_center_x"))
        target_lane = self._lane_name(state.get("target_lane"))
        game_lane = self._lane_name(state.get("game_lane"))

        self._section_title(frame, "COMMANDS", top)
        self._text(frame, f"Gesture: {gesture}", (10, top + 23), self.text, scale=0.43)
        self._text(frame, f"Last: {command}", (10, top + 43), self.text, scale=0.43)
        self._text(frame, f"FPS: {state['fps']:.1f}  Cool: {cooldown}", (10, top + 63), self.ok if state["cooldown_ready"] else self.warn, scale=0.43)
        self._text(frame, f"Gate: {armed}", (10, top + 83), self.ok if state.get("gesture_armed") else self.warn, scale=0.43)
        self._text(frame, f"Center: {current_center}  Base: {base_center}", (10, top + 103), self.text, scale=0.4)
        self._text(frame, f"Body lane: {target_lane}", (10, top + 123), self.text, scale=0.43)
        self._text(frame, f"Game lane: {game_lane}", (10, top + 143), self.text, scale=0.43)
        self._text(frame, f"Key: {state.get('last_key') or 'None'}", (10, top + 163), self.text, scale=0.43)

    def draw_tuning_info(self, frame, state):
        top = 295
        self._section_title(frame, "TUNING", top)
        self._text(
            frame,
            f"H:{state.get('head_line_offset', 0):+.2f} Crouch:{state.get('crouch_line_offset', 0):+.2f}",
            (10, top + 23),
            self.text,
            scale=0.39,
        )
        self._text(
            frame,
            f"BaseX:{state.get('center_line_offset', 0):+.2f} Jump:{state.get('hand_raise_offset', 0):+.2f}",
            (10, top + 43),
            self.text,
            scale=0.39,
        )

    def draw_controls_hint(self, frame):
        h, w = frame.shape[:2]
        top = 365
        self._section_title(frame, "KEYS", top)
        self._text(frame, "Q quit P pause R recal", (10, top + 20), self.text, scale=0.38)
        self._text(frame, "T commands D overlay", (10, top + 38), self.text, scale=0.38)
        self._text(frame, "1/2 head  3/4 crouch", (10, top + 61), self.text, scale=0.38)
        self._text(frame, "5/6 base center", (10, top + 79), self.text, scale=0.38)
        self._text(frame, "7/8 jump sensitivity", (10, top + 97), self.text, scale=0.38)
        self._text(frame, "0 reset tuning  9 lane=center", (10, top + 115), self.text, scale=0.34)

    def draw_all(self, frame, state):
        camera_frame = self._resize_camera(frame.copy())
        self.draw_center_lines(camera_frame, state)
        self.draw_calibration_lines(camera_frame, state)

        h, _ = camera_frame.shape[:2]
        panel = np.full((h, self.panel_width, 3), self.panel_bg, dtype=np.uint8)
        cv2.line(panel, (0, 0), (0, h), self.panel_border, 1)
        self.draw_status_panel(panel, state)
        if state["mode"] != "CALIBRATION":
            self.draw_command_info(panel, state)
            self.draw_tuning_info(panel, state)
        self.draw_controls_hint(panel)
        return np.hstack((camera_frame, panel))

    def _resize_camera(self, frame):
        h, w = frame.shape[:2]
        if w == self.camera_width and h >= self.camera_min_height:
            return frame
        scale = max(self.camera_width / w, self.camera_min_height / h)
        new_width = max(1, int(w * scale))
        new_height = max(1, int(h * scale))
        return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)

    def _text(self, frame, text, position, color, scale=0.5, thickness=1):
        cv2.putText(
            frame,
            text,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def _label(self, frame, text, position, color):
        self._text(frame, text, position, color, scale=0.4, thickness=1)

    def _section_title(self, frame, text, y):
        self._text(frame, text, (10, y), self.warn, scale=0.45, thickness=1)
        cv2.line(frame, (10, y + 8), (self.panel_width - 10, y + 8), self.panel_border, 1)

    def _format_float(self, value):
        if value is None:
            return "None"
        return f"{value:.3f}"

    def _lane_name(self, lane):
        if lane is None:
            return "unknown"
        if lane < 0:
            return "left"
        if lane > 0:
            return "right"
        return "center"
