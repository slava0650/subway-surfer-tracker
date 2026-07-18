CAMERA_INDEX = 0
CALIBRATION_SECONDS = 3
LEFT_RIGHT_THRESHOLD = 0.08
CROUCH_THRESHOLD = 0.08
COMMAND_COOLDOWN = 0.4
DEBUG_WINDOW_NAME = "Subway Motion Control"

# Display tuning. These do not affect MediaPipe tracking accuracy.
UI_CAMERA_DISPLAY_WIDTH = 640
UI_CAMERA_MIN_HEIGHT = 480
UI_PANEL_WIDTH = 280

# UI-only offset for the yellow base head line.
# Negative values move it up, positive values move it down.
HEAD_LINE_OFFSET = 0.0

# Offset for the yellow base center line and real left/right trigger center.
# Negative values move it left, positive values move it right.
CENTER_LINE_OFFSET = 0.0

# Extra offset for the red crouch line and the real crouch trigger.
# Negative values move it up and make crouch easier to trigger.
# Positive values move it down and make crouch harder to trigger.
CROUCH_LINE_OFFSET = 0.0

# Wrist tolerance for jump detection.
# Positive values make jump easier: wrists can be slightly below shoulders.
HAND_RAISE_OFFSET = 0.06

# Runtime tuning step for moving reference lines with hotkeys.
LINE_ADJUST_STEP = 0.01
