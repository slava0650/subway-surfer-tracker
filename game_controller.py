import time

import pyautogui

from config import COMMAND_COOLDOWN


class GameController:
    """Sends keyboard commands with a cooldown to avoid repeated spam."""

    KEY_MAP = {
        "left": "left",
        "right": "right",
        "up": "up",
        "down": "down",
    }

    def __init__(self, cooldown=COMMAND_COOLDOWN):
        self.cooldown = cooldown
        self.last_command_time = 0

    def send_command(self, command):
        if command not in self.KEY_MAP:
            return False

        if not self.is_cooldown_ready():
            return False

        pyautogui.press(self.KEY_MAP[command])
        self.last_command_time = time.time()
        return True

    def is_cooldown_ready(self):
        return time.time() - self.last_command_time >= self.cooldown
