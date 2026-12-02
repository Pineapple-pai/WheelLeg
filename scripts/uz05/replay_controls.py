"""Keyboard command mailbox; the viewer thread never writes simulation state."""
from queue import Empty, SimpleQueue
from dataclasses import dataclass

# GLFW key codes: top-row digits 48..57 and keypad digits 320..329.
DIGIT_COMMANDS = {
    1: ("mode", "forward"), 2: ("mode", "reverse"),
    3: ("height", 0.01), 4: ("height", -0.01),
    5: ("mode", "yaw"), 6: ("mode", "yaw_right"),
    7: ("mode", "stand"),
}
LETTER_COMMANDS = {
    ord('W'): ("translation", 1), ord('S'): ("translation", -1),
    ord('A'): ("turn", 1), ord('D'): ("turn", -1),
}


def robot_keycodes():
    """GLFW physical keys owned by robot control, shared with the UI filter."""
    return (*LETTER_COMMANDS, ord('Q'), ord('E'), 32,
            *(48+d for d in DIGIT_COMMANDS),
            *(320+d for d in DIGIT_COMMANDS), 82, 45, 43, 61, 333, 334, 336)


GLFW_HELD_MAP = {
    ord('W'): ("vx", 1), ord('S'): ("vx", -1),
    ord('A'): ("yaw", 1), ord('D'): ("yaw", -1),
    ord('Q'): ("height", 1), ord('E'): ("height", -1),
}


def held_state_from_glfw_keys(keycodes) -> dict:
    """Convert currently held GLFW keycodes into the ramp() axis dict."""
    state = {}
    for code in keycodes:
        mapped = GLFW_HELD_MAP.get(int(code))
        if mapped is not None:
            axis, sign = mapped
            state[axis] = sign
    return state
TRANSLATION_SIGNS = {'forward': 1, 'reverse': -1, 'mixed_left': 1, 'mixed': 1,
                     'reverse_left': -1, 'reverse_right': -1}
# Reverse gears steer the way a driver reversing a car does: the head swings
# opposite to the direction of travel, so "left" means a negative yaw.
TURN_SIGNS = {'yaw': 1, 'yaw_right': -1, 'mixed_left': 1, 'mixed': -1,
              'reverse_left': -1, 'reverse_right': 1}
MODE_BY_SIGNS = {(0, 0): 'stand', (1, 0): 'forward', (-1, 0): 'reverse',
                 (0, 1): 'yaw', (0, -1): 'yaw_right', (1, 1): 'mixed_left',
                 (1, -1): 'mixed', (-1, 1): 'reverse_right', (-1, -1): 'reverse_left'}
KEYBOARD_HELP = """点击 MuJoCo 场景使窗口获得焦点：
按住 W / S：前进、后退目标速度连续爬升（默认 0.8 m/s²，可用 --keyboard-vx-accel 调整），松开立即归零
按住 A / D：转向目标连续变化（1.2 rad/s²，上限 --yaw-rate），松开归零；可与 W/S 同时按住
倒车时 A/D 按行进方向取号（S+A 往左后方、S+D 往右后方）
按住 Q / E：腿长连续升 / 降（0.06 m/s），松开保持
空格：速度与转向归零
数字 1..7：直接跳到固定档位（1 前进、2 后退、5/6 原地左/右转、7 站立），保留高度
3 / 4 与 - / +：腿长、速度的单步微调，同样保留其余分量
R：重置回合
按住加速由 X 服务器轮询实现：MuJoCo 只把按下事件交给 Python，没有松开事件。
数值限制在模型训练范围内；倒下或按 R 时重置并保持当前目标。
--once 在首次倒下时退出。
"""


class KeyboardMailbox:
    def __init__(self):
        self.queue = SimpleQueue()

    def on_key(self, keycode: int):
        digit = keycode - 320 if 320 <= keycode <= 329 else keycode - 48
        letter = keycode - 32 if ord('a') <= keycode <= ord('z') else keycode
        command = LETTER_COMMANDS.get(letter, DIGIT_COMMANDS.get(digit))
        if keycode in (82, 114):  # R / r
            command = ("reset", None)
        elif keycode == 32:  # Space
            command = ("mode", "stand")
        elif keycode in (45, 333):  # minus / GLFW_KEY_KP_SUBTRACT
            command = ("adjust", -1)
        elif keycode in (43, 61, 334, 336):  # plus, equal, keypad add/equal
            command = ("adjust", 1)
        if command is not None:
            self.queue.put(command)

    def drain(self):
        commands = []
        while True:
            try:
                commands.append(self.queue.get_nowait())
            except Empty:
                return commands


class HeldKeyTracker:
    """Polls the X server for physically held keys.

    The MuJoCo viewer hands Python only key-press events, so a "hold to
    accelerate" control has to ask the X server which keys are down instead of
    counting presses. Returns zeros when X is unavailable (headless runs).
    """

    KEYS = {
        "w": ("vx", 1), "s": ("vx", -1),
        "a": ("yaw", 1), "d": ("yaw", -1),
        "q": ("height", 1), "e": ("height", -1),
        "space": ("zero", 1),
    }

    def __init__(self):
        self._x11 = None
        self._display = None
        self._buffer = None
        self._keycodes = {}
        try:
            import ctypes
            x11 = ctypes.CDLL("libX11.so.6")
            x11.XOpenDisplay.restype = ctypes.c_void_p
            x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
            display = x11.XOpenDisplay(None)
            if not display:
                return
            x11.XStringToKeysym.restype = ctypes.c_ulong
            x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
            x11.XKeysymToKeycode.restype = ctypes.c_ubyte
            x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            x11.XQueryKeymap.restype = ctypes.c_int
            x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char)]
            for name in self.KEYS:
                keysym = x11.XStringToKeysym(name.encode())
                keycode = int(x11.XKeysymToKeycode(display, keysym))
                if keycode:
                    self._keycodes[name] = keycode
            self._x11, self._display = x11, display
            self._buffer = ctypes.create_string_buffer(32)
        except (OSError, AttributeError):
            self._x11 = None

    @property
    def available(self) -> bool:
        return self._x11 is not None and bool(self._keycodes)

    def held(self) -> dict:
        if not self.available:
            return {}
        self._x11.XQueryKeymap(self._display, self._buffer)
        raw = bytes(self._buffer)
        state = {}
        for name, keycode in self._keycodes.items():
            if keycode // 8 >= len(raw):
                continue
            if raw[keycode // 8] & (1 << (keycode % 8)):
                axis, sign = self.KEYS[name]
                if axis == "zero":
                    state["zero"] = 1
                else:
                    state[axis] = sign
        return state


@dataclass
class KeyboardCommandState:
    mode: str = "stand"
    height: float = 0.27
    speed: float = 0.3
    turn_speed: float = 1.0
    # Continuous targets written by ramp(); None keeps the stepped behaviour
    # driven by mode/speed/turn_speed so the digit keys still jump instantly.
    hold_vx: float | None = None
    hold_yaw: float | None = None

    def ramp(self, dt, held, vx_range, yaw_range, height_range,
             vx_accel=.8, yaw_accel=1.2, height_accel=.06):
        """Integrate held keys into smoothed vx/yaw/height targets.

        GLFW only reports key presses to the viewer, so the caller polls the X
        server for what is physically held and feeds the result in here.
        """
        def clamp(x, bounds):
            return min(max(float(x), bounds[0]), bounds[1])

        vx_dir = int(held.get("vx", 0))
        yaw_dir = int(held.get("yaw", 0))
        self.height = clamp(self.height + held.get("height", 0) * height_accel * dt, height_range)
        # A height-only nudge (Q/E, or digits 3/4) must not touch the vx/yaw
        # target: pressing it while turning with 5/6 has to keep the yaw
        # command alive instead of stopping the turn mid-way.
        if not (vx_dir or yaw_dir or held.get("zero")
                or self.hold_vx is not None or self.hold_yaw is not None):
            return self
        if held.get("zero"):
            self.hold_vx = 0.0
            self.hold_yaw = 0.0
        if self.hold_vx is None:
            self.hold_vx = 0.0
        if self.hold_yaw is None:
            self.hold_yaw = 0.0
        # A released key means "no command": the target drops straight back to
        # zero and the stage's own slew limiter handles the actual slow-down.
        self.hold_vx = clamp((self.hold_vx if vx_dir else 0.0) + vx_dir * vx_accel * dt, vx_range)
        # Driving backwards flips the meaning of "left" and "right": the head
        # swings one way while the body travels the other. Negate the turn so
        # A always moves the robot to the viewer's left, forwards or in reverse.
        turn = float(yaw_dir) * (-1.0 if self.hold_vx < -.05 else 1.0)
        if turn and self.hold_yaw and (self.hold_yaw > 0) != (turn > 0):
            self.hold_yaw = 0.0
        self.hold_yaw = clamp((self.hold_yaw if turn else 0.0) + turn * yaw_accel * dt, yaw_range)
        sign = lambda value: 0 if abs(value) < 1e-6 else (1 if value > 0 else -1)
        self.mode = MODE_BY_SIGNS[(sign(self.hold_vx), sign(self.hold_yaw))]
        return self

    def handle(self, kind, value, vx_range, yaw_range, height_range):
        def clamp(x, bounds):
            return min(max(float(x), bounds[0]), bounds[1])
        if kind == "mode":
            self.hold_vx = None
            self.hold_yaw = None
            self.mode = value
        elif kind in ('translation', 'turn'):
            self.hold_vx = None
            self.hold_yaw = None
            vx = int(value) if kind == 'translation' else TRANSLATION_SIGNS.get(self.mode, 0)
            yaw = int(value) if kind == 'turn' else TURN_SIGNS.get(self.mode, 0)
            self.mode = MODE_BY_SIGNS[vx, yaw]
        elif kind == "height":
            if self.mode == "random":
                self.mode = "height"
            self.height = clamp(self.height + value, height_range)
        elif kind == "adjust":
            self.hold_vx = None
            self.hold_yaw = None
            if self.mode in TRANSLATION_SIGNS:
                cap = -vx_range[0] if TRANSLATION_SIGNS[self.mode]<0 else vx_range[1]
                self.speed = clamp(self.speed + value * .05, (0, max(0, cap)))
            if self.mode in TURN_SIGNS:
                cap = -yaw_range[0] if TURN_SIGNS[self.mode]<0 else yaw_range[1]
                self.turn_speed = clamp(self.turn_speed + value * .1, (0, max(0, cap)))
            if self.mode not in TRANSLATION_SIGNS and self.mode not in TURN_SIGNS:
                self.mode = "height" if self.mode == "random" else self.mode
                self.height = clamp(self.height + value * .01, height_range)

    def command(self):
        if self.hold_vx is not None or self.hold_yaw is not None:
            return [self.hold_vx or 0.0, 0.0, self.hold_yaw or 0.0, self.height, 0.0]
        vx = TRANSLATION_SIGNS.get(self.mode, 0)*self.speed
        yaw = TURN_SIGNS.get(self.mode, 0)*self.turn_speed
        return [vx, 0.0, yaw, self.height, 0.0]
