"""全局热键，走 Win32 RegisterHotKey，不依赖第三方库。

注册完成后通过 on_ready(ok, failed) 回报成功与被占用的热键，避免静默失效。
"""
import ctypes
import threading
from ctypes import wintypes

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312

VK = {
    "D": 0x44, "O": 0x4F, "S": 0x53, "P": 0x50, "T": 0x54,
    "M": 0x4D, "Q": 0x51, "PLUS": 0xBB, "MINUS": 0xBD, "L": 0x4C,
}


def format_hotkey(mods, vk):
    parts = []
    if mods & MOD_CONTROL:
        parts.append("Ctrl")
    if mods & MOD_ALT:
        parts.append("Alt")
    if mods & MOD_SHIFT:
        parts.append("Shift")
    if mods & MOD_WIN:
        parts.append("Win")
    rev = {v: k for k, v in VK.items()}
    key = rev.get(vk, f"0x{vk:02X}")
    if key == "PLUS":
        key = "+"
    elif key == "MINUS":
        key = "-"
    parts.append(key)
    return "+".join(parts)


class HotkeyThread(threading.Thread):
    def __init__(self, bindings, on_hotkey, on_ready=None):
        """bindings: [(name, modifiers, vk_code), ...]"""
        super().__init__(daemon=True)
        self.bindings = bindings
        self.on_hotkey = on_hotkey
        self.on_ready = on_ready
        self._id_map = {}
        self.ok = []
        self.failed = []  # [(name, label), ...]

    def run(self):
        user32 = ctypes.windll.user32
        for i, (name, mods, vk) in enumerate(self.bindings):
            hid = 1000 + i
            self._id_map[hid] = name
            if user32.RegisterHotKey(None, hid, mods | MOD_NOREPEAT, vk):
                self.ok.append(name)
            else:
                self.failed.append((name, format_hotkey(mods, vk)))
        if self.on_ready is not None:
            try:
                self.on_ready(list(self.ok), list(self.failed))
            except Exception:
                pass
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) != 0:
            if msg.message == WM_HOTKEY:
                name = self._id_map.get(int(msg.wParam))
                if name:
                    try:
                        self.on_hotkey(name)
                    except Exception:
                        pass


def start(bindings, on_hotkey, on_ready=None):
    t = HotkeyThread(bindings, on_hotkey, on_ready=on_ready)
    t.start()
    return t
