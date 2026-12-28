"""Cross-platform hotkey lookup tables and combo parsers for native OS actions."""

from __future__ import annotations

_WIN_VK_MAP: dict[str, int] = {
    "ctrl": 0x11, "control": 0x11, "shift": 0x10, "alt": 0x12, "option": 0x12, "win": 0x5B, "meta": 0x5B, "super": 0x5B, "cmd": 0x11, "command": 0x11,
    "enter": 0x0D, "return": 0x0D, "tab": 0x09, "space": 0x20, "esc": 0x1B, "escape": 0x1B,
    "backspace": 0x08, "delete": 0x2E, "del": 0x2E, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "page_up": 0x21, "pagedown": 0x22, "page_down": 0x22,
    "plus": 0xBB, "=": 0xBB, "+": 0xBB, "minus": 0xBD, "-": 0xBD,
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}

_MACOS_MODIFIER_FLAGS: dict[str, tuple[int, int]] = {
    "cmd": (0x00100000, 55), "command": (0x00100000, 55), "meta": (0x00100000, 55), "super": (0x00100000, 55),
    "ctrl": (0x00040000, 59), "control": (0x00040000, 59), "alt": (0x00080000, 58), "option": (0x00080000, 58), "shift": (0x00020000, 56),
}

_MACOS_KEYCODE_MAP: dict[str, int] = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17,
    "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "equal": 24, "+": 24, "plus": 24,
    "9": 25, "7": 26, "-": 27, "minus": 27, "8": 28, "0": 29, "]": 30, "rightbracket": 30, "rbracket": 30,
    "o": 31, "u": 32, "[": 33, "leftbracket": 33, "lbracket": 33, "i": 34, "p": 35, "return": 36, "enter": 36, "l": 37, "j": 38, "'": 39, "quote": 39,
    "k": 40, ";": 41, "semicolon": 41, "\\": 42, "backslash": 42, ",": 43, "comma": 43, "/": 44, "slash": 44, "n": 45, "m": 46, ".": 47, "period": 47,
    "tab": 48, "space": 49, "`": 50, "grave": 50, "backspace": 51, "delete": 51, "esc": 53, "escape": 53,
    "home": 115, "pageup": 116, "page_up": 116, "del": 117, "forwarddelete": 117, "end": 119, "pagedown": 121, "page_down": 121,
    "left": 123, "right": 124, "down": 125, "up": 126,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111,
}


def parse_hotkey_combo(combo: str) -> list[str]:
    """Parse a hotkey string into ordered key tokens, preserving literal ``+`` and ``-`` keys."""
    raw = combo.strip()
    if not raw or raw in ("+", "-"):
        return [raw] if raw else []
    sep = "+" if "+" in raw else ("-" if "-" in raw else "")
    if not sep:
        return [raw]
    tokens, parts, idx = [], raw.split(sep), 0
    while idx < len(parts):
        if piece := parts[idx].strip():
            tokens.append(piece)
            idx += 1
        elif idx + 1 < len(parts) and not parts[idx + 1].strip():
            tokens.append(sep)
            idx += 2
        else:
            idx += 1
    return tokens


def resolve_macos_hotkey(combo: str) -> tuple[int, int] | None:
    """Resolve ``combo`` to ``(macos_keycode, cg_modifier_flags)`` or ``None`` if invalid."""
    tokens = parse_hotkey_combo(combo)
    if not tokens:
        return None
    flags, mod_keycodes, primary = 0, [], None
    for tok in tokens:
        key = tok.strip().lower()
        if key in _MACOS_MODIFIER_FLAGS:
            mask, mod_vk = _MACOS_MODIFIER_FLAGS[key]
            flags |= mask
            mod_keycodes.append(mod_vk)
        elif key in _MACOS_KEYCODE_MAP:
            primary = _MACOS_KEYCODE_MAP[key]
        else:
            return None
    return (primary, flags) if primary is not None else ((mod_keycodes[-1], flags) if mod_keycodes else None)
