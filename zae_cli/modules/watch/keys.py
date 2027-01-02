"""Read single keys from a terminal without waiting for Enter."""

import os
import sys
import time
from contextlib import contextmanager

_NAMES = {"\x1b[C": "right", "\x1b[D": "left", "\x1bOC": "right", "\x1bOD": "left", "\r": "enter", "\n": "enter"}
_NAMES |= {"ㅂ": "q", "ㅅ": "t", "ㄴ": "s", "ㅛ": "y", "ㅜ": "n"}  # the same keys while the input method is Korean


def _split(text: str) -> list:
    """Names of the keys in the text. Unknown sequences are ignored."""
    keys = []
    while text:
        if text[:3] in _NAMES:
            keys, text = [*keys, _NAMES[text[:3]]], text[3:]
        elif text[0] == "\x1b" and len(text) > 1:
            end = next((i for i, c in enumerate(text[2:], 2) if c.isalpha() or c == "~"), len(text))
            text = text[end + 1 :]
        else:
            keys, text = [*keys, _NAMES.get(text[0], "escape" if text[0] == "\x1b" else text[0].lower())], text[1:]
    return keys


@contextmanager
def keyboard():
    """Yield a function that waits up to the given seconds and returns the pressed keys."""
    if os.name == "nt":
        import msvcrt

        arrows = {"M": "right", "K": "left"}

        def read(seconds):
            end = time.monotonic() + seconds
            while not msvcrt.kbhit():
                if time.monotonic() >= end:
                    return []
                time.sleep(0.02)
            keys = []
            while msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in "\x00\xe0":
                    keys.append(arrows.get(msvcrt.getwch(), ""))
                elif key == "\x03":
                    raise KeyboardInterrupt
                else:
                    keys += _split(key)
            return keys

        yield read
        return

    import select
    import termios
    import tty

    number = sys.stdin.fileno()
    before = termios.tcgetattr(number)

    def read(seconds):
        if not select.select([number], [], [], seconds)[0]:
            return []
        data = os.read(number, 1024)
        if not data:  # the terminal is gone
            raise EOFError
        return _split(data.decode("utf-8", errors="ignore"))

    try:
        tty.setcbreak(number)  # Ctrl+C still works
        yield read
    finally:
        termios.tcsetattr(number, termios.TCSADRAIN, before)
