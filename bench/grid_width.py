"""Check the native step width before allocating a grid probe."""
import ctypes
import os


def check_width(parser, width, option, *, extra_flags=()):
    # Unset allows the full grid. Even an explicit zero selects 32.
    raw = os.getenv("TR_LOWVRAM")
    # os.putenv can change the value seen by the native loader alone.
    if os.name == "posix":
        getenv = ctypes.CDLL(None).getenv
        getenv.argtypes = [ctypes.c_char_p]
        getenv.restype = ctypes.c_char_p
        for name in ("TR_LOWVRAM", "TR_BATCH_EXACT", "TR_BATCH_WIDE", *extra_flags):
            value = os.getenv(name)
            native = getenv(name.encode("ascii"))
            if native != (None if value is None else os.fsencode(value)):
                parser.error(f"{name} differs between Python and the native loader")
    if raw is not None:
        raw = raw.strip(" \t\r\n\v\f")
        digits = raw[1:] if raw.startswith(("+", "-")) else raw
        if not digits.isascii() or not digits.isdecimal() or len(digits) > 10:
            parser.error("TR_LOWVRAM must be a signed 32-bit decimal integer")
        limit = int(raw)
        if not -(2**31) <= limit < 2**31:
            parser.error("TR_LOWVRAM must be a signed 32-bit decimal integer")
        if width > (32 if limit <= 1 else max(16, limit)):
            parser.error(f"TR_LOWVRAM limits the step width below {option}")
