"""Minimal 8-bit grayscale PNG writer (standard library only).

Used inside Blender to write instance masks with exact integer values,
avoiding Blender's colour management. No bpy import, so it is testable on
the host.
"""

from __future__ import annotations

import os
import struct
import zlib
from collections.abc import Sequence


def _chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def encode_gray_png(rows: Sequence[bytes], width: int) -> bytes:
    """Encode rows of ``width`` uint8 values (top row first) as a PNG."""
    if any(len(r) != width for r in rows):
        raise ValueError("every row must have exactly `width` bytes")
    header = struct.pack(">IIBBBBB", width, len(rows), 8, 0, 0, 0, 0)  # 8-bit grayscale
    raw = b"".join(b"\x00" + bytes(r) for r in rows)  # filter type 0 per row
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw, 6))
        + _chunk(b"IEND", b"")
    )


def write_gray_png(path: str | os.PathLike[str], rows: Sequence[bytes], width: int) -> None:
    with open(path, "wb") as f:
        f.write(encode_gray_png(rows, width))
