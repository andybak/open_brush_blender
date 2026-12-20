"""Pure-Python + NumPy PNG loader returning (H, W, 4) uint8 RGBA arrays.

Blender bundles NumPy but not Pillow. When Pillow is available it is used
directly; otherwise this module decodes non-interlaced PNG files using only
the Python standard library and NumPy.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Union

import numpy as np

try:
    from PIL import Image as _PILImage
except Exception:
    _PILImage = None

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_scanlines(raw: bytes, height: int, stride: int, bpp: int) -> np.ndarray:
    """Apply PNG scanline unfiltering (filters 0..4) into a (height, stride) uint8 array."""
    expected = height * (stride + 1)
    if len(raw) < expected:
        raise ValueError(f"Truncated PNG image data: expected {expected} bytes, got {len(raw)}")
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int16)
    pos = 0
    for y in range(height):
        flt = raw[pos]
        pos += 1
        row_buf = bytearray(raw[pos:pos + stride])
        pos += stride
        if flt == 0:
            pass
        elif flt == 1:  # Sub
            for i in range(bpp, stride):
                row_buf[i] = (row_buf[i] + row_buf[i - bpp]) & 0xFF
        elif flt == 2:  # Up
            arr = (np.frombuffer(row_buf, dtype=np.uint8).astype(np.int16) + prev) & 0xFF
            row_buf[:] = arr.astype(np.uint8).tobytes()
        elif flt == 3:  # Average
            p = prev.tolist()
            for i in range(stride):
                left = row_buf[i - bpp] if i >= bpp else 0
                up = p[i]
                row_buf[i] = (row_buf[i] + ((left + up) >> 1)) & 0xFF
        elif flt == 4:  # Paeth
            p = prev.tolist()
            for i in range(stride):
                a = row_buf[i - bpp] if i >= bpp else 0
                b = p[i]
                c = p[i - bpp] if i >= bpp else 0
                row_buf[i] = (row_buf[i] + _paeth(a, b, c)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type: {flt}")
        cur = np.frombuffer(row_buf, dtype=np.uint8)
        out[y] = cur
        prev = cur.astype(np.int16)
    return out


def _decode_png_bytes(data: bytes) -> np.ndarray:
    if data[:8] != _PNG_SIGNATURE:
        raise ValueError("Invalid PNG signature")

    pos = 8
    length = len(data)
    width = height = bit_depth = color_type = interlace = 0
    saw_ihdr = False
    palette = None
    trns = None
    idat_parts = []

    while pos + 8 <= length:
        chunk_len, chunk_type = struct.unpack(">I4s", data[pos:pos + 8])
        pos += 8
        chunk_data = data[pos:pos + chunk_len]
        pos += chunk_len + 4  # skip CRC
        if chunk_type == b"IHDR":
            if len(chunk_data) != 13:
                raise ValueError("Invalid IHDR chunk length")
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
            if comp != 0 or flt != 0:
                raise ValueError("Unsupported PNG compression/filter method")
            if interlace != 0:
                raise ValueError("Interlaced PNGs are not supported without Pillow")
            if bit_depth not in (8, 16):
                raise ValueError(f"Unsupported PNG bit depth: {bit_depth} (without Pillow)")
            saw_ihdr = True
        elif chunk_type == b"PLTE":
            palette = np.frombuffer(chunk_data, dtype=np.uint8).reshape(-1, 3)
        elif chunk_type == b"tRNS":
            trns = chunk_data
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if not saw_ihdr:
        raise ValueError("PNG missing IHDR chunk")
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PNG dimensions: {width}x{height}")

    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_map:
        raise ValueError(f"Unsupported PNG color type: {color_type}")
    channels = channels_map[color_type]
    bytes_per_sample = bit_depth // 8
    bpp = channels * bytes_per_sample
    stride = width * bpp

    raw = zlib.decompress(b"".join(idat_parts))
    rows = _unfilter_scanlines(raw, height, stride, bpp)

    if bit_depth == 16:
        # Big-endian 16-bit -> take most significant byte.
        rows = rows.reshape(height, width, channels, 2)[..., 0].copy()
    else:
        rows = rows.reshape(height, width, channels)

    if color_type == 6:  # RGBA
        return np.ascontiguousarray(rows, dtype=np.uint8)

    rgba = np.empty((height, width, 4), dtype=np.uint8)
    if color_type == 2:  # RGB
        rgba[..., :3] = rows
        if trns is not None and len(trns) >= 6:
            if bit_depth == 16:
                tk = struct.unpack(">HHH", trns[:6])
                key = np.array([v >> 8 for v in tk], dtype=np.uint8)
            else:
                tk = struct.unpack(">HHH", trns[:6])
                key = np.array([v & 0xFF for v in tk], dtype=np.uint8)
            match = np.all(rows == key, axis=-1)
            rgba[..., 3] = np.where(match, 0, 255).astype(np.uint8)
        else:
            rgba[..., 3] = 255
        return rgba

    if color_type == 0:  # Grayscale
        g = rows[..., 0]
        rgba[..., 0] = g
        rgba[..., 1] = g
        rgba[..., 2] = g
        if trns is not None and len(trns) >= 2:
            val = struct.unpack(">H", trns[:2])[0]
            key = (val >> 8) if bit_depth == 16 else (val & 0xFF)
            rgba[..., 3] = np.where(g == key, 0, 255).astype(np.uint8)
        else:
            rgba[..., 3] = 255
        return rgba

    if color_type == 4:  # Gray + Alpha
        g = rows[..., 0]
        rgba[..., 0] = g
        rgba[..., 1] = g
        rgba[..., 2] = g
        rgba[..., 3] = rows[..., 1]
        return rgba

    if color_type == 3:  # Indexed
        if palette is None:
            raise ValueError("Indexed PNG missing PLTE chunk")
        idx = rows[..., 0]
        rgba[..., :3] = palette[idx]
        if trns is not None:
            alpha_lut = np.full(len(palette), 255, dtype=np.uint8)
            t = np.frombuffer(trns, dtype=np.uint8)
            n = min(len(t), len(alpha_lut))
            alpha_lut[:n] = t[:n]
            rgba[..., 3] = alpha_lut[idx]
        else:
            rgba[..., 3] = 255
        return rgba

    raise ValueError(f"Unsupported PNG color type: {color_type}")


def load_png_rgba(path: Union[str, Path]) -> np.ndarray:
    """Load a PNG file and return a contiguous (H, W, 4) uint8 RGBA array."""
    p = Path(path)
    if _PILImage is not None:
        img = _PILImage.open(p).convert("RGBA")
        return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    return _decode_png_bytes(p.read_bytes())


__all__ = ["load_png_rgba"]
