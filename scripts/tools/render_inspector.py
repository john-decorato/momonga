#!/usr/bin/env python3
"""Visual, HDR/EXR AOV, diff/SSIM, crop, and PBRT scene geometry diagnostics CLI."""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


EXR_MAGIC = 20000630
EXR_PIXEL_UINT = 0
EXR_PIXEL_HALF = 1
EXR_PIXEL_FLOAT = 2
EXR_COMPRESSION_NONE = 0
EXR_COMPRESSION_RLE = 1
EXR_COMPRESSION_ZIPS = 2
EXR_COMPRESSION_ZIP = 3


def _read_cstr(buf: bytes, offset: int) -> tuple[str, int]:
    end = buf.find(b"\x00", offset)
    if end < 0:
        raise ValueError(f"Unterminated string in EXR header at byte {offset}")
    return buf[offset:end].decode("utf-8", errors="replace"), end + 1


def _exr_rle_decompress(src: bytes, expected_len: int) -> bytes:
    out = bytearray()
    pos = 0
    n = len(src)
    while pos < n:
        count = struct.unpack_from("<b", src, pos)[0]
        pos += 1
        if count < 0:
            run = -count
            if pos + run > n:
                raise ValueError("Truncated EXR RLE literal run")
            out.extend(src[pos : pos + run])
            pos += run
        else:
            run = count + 1
            if pos >= n:
                raise ValueError("Truncated EXR RLE repeat run")
            out.extend(bytes([src[pos]]) * run)
            pos += 1
    if len(out) != expected_len:
        raise ValueError(f"EXR RLE size mismatch: got {len(out)}, expected {expected_len}")
    return bytes(out)


def _exr_unpredict_and_reconstruct(raw: bytes) -> bytes:
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    n = arr.size
    if n == 0:
        return b""
    if n > 1:
        arr[1:] -= 128
        arr = (np.cumsum(arr) & 0xFF).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)
    out = np.empty(n, dtype=np.uint8)
    half = (n + 1) // 2
    out[0::2] = arr[:half]
    out[1::2] = arr[half:]
    return out.tobytes()


def read_exr(path: Path) -> dict[str, Any]:
    """Read an OpenEXR 2.0 scanline file (NONE/RLE/ZIPS/ZIP, HALF/FLOAT) with metadata."""
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"File too small to be EXR: {path}")

    magic, version_flags = struct.unpack_from("<II", data, 0)
    if magic != EXR_MAGIC:
        raise ValueError(f"Invalid EXR magic {magic} in {path}")
    version = version_flags & 0xFF
    if version != 2:
        raise ValueError(f"Unsupported EXR version {version} in {path}")
    if version_flags & 0x200:
        raise ValueError(f"Tiled EXR is not supported by minimal reader: {path}")

    off = 8
    channels: list[tuple[str, int, int, int]] = []
    string_attrs: dict[str, str] = {}
    attrs: dict[str, Any] = {}
    compression = EXR_COMPRESSION_NONE
    data_window: tuple[int, int, int, int] | None = None

    while off < len(data):
        if data[off] == 0:
            off += 1
            break
        attr_name, off = _read_cstr(data, off)
        attr_type, off = _read_cstr(data, off)
        (attr_size,) = struct.unpack_from("<i", data, off)
        off += 4
        attr_bytes = data[off : off + attr_size]
        off += attr_size

        if attr_name == "channels" and attr_type == "chlist":
            coff = 0
            while coff < len(attr_bytes):
                if attr_bytes[coff] == 0:
                    break
                ch_name, coff = _read_cstr(attr_bytes, coff)
                pixel_type, _p_linear, _pad0, _pad1, _pad2, x_samp, y_samp = struct.unpack_from(
                    "<iBBBBii", attr_bytes, coff
                )
                coff += 16
                channels.append((ch_name, pixel_type, x_samp, y_samp))
        elif attr_name == "compression" and attr_size >= 1:
            compression = attr_bytes[0]
        elif attr_name == "dataWindow" and attr_size == 16:
            data_window = struct.unpack_from("<4i", attr_bytes, 0)
        elif attr_type == "string":
            val = attr_bytes.decode("utf-8", errors="replace")
            string_attrs[attr_name] = val
            attrs[attr_name] = val
        elif attr_type == "float" and attr_size == 4:
            attrs[attr_name] = struct.unpack_from("<f", attr_bytes, 0)[0]
        elif attr_type == "int" and attr_size == 4:
            attrs[attr_name] = struct.unpack_from("<i", attr_bytes, 0)[0]
        elif attr_type == "v3f" and attr_size == 12:
            attrs[attr_name] = list(struct.unpack_from("<3f", attr_bytes, 0))
        elif attr_type == "m44f" and attr_size == 64:
            attrs[attr_name] = list(struct.unpack_from("<16f", attr_bytes, 0))
        elif attr_type == "chromaticities" and attr_size == 32:
            r_x, r_y, g_x, g_y, b_x, b_y, w_x, w_y = struct.unpack_from("<8f", attr_bytes, 0)
            attrs[attr_name] = {
                "r": [r_x, r_y],
                "g": [g_x, g_y],
                "b": [b_x, b_y],
                "w": [w_x, w_y],
            }

    if compression not in (
        EXR_COMPRESSION_NONE,
        EXR_COMPRESSION_RLE,
        EXR_COMPRESSION_ZIPS,
        EXR_COMPRESSION_ZIP,
    ):
        raise ValueError(f"Compressed EXR (compression={compression}) is not supported: {path}")
    if data_window is None or not channels:
        raise ValueError(f"Missing dataWindow or channels in EXR header: {path}")

    xmin, ymin, xmax, ymax = data_window
    width = xmax - xmin + 1
    height = ymax - ymin + 1
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid EXR dimensions {width}x{height} in {path}")

    for ch_name, pixel_type, _, _ in channels:
        if pixel_type not in (EXR_PIXEL_FLOAT, EXR_PIXEL_HALF):
            raise ValueError(
                f"Unsupported EXR pixel type {pixel_type} on channel '{ch_name}' in {path}"
            )

    lines_per_chunk = 16 if compression == EXR_COMPRESSION_ZIP else 1
    num_chunks = (height + lines_per_chunk - 1) // lines_per_chunk
    offsets = struct.unpack_from(f"<{num_chunks}Q", data, off)
    ch_arrays: dict[str, np.ndarray] = {
        name: np.zeros((height, width), dtype=np.float32) for name, _, _, _ in channels
    }
    row_bytes = sum(width * (4 if pt == EXR_PIXEL_FLOAT else 2) for _, pt, _, _ in channels)

    for chunk_off in offsets:
        y_coord, data_size = struct.unpack_from("<ii", data, chunk_off)
        row_start = y_coord - ymin
        if not (0 <= row_start < height):
            raise ValueError(f"Scanline y={y_coord} out of dataWindow [{ymin}, {ymax}]")
        cur_start = chunk_off + 8
        end_chunk = cur_start + data_size
        if end_chunk > len(data):
            raise ValueError(f"Truncated EXR scanline chunk at y={y_coord}")

        lines_in_chunk = min(lines_per_chunk, height - row_start)
        expected_unpacked = lines_in_chunk * row_bytes
        raw_chunk = data[cur_start:end_chunk]

        if compression == EXR_COMPRESSION_NONE or data_size == expected_unpacked:
            chunk_buf = raw_chunk
        elif compression == EXR_COMPRESSION_RLE:
            chunk_buf = _exr_unpredict_and_reconstruct(_exr_rle_decompress(raw_chunk, expected_unpacked))
        else:
            inflated = zlib.decompress(raw_chunk)
            if len(inflated) != expected_unpacked:
                raise ValueError(
                    f"EXR ZIP size mismatch at y={y_coord}: got {len(inflated)}, expected {expected_unpacked}"
                )
            chunk_buf = _exr_unpredict_and_reconstruct(inflated)

        cur = 0
        for dy in range(lines_in_chunk):
            row = row_start + dy
            for ch_name, pixel_type, _, _ in channels:
                if pixel_type == EXR_PIXEL_FLOAT:
                    nbytes = width * 4
                    ch_arrays[ch_name][row, :] = np.frombuffer(
                        chunk_buf, dtype="<f4", count=width, offset=cur
                    )
                else:
                    nbytes = width * 2
                    ch_arrays[ch_name][row, :] = np.frombuffer(
                        chunk_buf, dtype="<f2", count=width, offset=cur
                    ).astype(np.float32)
                cur += nbytes

    layers: dict[str, np.ndarray] = {}
    used: set[str] = set()

    def _add_rgb_layer(layer_name: str, c0: str, c1: str, c2: str) -> None:
        if c0 in ch_arrays and c1 in ch_arrays and c2 in ch_arrays:
            layers[layer_name] = np.stack([ch_arrays[c0], ch_arrays[c1], ch_arrays[c2]], axis=-1)
            used.update([c0, c1, c2])

    def _add_scalar_layer(layer_name: str, ch: str) -> None:
        if ch in ch_arrays:
            layers[layer_name] = np.repeat(ch_arrays[ch][..., None], 3, axis=-1)
            used.add(ch)

    _add_rgb_layer("beauty", "R", "G", "B")
    _add_rgb_layer("albedo", "albedo.R", "albedo.G", "albedo.B")
    _add_rgb_layer("normal", "normal.X", "normal.Y", "normal.Z")
    _add_rgb_layer("position", "position.X", "position.Y", "position.Z")
    _add_scalar_layer("depth", "depth.Z")
    _add_rgb_layer("direct", "direct.R", "direct.G", "direct.B")
    _add_rgb_layer("indirect", "indirect.R", "indirect.G", "indirect.B")
    _add_rgb_layer("volume", "volume.R", "volume.G", "volume.B")
    _add_rgb_layer("volumeScatter", "volumeScatter.R", "volumeScatter.G", "volumeScatter.B")
    _add_scalar_layer("roughness", "roughness.Y")

    # Group any remaining channels by dotted prefix
    rem_groups: dict[str, dict[str, np.ndarray]] = {}
    for ch_name, arr in ch_arrays.items():
        if ch_name in used:
            continue
        if "." in ch_name:
            pfx, comp = ch_name.split(".", 1)
        else:
            pfx, comp = ch_name, "Y"
        rem_groups.setdefault(pfx, {})[comp] = arr

    rgba_layers: dict[str, np.ndarray] = {}
    if {"R", "G", "B", "A"}.issubset(ch_arrays):
        rgba_layers["beauty"] = np.stack(
            [ch_arrays["R"], ch_arrays["G"], ch_arrays["B"], ch_arrays["A"]], axis=-1
        )

    for pfx, comps in rem_groups.items():
        if {"R", "G", "B", "A"}.issubset(comps):
            rgba_layers[pfx] = np.stack(
                [comps["R"], comps["G"], comps["B"], comps["A"]], axis=-1
            )
        if pfx in layers:
            continue
        if {"R", "G", "B"}.issubset(comps):
            layers[pfx] = np.stack([comps["R"], comps["G"], comps["B"]], axis=-1)
        elif {"X", "Y", "Z"}.issubset(comps):
            layers[pfx] = np.stack([comps["X"], comps["Y"], comps["Z"]], axis=-1)
        else:
            first = next(iter(comps.values()))
            layers[pfx] = np.repeat(first[..., None], 3, axis=-1)

    return {
        "width": width,
        "height": height,
        "compression": compression,
        "channels": [c[0] for c in channels],
        "raw_channels": ch_arrays,
        "layers": layers,
        "rgba_layers": rgba_layers,
        "string_attrs": string_attrs,
        "attrs": attrs,
    }


def _try_read_png16_rgb(path: Path) -> np.ndarray | None:
    raw = path.read_bytes()
    if len(raw) < 33 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    width = height = bit_depth = color_type = 0
    idat_parts: list[bytes] = []
    while pos + 12 <= len(raw):
        (chunk_len,) = struct.unpack_from(">I", raw, pos)
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + chunk_len]
        pos += 12 + chunk_len
        if ctype == b"IHDR" and len(cdata) >= 13:
            width, height, bit_depth, color_type, _comp, _flt, interlace = struct.unpack_from(
                ">IIBBBBB", cdata, 0
            )
            if bit_depth != 16 or interlace != 0:
                return None
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            break
    if bit_depth != 16 or width <= 0 or height <= 0 or not idat_parts:
        return None
    ch_map = {0: 1, 2: 3, 4: 2, 6: 4}
    nch = ch_map.get(color_type)
    if nch is None:
        return None
    bpp = nch * 2
    stride = width * bpp
    inflated = zlib.decompress(b"".join(idat_parts))
    if len(inflated) < height * (1 + stride):
        return None
    recon = bytearray(height * stride)
    for y in range(height):
        flt = inflated[y * (1 + stride)]
        src_off = y * (1 + stride) + 1
        dst_off = y * stride
        row = bytearray(inflated[src_off : src_off + stride])
        if flt == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2 and y > 0:
            prev_off = (y - 1) * stride
            for i in range(stride):
                row[i] = (row[i] + recon[prev_off + i]) & 0xFF
        elif flt == 3:
            prev_off = (y - 1) * stride
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                up = recon[prev_off + i] if y > 0 else 0
                row[i] = (row[i] + ((left + up) >> 1)) & 0xFF
        elif flt == 4:
            prev_off = (y - 1) * stride
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = recon[prev_off + i] if y > 0 else 0
                c = recon[prev_off + i - bpp] if (y > 0 and i >= bpp) else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pr) & 0xFF
        recon[dst_off : dst_off + stride] = row
    u16 = np.frombuffer(recon, dtype=">u2").reshape((height, width, nch))
    f32 = u16.astype(np.float32) / 65535.0
    if nch == 1:
        return np.repeat(f32, 3, axis=-1)
    if nch == 2:
        return np.repeat(f32[..., :1], 3, axis=-1)
    return f32[..., :3]


def load_image(path: Path, layer: str = "beauty") -> tuple[np.ndarray, bool, list[str]]:
    """Return (HWC float32 array, is_hdr, available_layers)."""
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    if path.suffix.lower() == ".exr":
        exr = read_exr(path)
        layers: dict[str, np.ndarray] = exr["layers"]
        avail = list(layers.keys())
        if layer in layers:
            arr = layers[layer]
        elif layer == "beauty" and avail:
            arr = layers[avail[0]]
        else:
            raise KeyError(f"Layer '{layer}' not found in {path}. Available: {avail}")
        return arr.astype(np.float32), True, avail

    if path.suffix.lower() == ".png":
        arr16 = _try_read_png16_rgb(path)
        if arr16 is not None:
            return arr16, False, ["rgb"]

    with Image.open(path) as im:
        if im.mode.startswith("I;16"):
            arr = np.asarray(im, dtype=np.float32) / 65535.0
            if arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, axis=-1)
            return arr[..., :3], False, ["rgb"]
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return arr, False, ["rgb"]


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def tonemap_aces_approx(hdr: np.ndarray) -> np.ndarray:
    """ACES-like filmic tonemap from linear HDR to sRGB float32 [0,1]."""
    x = np.nan_to_num(hdr, nan=0.0, posinf=65504.0, neginf=0.0)
    x = np.maximum(x, 0.0)
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = (x * (a * x + b)) / (x * (c * x + d) + e)
    return linear_to_srgb(np.clip(mapped, 0.0, 1.0))


def float_to_u8(img01: np.ndarray) -> np.ndarray:
    return np.clip(np.round(img01 * 255.0), 0.0, 255.0).astype(np.uint8)


def compute_stats(arr: np.ndarray, is_hdr: bool, layer: str, avail: list[str]) -> dict[str, Any]:
    h, w, _ = arr.shape
    nan_mask = np.any(np.isnan(arr), axis=-1)
    inf_mask = np.any(np.isinf(arr), axis=-1)
    finite_mask = ~(nan_mask | inf_mask)
    neg_mask = finite_mask & np.any(arr < -1e-6, axis=-1)

    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    finite_lum = lum[finite_mask]

    if finite_lum.size > 0:
        l_min = float(np.min(finite_lum))
        l_max = float(np.max(finite_lum))
        l_mean = float(np.mean(finite_lum))
        l_med = float(np.median(finite_lum))
        l_p95 = float(np.percentile(finite_lum, 95))
        l_p99 = float(np.percentile(finite_lum, 99))
        ch_means = [float(np.mean(arr[..., c][finite_mask])) for c in range(3)]
    else:
        l_min = l_max = l_mean = l_med = l_p95 = l_p99 = 0.0
        ch_means = [0.0, 0.0, 0.0]

    clipped_pct = float(np.mean(np.all(arr >= 0.995, axis=-1)[finite_mask]) * 100.0) if (not is_hdr and finite_lum.size > 0) else 0.0

    fireflies: list[dict[str, Any]] = []
    firefly_count = 0
    if is_hdr and finite_lum.size > 0:
        thresh = max(10.0 * l_p99, 10.0)
        ff_mask = finite_mask & (lum > thresh)
        firefly_count = int(np.sum(ff_mask))
        if firefly_count > 0:
            ys, xs = np.where(ff_mask)
            vals = lum[ys, xs]
            top_idx = np.argsort(vals)[::-1][:5]
            for idx in top_idx:
                fireflies.append({"x": int(xs[idx]), "y": int(ys[idx]), "lum": round(float(vals[idx]), 4)})

    return {
        "width": int(w),
        "height": int(h),
        "is_hdr": bool(is_hdr),
        "layer": layer,
        "available_layers": avail,
        "luminance": {
            "min": round(l_min, 6),
            "max": round(l_max, 6),
            "mean": round(l_mean, 6),
            "median": round(l_med, 6),
            "p95": round(l_p95, 6),
            "p99": round(l_p99, 6),
        },
        "channel_means": [round(v, 6) for v in ch_means],
        "defects": {
            "nan_pixels": int(np.sum(nan_mask)),
            "inf_pixels": int(np.sum(inf_mask)),
            "negative_pixels": int(np.sum(neg_mask)),
            "clipped_white_pct": round(clipped_pct, 4),
            "firefly_pixels": firefly_count,
            "top_fireflies": fireflies,
        },
    }


def _false_color_heatmap(err01: np.ndarray) -> np.ndarray:
    """Map normalized scalar error [0,1] to RGB magma-inspired heatmap."""
    t = np.clip(err01, 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.55, 0.80, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [0.02, 0.02, 0.06],
            [0.36, 0.09, 0.49],
            [0.86, 0.30, 0.14],
            [0.99, 0.78, 0.16],
            [1.00, 1.00, 0.92],
        ],
        dtype=np.float32,
    )
    out = np.zeros((*t.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, stops, colors[:, c])
    return out


def _draw_labeled_tile(tile_rgb: np.ndarray, title: str, header_h: int = 24) -> Image.Image:
    h, w, _ = tile_rgb.shape
    canvas = Image.new("RGB", (w, h + header_h), (24, 24, 28))
    canvas.paste(Image.fromarray(float_to_u8(tile_rgb)), (0, header_h))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 5), title, fill=(235, 238, 245), font=font)
    return canvas


def compute_diff(ref_path: Path, test_path: Path, out_path: Path | None, gain: float) -> dict[str, Any]:
    ref, ref_hdr, _ = load_image(ref_path)
    test, test_hdr, _ = load_image(test_path)
    if ref.shape != test.shape:
        raise ValueError(f"Dimension mismatch: ref {ref.shape} vs test {test.shape}")

    h, w, _ = ref.shape
    ref_safe = np.nan_to_num(ref, nan=0.0, posinf=65504.0, neginf=0.0)
    test_safe = np.nan_to_num(test, nan=0.0, posinf=65504.0, neginf=0.0)

    diff = test_safe - ref_safe
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    rmse = math.sqrt(mse)
    mae = float(np.mean(abs_diff))
    max_abs = float(np.max(abs_diff))
    signed_mean_rgb = [round(float(np.mean(diff[..., c])), 6) for c in range(3)]
    signed_mean_lum = round(
        float(0.2126 * signed_mean_rgb[0] + 0.7152 * signed_mean_rgb[1] + 0.0722 * signed_mean_rgb[2]),
        6,
    )

    peak = float(max(1.0, np.percentile(ref_safe, 99))) if ref_hdr else 1.0
    psnr_db = 120.0 if mse <= 1e-12 else float(20.0 * math.log10(peak) - 10.0 * math.log10(mse))

    # Luminance perceptual / SSIM over 8x8 blocks
    ref_disp = tonemap_aces_approx(ref_safe) if ref_hdr else np.clip(ref_safe, 0.0, 1.0)
    test_disp = tonemap_aces_approx(test_safe) if test_hdr else np.clip(test_safe, 0.0, 1.0)

    srgb_diff = np.mean(np.abs(test_disp - ref_disp), axis=-1)
    perc_mae = float(np.mean(srgb_diff))
    perc_p95 = float(np.percentile(srgb_diff, 95))

    lum_a = 0.2126 * ref_disp[..., 0] + 0.7152 * ref_disp[..., 1] + 0.0722 * ref_disp[..., 2]
    lum_b = 0.2126 * test_disp[..., 0] + 0.7152 * test_disp[..., 1] + 0.0722 * test_disp[..., 2]
    bh, bw = h // 8, w // 8
    if bh > 0 and bw > 0:
        pa = lum_a[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(bh * bw, 64)
        pb = lum_b[: bh * 8, : bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3).reshape(bh * bw, 64)
        mu_a = np.mean(pa, axis=1)
        mu_b = np.mean(pb, axis=1)
        da = pa - mu_a[:, None]
        db = pb - mu_b[:, None]
        var_a = np.mean(da * da, axis=1)
        var_b = np.mean(db * db, axis=1)
        cov = np.mean(da * db, axis=1)
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_blocks = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / (
            (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
        )
        ssim_val = float(np.mean(ssim_blocks))
    else:
        ssim_val = 1.0

    # Worst 32x32 tile by RMSE and by signed per-channel mean bias
    worst_tile = {
        "tile_x": 0,
        "tile_y": 0,
        "pixel_x": 0,
        "pixel_y": 0,
        "tile_rmse": round(rmse, 6),
        "tile_signed_diff_rgb": signed_mean_rgb,
    }
    worst_bias_tile = {
        "tile_x": 0,
        "tile_y": 0,
        "pixel_x": 0,
        "pixel_y": 0,
        "tile_max_abs_bias": round(max(abs(v) for v in signed_mean_rgb), 6),
        "tile_signed_diff_rgb": signed_mean_rgb,
        "tile_rmse": round(rmse, 6),
    }
    th = 32
    max_t_rmse = -1.0
    max_t_bias = -1.0
    for ty in range(0, h, th):
        for tx in range(0, w, th):
            patch = diff[ty : min(ty + th, h), tx : min(tx + th, w)]
            t_rmse = float(np.sqrt(np.mean(patch * patch)))
            t_bias_rgb = [round(float(np.mean(patch[..., c])), 6) for c in range(3)]
            t_max_bias = max(abs(v) for v in t_bias_rgb)
            if t_rmse > max_t_rmse:
                max_t_rmse = t_rmse
                worst_tile = {
                    "tile_x": tx // th,
                    "tile_y": ty // th,
                    "pixel_x": tx,
                    "pixel_y": ty,
                    "tile_rmse": round(t_rmse, 6),
                    "tile_signed_diff_rgb": t_bias_rgb,
                }
            if t_max_bias > max_t_bias:
                max_t_bias = t_max_bias
                worst_bias_tile = {
                    "tile_x": tx // th,
                    "tile_y": ty // th,
                    "pixel_x": tx,
                    "pixel_y": ty,
                    "tile_max_abs_bias": round(t_max_bias, 6),
                    "tile_signed_diff_rgb": t_bias_rgb,
                    "tile_rmse": round(t_rmse, 6),
                }

    saved_out = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        err_mag = np.mean(np.abs(test_disp - ref_disp), axis=-1) * float(gain)
        heat = _false_color_heatmap(err_mag)
        p0 = _draw_labeled_tile(ref_disp, f"Reference: {ref_path.name}")
        p1 = _draw_labeled_tile(test_disp, f"Test: {test_path.name}")
        p2 = _draw_labeled_tile(heat, f"Amplified Diff (x{gain:.1f}) RMSE={rmse:.4f}")
        sheet = Image.new("RGB", (p0.width * 3, p0.height), (16, 16, 20))
        sheet.paste(p0, (0, 0))
        sheet.paste(p1, (p0.width, 0))
        sheet.paste(p2, (p0.width * 2, 0))
        sheet.save(out_path)
        saved_out = str(out_path)

    return {
        "width": int(w),
        "height": int(h),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "psnr_db": round(psnr_db, 3),
        "ssim": round(ssim_val, 6),
        "signed_mean_diff_rgb": signed_mean_rgb,
        "signed_mean_diff_lum": signed_mean_lum,
        "perceptual_srgb_mae": round(perc_mae, 6),
        "perceptual_srgb_p95": round(perc_p95, 6),
        "max_abs_diff": round(max_abs, 6),
        "worst_tile": worst_tile,
        "worst_bias_tile": worst_bias_tile,
        "heatmap_out": saved_out,
    }


def make_aov_sheet(exr_path: Path, out_path: Path) -> dict[str, Any]:
    exr = read_exr(exr_path)
    layers: dict[str, np.ndarray] = exr["layers"]
    w, h = exr["width"], exr["height"]

    panel_specs = [
        ("beauty", "Beauty (Tonemapped)"),
        ("albedo", "Albedo"),
        ("normal", "Normal (World)"),
        ("depth", "Depth (p2-p98)"),
        ("direct", "Direct Light"),
        ("indirect", "Indirect Light"),
        ("roughness", "Roughness"),
        ("diagnostics", "Diagnostics (G=ok,R=NaN/Inf,M=Neg,Y=FF)"),
    ]
    if "volume" in layers and float(np.max(np.nan_to_num(layers["volume"], nan=0.0))) > 1e-6:
        panel_specs.append(("volume", "Volume"))
        if "volumeScatter" in layers:
            panel_specs.append(("volumeScatter", "Volume Scatter"))

    tiles: list[Image.Image] = []
    included: list[str] = []

    for key, label in panel_specs:
        if key == "diagnostics":
            b = layers.get("beauty")
            if b is None and layers:
                b = next(iter(layers.values()))
            diag = np.zeros((h, w, 3), dtype=np.float32)
            if b is not None:
                nan_inf = np.any(~np.isfinite(b), axis=-1)
                neg = (~nan_inf) & np.any(b < -1e-6, axis=-1)
                lum = 0.2126 * b[..., 0] + 0.7152 * b[..., 1] + 0.0722 * b[..., 2]
                fin_lum = lum[~nan_inf]
                p99 = float(np.percentile(fin_lum, 99)) if fin_lum.size > 0 else 0.0
                ff = (~nan_inf) & (lum > max(10.0 * p99, 10.0))
                diag[...] = np.array([0.08, 0.42, 0.14], dtype=np.float32)
                diag[ff] = np.array([1.0, 0.90, 0.10], dtype=np.float32)
                diag[neg] = np.array([0.95, 0.15, 0.85], dtype=np.float32)
                diag[nan_inf] = np.array([1.0, 0.08, 0.08], dtype=np.float32)
            tiles.append(_draw_labeled_tile(diag, label))
            included.append("diagnostics")
            continue

        arr = layers.get(key)
        if arr is None:
            placeholder = np.full((h, w, 3), 0.08, dtype=np.float32)
            tiles.append(_draw_labeled_tile(placeholder, f"{label} [missing]"))
            continue

        included.append(key)
        if key in ("beauty", "direct", "indirect", "volume", "volumeScatter"):
            vis = tonemap_aces_approx(arr)
        elif key == "albedo":
            vis = linear_to_srgb(np.nan_to_num(arr, nan=0.0))
        elif key == "normal":
            vis = np.clip(np.nan_to_num(arr, nan=0.0) * 0.5 + 0.5, 0.0, 1.0)
        elif key == "depth":
            d = np.nan_to_num(arr[..., 0], nan=0.0, posinf=0.0, neginf=0.0)
            pos = d[d > 1e-5]
            if pos.size > 0:
                lo = float(np.percentile(pos, 2))
                hi = float(np.percentile(pos, 98))
                denom = max(hi - lo, 1e-5)
                norm_d = np.where(d > 1e-5, 1.0 - np.clip((d - lo) / denom, 0.0, 1.0), 0.0)
            else:
                norm_d = np.zeros_like(d)
            vis = np.repeat(norm_d[..., None], 3, axis=-1)
        else:  # roughness / scalar
            vis = np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 1.0)

        tiles.append(_draw_labeled_tile(vis, label))

    tw, th = tiles[0].size
    rows = (len(tiles) + 3) // 4
    sheet = Image.new("RGB", (tw * 4, th * rows), (16, 16, 20))
    for i, tile in enumerate(tiles):
        col = i % 4
        row = i // 4
        sheet.paste(tile, (col * tw, row * th))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return {
        "source_exr": str(exr_path),
        "out_png": str(out_path),
        "tile_width": tw,
        "tile_height": th,
        "sheet_size": [sheet.width, sheet.height],
        "available_layers": list(layers.keys()),
        "rendered_panels": included,
    }


def _render_cryptomatte_false_color(
    rgba_layers: dict[str, np.ndarray], prefix_base: str
) -> np.ndarray | None:
    first = rgba_layers.get(f"{prefix_base}00")
    if first is None:
        return None
    h, w, _ = first.shape
    out = np.zeros((h, w, 3), dtype=np.float32)
    for idx in range(3):
        arr = rgba_layers.get(f"{prefix_base}{idx:02d}")
        if arr is None:
            continue
        for id_i, cov_i in ((0, 1), (2, 3)):
            ids = np.ascontiguousarray(arr[..., id_i], dtype=np.float32)
            cov = np.clip(np.nan_to_num(arr[..., cov_i], nan=0.0), 0.0, 1.0)
            bits = ids.view(np.uint32)
            nz = (bits != 0).astype(np.float32)
            r = ((bits * np.uint32(2654435761)) >> np.uint32(24)).astype(np.float32) / 255.0
            g = ((bits * np.uint32(2246822519)) >> np.uint32(24)).astype(np.float32) / 255.0
            b = ((bits * np.uint32(3266489917)) >> np.uint32(24)).astype(np.float32) / 255.0
            col = np.stack([0.18 + 0.82 * r, 0.18 + 0.82 * g, 0.18 + 0.82 * b], axis=-1) * nz[..., None]
            out += col * cov[..., None]
    return np.clip(out, 0.0, 1.0)


def make_pass_sheet(exr_path: Path, out_path: Path) -> dict[str, Any]:
    """Render a production pass contact sheet (Beauty, LPEs, Light Groups, Alpha, Shadow Catcher, Cryptomatte)."""
    exr = read_exr(exr_path)
    layers: dict[str, np.ndarray] = exr["layers"]
    rgba_layers: dict[str, np.ndarray] = exr["rgba_layers"]
    string_attrs: dict[str, str] = exr["string_attrs"]

    tiles: list[Image.Image] = []
    included: list[str] = []

    if "beauty" in layers:
        tiles.append(_draw_labeled_tile(tonemap_aces_approx(layers["beauty"]), "Beauty"))
        included.append("beauty")

    for name in sorted(k for k in layers if k.startswith("lpe_")):
        tiles.append(_draw_labeled_tile(tonemap_aces_approx(layers[name]), name))
        included.append(name)

    for name in sorted(k for k in layers if k.startswith("lightgroup_")):
        tiles.append(_draw_labeled_tile(tonemap_aces_approx(layers[name]), name))
        included.append(name)

    if "alpha" in layers:
        vis = linear_to_srgb(np.clip(np.nan_to_num(layers["alpha"], nan=0.0), 0.0, 1.0))
        tiles.append(_draw_labeled_tile(vis, "alpha"))
        included.append("alpha")

    if "shadowCatcher" in layers:
        vis = linear_to_srgb(np.clip(np.nan_to_num(layers["shadowCatcher"], nan=0.0), 0.0, 1.0))
        tiles.append(_draw_labeled_tile(vis, "shadowCatcher"))
        included.append("shadowCatcher")

    for base, label in (("crypto_object", "crypto_object (6-rank)"), ("crypto_material", "crypto_material (6-rank)")):
        fc = _render_cryptomatte_false_color(rgba_layers, base)
        if fc is not None:
            tiles.append(_draw_labeled_tile(fc, label))
            included.append(base)

    if not tiles:
        raise ValueError(f"No beauty or production pass layers found in {exr_path}")

    cols = min(4, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    tw, th = tiles[0].size
    sheet = Image.new("RGB", (tw * cols, th * rows), (16, 16, 20))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * tw, (i // cols) * th))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return {
        "source_exr": str(exr_path),
        "out_png": str(out_path),
        "sheet_size": [sheet.width, sheet.height],
        "rendered_panels": included,
        "cryptomatte_attrs": sorted(k for k in string_attrs if k.startswith("cryptomatte/")),
    }


def crop_image(path: Path, x: int, y: int, w: int, h: int, scale: int, out_path: Path) -> dict[str, Any]:
    arr, is_hdr, _ = load_image(path)
    img_h, img_w, _ = arr.shape
    x0 = max(0, min(x, img_w - 1))
    y0 = max(0, min(y, img_h - 1))
    x1 = max(x0 + 1, min(x0 + max(1, w), img_w))
    y1 = max(y0 + 1, min(y0 + max(1, h), img_h))

    patch = arr[y0:y1, x0:x1]
    disp = tonemap_aces_approx(patch) if is_hdr else np.clip(patch, 0.0, 1.0)
    im = Image.fromarray(float_to_u8(disp))
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), resample=Image.Resampling.NEAREST)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    return {
        "source": str(path),
        "crop_box": {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0},
        "scale": scale,
        "output_size": [im.width, im.height],
        "out_png": str(out_path),
    }


def _tokenize_pbrt(text: str) -> list[str]:
    # Strip # comments outside quotes
    out_chars: list[str] = []
    in_str = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            in_str = not in_str
            out_chars.append(ch)
        elif ch == "#" and not in_str:
            while i < n and text[i] != "\n":
                i += 1
            continue
        else:
            out_chars.append(ch)
        i += 1
    cleaned = "".join(out_chars)
    token_re = re.compile(r'"[^"]*"|\[|\]|[^\s\[\]]+')
    return token_re.findall(cleaned)


def _rot_axis_angle(deg: float, ax: np.ndarray) -> np.ndarray:
    rad = math.radians(deg)
    axis = ax / max(float(np.linalg.norm(ax)), 1e-12)
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c = math.cos(rad)
    s = math.sin(rad)
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0.0],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0.0],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def check_pbrt_scene(scene_path: Path) -> dict[str, Any]:
    if not scene_path.exists():
        raise FileNotFoundError(f"PBRT file not found: {scene_path}")

    tokens = _tokenize_pbrt(scene_path.read_text(encoding="utf-8", errors="replace"))
    n = len(tokens)
    i = 0

    ctm = np.eye(4, dtype=np.float64)
    active_area_light = False
    state_stack: list[tuple[np.ndarray, bool]] = []

    lookat: dict[str, Any] | None = None
    all_points: list[np.ndarray] = []
    area_lights: list[dict[str, Any]] = []
    mesh_count = 0

    def _is_number(tok: str) -> bool:
        try:
            float(tok)
            return True
        except ValueError:
            return False

    while i < n:
        tok = tokens[i]
        if tok == "LookAt" and i + 9 < n:
            vals = [float(tokens[i + 1 + k]) for k in range(9)]
            eye = vals[0:3]
            target = vals[3:6]
            up = vals[6:9]
            fwd = np.array(target, dtype=np.float64) - np.array(eye, dtype=np.float64)
            fnorm = float(np.linalg.norm(fwd))
            lookat = {
                "eye": eye,
                "target": target,
                "up": up,
                "view_dir": [round(float(v), 5) for v in (fwd / max(fnorm, 1e-12))],
                "focus_dist": round(fnorm, 4),
            }
            i += 10
            continue
        if tok in ("AttributeBegin", "TransformBegin"):
            state_stack.append((ctm.copy(), active_area_light))
            i += 1
            continue
        if tok in ("AttributeEnd", "TransformEnd"):
            if state_stack:
                ctm, active_area_light = state_stack.pop()
            i += 1
            continue
        if tok == "Identity":
            ctm = np.eye(4, dtype=np.float64)
            i += 1
            continue
        if tok == "Translate" and i + 3 < n:
            tx, ty, tz = float(tokens[i + 1]), float(tokens[i + 2]), float(tokens[i + 3])
            m = np.eye(4, dtype=np.float64)
            m[0, 3], m[1, 3], m[2, 3] = tx, ty, tz
            ctm = ctm @ m
            i += 4
            continue
        if tok == "Scale" and i + 3 < n:
            sx, sy, sz = float(tokens[i + 1]), float(tokens[i + 2]), float(tokens[i + 3])
            m = np.diag([sx, sy, sz, 1.0])
            ctm = ctm @ m
            i += 4
            continue
        if tok == "Rotate" and i + 4 < n:
            deg = float(tokens[i + 1])
            ax = np.array([float(tokens[i + 2]), float(tokens[i + 3]), float(tokens[i + 4])], dtype=np.float64)
            ctm = ctm @ _rot_axis_angle(deg, ax)
            i += 5
            continue
        if tok in ("Transform", "ConcatTransform") and i + 1 < n and tokens[i + 1] == "[":
            j = i + 2
            vals: list[float] = []
            while j < n and tokens[j] != "]":
                vals.append(float(tokens[j]))
                j += 1
            if len(vals) == 16:
                # PBRT matrix values are column-major in the array representation
                m = np.array(vals, dtype=np.float64).reshape(4, 4).T
                ctm = m if tok == "Transform" else (ctm @ m)
            i = j + 1
            continue
        if tok == "AreaLightSource":
            active_area_light = True
            i += 2  # skip type string; parameters skipped naturally
            continue
        if tok == "Shape" and i + 1 < n:
            shape_type = tokens[i + 1].strip('"')
            j = i + 2
            params: dict[str, list[str]] = {}
            while j < n and tokens[j].startswith('"'):
                pname = tokens[j].strip('"')
                j += 1
                vals_toks: list[str] = []
                if j < n and tokens[j] == "[":
                    j += 1
                    while j < n and tokens[j] != "]":
                        vals_toks.append(tokens[j])
                        j += 1
                    if j < n and tokens[j] == "]":
                        j += 1
                elif j < n:
                    vals_toks.append(tokens[j])
                    j += 1
                params[pname] = vals_toks

            if shape_type == "trianglemesh":
                mesh_count += 1
                p_vals: list[float] = []
                idx_vals: list[int] = []
                for pk, pv in params.items():
                    key_name = pk.split()[-1]
                    if key_name == "P":
                        p_vals = [float(x) for x in pv if _is_number(x)]
                    elif key_name == "indices":
                        idx_vals = [int(float(x)) for x in pv if _is_number(x)]
                if len(p_vals) >= 9:
                    pts_local = np.array(p_vals[: (len(p_vals) // 3) * 3], dtype=np.float64).reshape(-1, 3)
                    ones = np.ones((pts_local.shape[0], 1), dtype=np.float64)
                    pts_world = (np.hstack([pts_local, ones]) @ ctm.T)[:, :3]
                    all_points.append(pts_world)

                    if active_area_light:
                        if not idx_vals:
                            idx_vals = list(range(pts_world.shape[0]))
                        n_acc = np.zeros(3, dtype=np.float64)
                        tri_cnt = len(idx_vals) // 3
                        for t in range(tri_cnt):
                            i0, i1, i2 = idx_vals[t * 3], idx_vals[t * 3 + 1], idx_vals[t * 3 + 2]
                            if max(i0, i1, i2) < pts_world.shape[0]:
                                e1 = pts_world[i1] - pts_world[i0]
                                e2 = pts_world[i2] - pts_world[i0]
                                n_acc += np.cross(e1, e2)
                        norm_len = float(np.linalg.norm(n_acc))
                        avg_n = n_acc / max(norm_len, 1e-12)
                        centroid = np.mean(pts_world, axis=0)
                        area_lights.append(
                            {
                                "light_index": len(area_lights),
                                "triangles": tri_cnt,
                                "centroid": [round(float(v), 4) for v in centroid],
                                "normal": [round(float(v), 4) for v in avg_n],
                                "degenerate": norm_len < 1e-8,
                            }
                        )
            i = j
            continue
        i += 1

    if all_points:
        stacked = np.vstack(all_points)
        bmin = np.min(stacked, axis=0)
        bmax = np.max(stacked, axis=0)
        scene_center = 0.5 * (bmin + bmax)
        aabb = {
            "min": [round(float(v), 4) for v in bmin],
            "max": [round(float(v), 4) for v in bmax],
            "center": [round(float(v), 4) for v in scene_center],
        }
    else:
        scene_center = np.zeros(3, dtype=np.float64)
        aabb = None

    warnings: list[str] = []
    cam_target = np.array(lookat["target"], dtype=np.float64) if lookat else scene_center

    for light in area_lights:
        c = np.array(light["centroid"], dtype=np.float64)
        nl = np.array(light["normal"], dtype=np.float64)
        to_center = scene_center - c
        to_target = cam_target - c
        d_center = float(np.dot(nl, to_center / max(float(np.linalg.norm(to_center)), 1e-12)))
        d_target = float(np.dot(nl, to_target / max(float(np.linalg.norm(to_target)), 1e-12)))
        light["dot_toward_scene_center"] = round(d_center, 4)
        light["dot_toward_cam_target"] = round(d_target, 4)
        if light["degenerate"]:
            warnings.append(f"Area light #{light['light_index']} has zero/degenerate face area.")
        elif d_center < -0.05 and d_target < -0.05:
            warnings.append(
                f"Area light #{light['light_index']} at {light['centroid']} has normal {light['normal']} "
                f"pointing AWAY from both scene center (dot={d_center:.3f}) and camera target (dot={d_target:.3f}); "
                "check triangle winding (e.g. [0 1 2 0 2 3] vs [0 2 1 0 3 2])."
            )

    return {
        "scene": str(scene_path),
        "mesh_count": mesh_count,
        "lookat": lookat,
        "scene_aabb": aabb,
        "area_lights": area_lights,
        "warnings": warnings,
        "ok": len(warnings) == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Render & scene inspector for Momonga.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stats = sub.add_parser("stats", help="Compute HDR/LDR stats and defect counts.")
    p_stats.add_argument("image", type=Path)
    p_stats.add_argument("--layer", default="beauty")
    p_stats.add_argument("--json", action="store_true")

    p_diff = sub.add_parser("diff", help="Compute RMSE/MAE/PSNR/SSIM and heatmap.")
    p_diff.add_argument("ref", type=Path)
    p_diff.add_argument("test", type=Path)
    p_diff.add_argument("--out", type=Path, default=None)
    p_diff.add_argument("--gain", type=float, default=4.0)
    p_diff.add_argument("--json", action="store_true")

    p_aov = sub.add_parser("aov-sheet", help="Render 4x2 AOV contact sheet from multilayer EXR.")
    p_aov.add_argument("exr", type=Path)
    p_aov.add_argument("--out", type=Path, required=True)
    p_aov.add_argument("--json", action="store_true")

    p_pass = sub.add_parser(
        "pass-sheet",
        help="Render production pass contact sheet (LPE, Light Groups, Alpha, Shadow Catcher, Cryptomatte).",
    )
    p_pass.add_argument("exr", type=Path)
    p_pass.add_argument("--out", type=Path, required=True)
    p_pass.add_argument("--json", action="store_true")

    p_crop = sub.add_parser("crop", help="Nearest-neighbor upscaled inspection crop.")
    p_crop.add_argument("image", type=Path)
    p_crop.add_argument("--x", type=int, required=True)
    p_crop.add_argument("--y", type=int, required=True)
    p_crop.add_argument("--w", type=int, required=True)
    p_crop.add_argument("--h", type=int, required=True)
    p_crop.add_argument("--scale", type=int, default=4)
    p_crop.add_argument("--out", type=Path, required=True)
    p_crop.add_argument("--json", action="store_true")

    p_pbrt = sub.add_parser("check-pbrt", help="Check LookAt and area light winding in .pbrt scene.")
    p_pbrt.add_argument("scene", type=Path)
    p_pbrt.add_argument("--json", action="store_true")

    args = parser.parse_args()
    try:
        if args.cmd == "stats":
            arr, is_hdr, avail = load_image(args.image, layer=args.layer)
            res = compute_stats(arr, is_hdr, args.layer, avail)
        elif args.cmd == "diff":
            res = compute_diff(args.ref, args.test, args.out, args.gain)
        elif args.cmd == "aov-sheet":
            res = make_aov_sheet(args.exr, args.out)
        elif args.cmd == "pass-sheet":
            res = make_pass_sheet(args.exr, args.out)
        elif args.cmd == "crop":
            res = crop_image(args.image, args.x, args.y, args.w, args.h, args.scale, args.out)
        elif args.cmd == "check-pbrt":
            res = check_pbrt_scene(args.scene)
        else:
            raise ValueError(f"Unknown subcommand: {args.cmd}")
    except Exception as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
