#!/usr/bin/env python3
"""Generate self-contained sample assets (.png, .hdr, .exr, .ply, .pbrt, .obj, .glb) for testing."""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "assets" / "samples"


def make_png_bytes(width: int, height: int, rgba_fn) -> bytes:
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        for x in range(width):
            r, g, b, a = rgba_fn(x, y)
            raw.extend((r, g, b, a))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), 6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def eval_studio_env(u: float, v: float) -> tuple[float, float, float]:
    phi = u * 2.0 * math.pi
    theta = v * math.pi
    sin_t = math.sin(theta)
    dx = sin_t * math.cos(phi)
    dy = math.cos(theta)
    dz = sin_t * math.sin(phi)

    # Base sky/ground gradient
    if dy >= 0.0:
        t = dy ** 0.7
        r = 0.25 * (1.0 - t) + 0.14 * t
        g = 0.30 * (1.0 - t) + 0.28 * t
        b = 0.40 * (1.0 - t) + 0.58 * t
    else:
        r, g, b = 0.04, 0.04, 0.05

    # Warm key sun/softbox lobe
    kx, ky, kz = 0.55, 0.65, 0.52
    kl = math.sqrt(kx * kx + ky * ky + kz * kz)
    dk = max(0.0, (dx * kx + dy * ky + dz * kz) / kl)
    if dk > 0.94:
        boost = ((dk - 0.94) / 0.06) ** 2 * 18.0
        r += boost * 1.0
        g += boost * 0.85
        b += boost * 0.65

    # Cool rim softbox lobe
    rx, ry, rz = -0.65, 0.48, -0.58
    rl = math.sqrt(rx * rx + ry * ry + rz * rz)
    dr = max(0.0, (dx * rx + dy * ry + dz * rz) / rl)
    if dr > 0.92:
        boost = ((dr - 0.92) / 0.08) ** 2 * 8.0
        r += boost * 0.5
        g += boost * 0.75
        b += boost * 1.0

    return r, g, b


def float_to_rgbe(r: float, g: float, b: float) -> tuple[int, int, int, int]:
    v = max(r, g, b)
    if v < 1e-32:
        return 0, 0, 0, 0
    m, e = math.frexp(v)
    scale = m * 256.0 / v
    return (
        min(255, int(r * scale)),
        min(255, int(g * scale)),
        min(255, int(b * scale)),
        e + 128,
    )


def write_hdr(path: Path, width: int, height: int) -> None:
    with open(path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {height} +X {width}\n".encode("ascii"))
        buf = bytearray()
        for y in range(height):
            v = (y + 0.5) / height
            for x in range(width):
                u = (x + 0.5) / width
                r, g, b = eval_studio_env(u, v)
                buf.extend(float_to_rgbe(r, g, b))
        f.write(bytes(buf))


def write_exr(path: Path, width: int, height: int) -> None:
    def attr(name: bytes, typ: bytes, data: bytes) -> bytes:
        return name + b"\x00" + typ + b"\x00" + struct.pack("<i", len(data)) + data

    chlist = bytearray()
    for ch in (b"B", b"G", b"R"):
        chlist.extend(ch + b"\x00" + struct.pack("<iB3Bii", 2, 0, 0, 0, 0, 1, 1))
    chlist.append(0)

    box = struct.pack("<iiii", 0, 0, width - 1, height - 1)
    header = (
        struct.pack("<II", 20000630, 2)
        + attr(b"channels", b"chlist", bytes(chlist))
        + attr(b"compression", b"compression", b"\x00")
        + attr(b"dataWindow", b"box2i", box)
        + attr(b"displayWindow", b"box2i", box)
        + attr(b"lineOrder", b"lineOrder", b"\x00")
        + attr(b"pixelAspectRatio", b"float", struct.pack("<f", 1.0))
        + attr(b"screenWindowCenter", b"v2f", struct.pack("<ff", 0.0, 0.0))
        + attr(b"screenWindowWidth", b"float", struct.pack("<f", 1.0))
        + b"\x00"
    )

    scanline_bytes = width * 3 * 4
    chunk_size = 8 + scanline_bytes
    first_offset = len(header) + height * 8

    with open(path, "wb") as f:
        f.write(header)
        for y in range(height):
            f.write(struct.pack("<Q", first_offset + y * chunk_size))
        for y in range(height):
            v = (y + 0.5) / height
            row_r, row_g, row_b = [], [], []
            for x in range(width):
                u = (x + 0.5) / width
                r, g, b = eval_studio_env(u, v)
                row_r.append(r)
                row_g.append(g)
                row_b.append(b)
            f.write(struct.pack("<ii", y, scanline_bytes))
            f.write(struct.pack(f"<{width}f", *row_b))
            f.write(struct.pack(f"<{width}f", *row_g))
            f.write(struct.pack(f"<{width}f", *row_r))


def build_unit_cube_data() -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float]], list[tuple[int, int, int]]]:
    faces = [
        ((0, 0, 1), [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)]),
        ((0, 0, -1), [(0.5, -0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, 0.5, -0.5), (0.5, 0.5, -0.5)]),
        ((1, 0, 0), [(0.5, -0.5, 0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5)]),
        ((-1, 0, 0), [(-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5), (-0.5, 0.5, -0.5)]),
        ((0, 1, 0), [(-0.5, 0.5, 0.5), (0.5, 0.5, 0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5)]),
        ((0, -1, 0), [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)]),
    ]
    uvs_q = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    pos, norm, uv, tris = [], [], [], []
    for n, quad in faces:
        base = len(pos)
        for idx, p in enumerate(quad):
            pos.append(p)
            norm.append(n)
            uv.append(uvs_q[idx])
        tris.append((base, base + 1, base + 2))
        tris.append((base, base + 2, base + 3))
    return pos, norm, uv, tris


def write_ply_cube(path: Path) -> None:
    pos, norm, uv, tris = build_unit_cube_data()
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(pos)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float u\nproperty float v\n"
        f"element face {len(tris)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    with open(path, "wb") as f:
        f.write(header)
        for p, n, t in zip(pos, norm, uv):
            f.write(struct.pack("<8f", *p, *n, *t))
        for i0, i1, i2 in tris:
            f.write(struct.pack("<B3i", 3, i0, i1, i2))


def write_pbrt_sample(path: Path) -> None:
    text = """LookAt 0 1.0 3.6  0 0.9 0  0 1 0
Camera "perspective" "float fov" [ 40 ]
Film "image" "integer xresolution" [ 800 ] "integer yresolution" [ 600 ]

WorldBegin

Texture "checker_tex" "spectrum" "imagemap" "string filename" [ "checker.png" ]

MakeNamedMaterial "white_wall" "string type" "matte" "rgb Kd" [ 0.74 0.74 0.74 ]
MakeNamedMaterial "red_wall" "string type" "matte" "rgb Kd" [ 0.65 0.06 0.06 ]
MakeNamedMaterial "green_wall" "string type" "matte" "rgb Kd" [ 0.12 0.48 0.15 ]
MakeNamedMaterial "tex_floor" "string type" "matte" "texture Kd" "checker_tex"
MakeNamedMaterial "gold_metal" "string type" "metal" "rgb eta" [ 0.18 0.42 1.37 ] "rgb k" [ 3.42 2.35 1.77 ] "float roughness" [ 0.12 ]
MakeNamedMaterial "clear_glass" "string type" "glass" "rgb Kt" [ 0.96 0.99 0.99 ] "float eta" [ 1.52 ] "float roughness" [ 0.0 ]

ObjectBegin "pedestal_cube"
    NamedMaterial "white_wall"
    Shape "plymesh" "string filename" [ "cube.ply" ]
ObjectEnd

# Floor
AttributeBegin
    NamedMaterial "tex_floor"
    Shape "trianglemesh"
        "point P" [ -1.1 0 1.1   1.1 0 1.1   1.1 0 -1.1   -1.1 0 -1.1 ]
        "float uv" [ 0 0   2 0   2 2   0 2 ]
        "integer indices" [ 0 1 2  0 2 3 ]
AttributeEnd

# Ceiling
AttributeBegin
    NamedMaterial "white_wall"
    Shape "trianglemesh"
        "point P" [ -1.1 2.0 -1.1   1.1 2.0 -1.1   1.1 2.0 1.1   -1.1 2.0 1.1 ]
        "integer indices" [ 0 1 2  0 2 3 ]
AttributeEnd

# Back wall
AttributeBegin
    NamedMaterial "white_wall"
    Shape "trianglemesh"
        "point P" [ -1.1 0 -1.1   1.1 0 -1.1   1.1 2.0 -1.1   -1.1 2.0 -1.1 ]
        "integer indices" [ 0 1 2  0 2 3 ]
AttributeEnd

# Left red wall
AttributeBegin
    NamedMaterial "red_wall"
    Shape "trianglemesh"
        "point P" [ -1.1 0 1.1   -1.1 0 -1.1   -1.1 2.0 -1.1   -1.1 2.0 1.1 ]
        "integer indices" [ 0 1 2  0 2 3 ]
AttributeEnd

# Right green wall
AttributeBegin
    NamedMaterial "green_wall"
    Shape "trianglemesh"
        "point P" [ 1.1 0 -1.1   1.1 0 1.1   1.1 2.0 1.1   1.1 2.0 -1.1 ]
        "integer indices" [ 0 1 2  0 2 3 ]
AttributeEnd

# Ceiling Area Light
AttributeBegin
    AreaLightSource "diffuse" "rgb L" [ 18 16 14 ]
    NamedMaterial "white_wall"
    Shape "trianglemesh"
        "point P" [ -0.35 1.995 -0.35   0.35 1.995 -0.35   0.35 1.995 0.35   -0.35 1.995 0.35 ]
        "integer indices" [ 0 1 2  0 2 3 ]
AttributeEnd

# Instanced PLY pedestal + gold sphere
AttributeBegin
    Translate -0.42 0.45 -0.25
    Rotate 22 0 1 0
    Scale 0.55 0.90 0.55
    ObjectInstance "pedestal_cube"
AttributeEnd

AttributeBegin
    NamedMaterial "gold_metal"
    Translate -0.42 1.16 -0.25
    Shape "sphere" "float radius" [ 0.26 ]
AttributeEnd

# Short PLY cube + glass sphere
AttributeBegin
    Translate 0.40 0.24 0.30
    Rotate -18 0 1 0
    Scale 0.58 0.48 0.58
    ObjectInstance "pedestal_cube"
AttributeEnd

AttributeBegin
    NamedMaterial "clear_glass"
    Translate 0.40 0.76 0.30
    Shape "sphere" "float radius" [ 0.28 ]
AttributeEnd

WorldEnd
"""
    path.write_text(text, encoding="utf-8")


def write_obj_showcase(obj_path: Path, mtl_path: Path) -> None:
    mtl = """newmtl floor_tex
Kd 1.0 1.0 1.0
map_Kd checker.png

newmtl copper_pbr
Kd 0.85 0.48 0.32
Pm 0.95
Pr 0.12

newmtl blue_plastic
Kd 0.14 0.38 0.80
Ks 0.55 0.55 0.55
Ns 80.0

newmtl glass_prism
Kd 0.94 0.99 0.97
Tf 0.94 0.99 0.97
Ni 1.52
d 0.1
illum 7

newmtl area_light
Kd 0.0 0.0 0.0
Ke 14.0 12.0 9.0
"""
    mtl_path.write_text(mtl, encoding="utf-8")

    pos, norm, uv, tris = build_unit_cube_data()
    lines = ["mtllib showcase.mtl"]

    # Ground quad (vertices 1..4)
    lines.append("v -2.2 0.0 2.2")
    lines.append("v 2.2 0.0 2.2")
    lines.append("v 2.2 0.0 -2.2")
    lines.append("v -2.2 0.0 -2.2")
    lines.append("vn 0.0 1.0 0.0")
    lines.append("vt 0.0 0.0")
    lines.append("vt 4.0 0.0")
    lines.append("vt 4.0 4.0")
    lines.append("vt 0.0 4.0")
    lines.append("usemtl floor_tex")
    lines.append("f 1/1/1 2/2/1 3/3/1")
    lines.append("f 1/1/1 3/3/1 4/4/1")

    v_off = 5
    n_off = 2
    t_off = 5

    def add_cube(cx: float, cy: float, cz: float, sx: float, sy: float, sz: float, mat: str) -> None:
        nonlocal v_off, n_off, t_off
        lines.append(f"usemtl {mat}")
        for p in pos:
            lines.append(f"v {cx + p[0] * sx:.5f} {cy + p[1] * sy:.5f} {cz + p[2] * sz:.5f}")
        for n in norm:
            lines.append(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}")
        for t in uv:
            lines.append(f"vt {t[0]:.5f} {t[1]:.5f}")
        for i0, i1, i2 in tris:
            a, b, c = v_off + i0, v_off + i1, v_off + i2
            na, nb, nc = n_off + i0, n_off + i1, n_off + i2
            ta, tb, tc = t_off + i0, t_off + i1, t_off + i2
            lines.append(f"f {a}/{ta}/{na} {b}/{tb}/{nb} {c}/{tc}/{nc}")
        v_off += len(pos)
        n_off += len(norm)
        t_off += len(uv)

    add_cube(-0.95, 0.55, 0.15, 0.85, 1.1, 0.85, "copper_pbr")
    add_cube(0.05, 0.45, -0.15, 0.80, 0.9, 0.80, "blue_plastic")
    add_cube(1.05, 0.55, 0.15, 0.85, 1.1, 0.85, "glass_prism")
    add_cube(-1.65, 0.70, -0.75, 0.28, 1.40, 0.28, "area_light")

    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_glb_scene(path: Path, png_bytes: bytes) -> None:
    def make_sphere_mesh(seg_u: int = 32, seg_v: int = 16, r: float = 0.6):
        pos_b, norm_b, uv_b, idx_b = bytearray(), bytearray(), bytearray(), bytearray()
        min_p = [1e9, 1e9, 1e9]
        max_p = [-1e9, -1e9, -1e9]
        for iv in range(seg_v + 1):
            v = iv / seg_v
            theta = math.pi * v
            st, ct = math.sin(theta), math.cos(theta)
            for iu in range(seg_u + 1):
                u = iu / seg_u
                phi = 2.0 * math.pi * u
                nx, ny, nz = st * math.cos(phi), ct, st * math.sin(phi)
                px, py, pz = r * nx, r * ny, r * nz
                min_p = [min(min_p[0], px), min(min_p[1], py), min(min_p[2], pz)]
                max_p = [max(max_p[0], px), max(max_p[1], py), max(max_p[2], pz)]
                pos_b.extend(struct.pack("<3f", px, py, pz))
                norm_b.extend(struct.pack("<3f", nx, ny, nz))
                uv_b.extend(struct.pack("<2f", u, v))
        stride = seg_u + 1
        for iv in range(seg_v):
            for iu in range(seg_u):
                a = iv * stride + iu
                b = a + 1
                c = a + stride
                d = c + 1
                if iv > 0:
                    idx_b.extend(struct.pack("<3H", a, d, b))
                if iv < seg_v - 1:
                    idx_b.extend(struct.pack("<3H", a, c, d))
        return bytes(pos_b), bytes(norm_b), bytes(uv_b), bytes(idx_b), (seg_v + 1) * (seg_u + 1), len(idx_b) // 2, min_p, max_p

    # Ground plane
    gp_pos = struct.pack("<12f", -3.0, 0.0, 3.0, 3.0, 0.0, 3.0, 3.0, 0.0, -3.0, -3.0, 0.0, -3.0)
    gp_norm = struct.pack("<12f", 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0)
    gp_uv = struct.pack("<8f", 0.0, 0.0, 3.0, 0.0, 3.0, 3.0, 0.0, 3.0)
    gp_idx = struct.pack("<6H", 0, 1, 2, 0, 2, 3)

    sp_pos, sp_norm, sp_uv, sp_idx, sp_vcnt, sp_icnt, sp_min, sp_max = make_sphere_mesh()

    bin_buf = bytearray()
    views = []

    def append_view(data: bytes, target: int | None = None) -> int:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(data)
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        views.append(bv)
        return len(views) - 1

    bv_gp_pos = append_view(gp_pos, 34962)
    bv_gp_norm = append_view(gp_norm, 34962)
    bv_gp_uv = append_view(gp_uv, 34962)
    bv_gp_idx = append_view(gp_idx, 34963)

    bv_sp_pos = append_view(sp_pos, 34962)
    bv_sp_norm = append_view(sp_norm, 34962)
    bv_sp_uv = append_view(sp_uv, 34962)
    bv_sp_idx = append_view(sp_idx, 34963)

    bv_png = append_view(png_bytes)
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "pbrt-wavefront-gen"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3, 4]}],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": bv_gp_pos, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-3.0, 0.0, -3.0], "max": [3.0, 0.0, 3.0]},
            {"bufferView": bv_gp_norm, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": bv_gp_uv, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": bv_gp_idx, "componentType": 5123, "count": 6, "type": "SCALAR"},
            {"bufferView": bv_sp_pos, "componentType": 5126, "count": sp_vcnt, "type": "VEC3", "min": sp_min, "max": sp_max},
            {"bufferView": bv_sp_norm, "componentType": 5126, "count": sp_vcnt, "type": "VEC3"},
            {"bufferView": bv_sp_uv, "componentType": 5126, "count": sp_vcnt, "type": "VEC2"},
            {"bufferView": bv_sp_idx, "componentType": 5123, "count": sp_icnt, "type": "SCALAR"},
        ],
        "images": [{"bufferView": bv_png, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [
            {"name": "floor", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.4}},
            {"name": "gold", "pbrMetallicRoughness": {"baseColorFactor": [0.95, 0.72, 0.28, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.14}},
            {"name": "ceramic", "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.22, 0.18, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.18}},
            {"name": "glass", "pbrMetallicRoughness": {"baseColorFactor": [0.94, 0.99, 0.98, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.02}, "extensions": {"KHR_materials_transmission": {"transmissionFactor": 1.0}, "KHR_materials_ior": {"ior": 1.52}}},
        ],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]},
            {"primitives": [{"attributes": {"POSITION": 4, "NORMAL": 5, "TEXCOORD_0": 6}, "indices": 7, "material": 1}]},
            {"primitives": [{"attributes": {"POSITION": 4, "NORMAL": 5, "TEXCOORD_0": 6}, "indices": 7, "material": 2}]},
            {"primitives": [{"attributes": {"POSITION": 4, "NORMAL": 5, "TEXCOORD_0": 6}, "indices": 7, "material": 3}]},
        ],
        "cameras": [{"type": "perspective", "perspective": {"yfov": math.radians(40.0), "znear": 0.05}}],
        "nodes": [
            {"mesh": 0},
            {"mesh": 1, "translation": [-1.4, 0.6, 0.0]},
            {"mesh": 2, "translation": [0.0, 0.6, -0.35]},
            {"mesh": 3, "translation": [1.4, 0.6, 0.1]},
            {"camera": 0, "translation": [0.0, 1.7, 4.4], "rotation": [-0.14, 0.0, 0.0, 0.99015]},
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_buf), 0x004E4942))
        f.write(bytes(bin_buf))


def main() -> int:
    SAMPLES.mkdir(parents=True, exist_ok=True)

    def checker_px(x: int, y: int) -> tuple[int, int, int, int]:
        cx = (x // 32) & 1
        cy = (y // 32) & 1
        if cx ^ cy:
            return 225, 225, 230, 255
        return 55, 70, 95, 255

    png_bytes = make_png_bytes(256, 256, checker_px)
    (SAMPLES / "checker.png").write_bytes(png_bytes)
    write_hdr(SAMPLES / "studio.hdr", 256, 128)
    write_exr(SAMPLES / "studio.exr", 256, 128)
    write_ply_cube(SAMPLES / "cube.ply")
    write_pbrt_sample(SAMPLES / "cornell_sample.pbrt")
    write_obj_showcase(SAMPLES / "showcase.obj", SAMPLES / "showcase.mtl")
    write_glb_scene(SAMPLES / "pbr_scene.glb", png_bytes)

    print(f"Generated sample assets in {SAMPLES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
