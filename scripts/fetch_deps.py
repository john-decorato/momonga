#!/usr/bin/env python3
"""Idempotent dependency downloader for pbrt-wavefront."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THIRD_PARTY = ROOT / "third_party"
CACHE_DIR = THIRD_PARTY / "_downloads"

IS_LINUX = sys.platform.startswith("linux")

OIDN_URL_WINDOWS = "https://github.com/RenderKit/oidn/releases/download/v2.3.3/oidn-2.3.3.x64.windows.zip"
OIDN_URL_LINUX = "https://github.com/RenderKit/oidn/releases/download/v2.3.3/oidn-2.3.3.x86_64.linux.tar.gz"
EMBREE_FALLBACK_URL_WINDOWS = (
    "https://github.com/RenderKit/embree/releases/download/v4.3.3/embree-4.3.3.x64.windows.zip"
)
EMBREE_FALLBACK_URL_LINUX = (
    "https://github.com/RenderKit/embree/releases/download/v4.3.3/embree-4.3.3.x86_64.linux.tar.gz"
)
GLFW_URL = "https://github.com/glfw/glfw/archive/refs/tags/3.4.zip"
IMGUI_URL = "https://github.com/ocornut/imgui/archive/refs/tags/v1.91.8.zip"
STB_IMAGE_URL = "https://raw.githubusercontent.com/nothings/stb/master/stb_image.h"
STB_IMAGE_WRITE_URL = "https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h"

# Pinned standalone miniz (used by SavePNG16, vdb_reader, and KTX2 ZLIB)
MINIZ_H_URL = "https://raw.githubusercontent.com/syoyo/tinyexr/v1.0.8/deps/miniz/miniz.h"
MINIZ_C_URL = "https://raw.githubusercontent.com/syoyo/tinyexr/v1.0.8/deps/miniz/miniz.c"

# Lightweight scene/mesh parsers
TINYOBJ_URL = "https://raw.githubusercontent.com/tinyobjloader/tinyobjloader/release/tiny_obj_loader.h"
CGLTF_URL = "https://raw.githubusercontent.com/jkuhlmann/cgltf/master/cgltf.h"
MINIPLY_H_URL = "https://raw.githubusercontent.com/vilya/miniply/master/miniply.h"
MINIPLY_CPP_URL = "https://raw.githubusercontent.com/vilya/miniply/master/miniply.cpp"

OPTIX_DEV_TAGS_API = "https://api.github.com/repos/NVIDIA/optix-dev/tags"
OPTIX_DEV_FALLBACK_URL = "https://github.com/NVIDIA/optix-dev/archive/refs/heads/main.zip"

# Image/texture decoders (libwebp decode-only, basis_universal transcoder + zstd)
LIBWEBP_URL = "https://github.com/webmproject/libwebp/archive/refs/tags/v1.5.0.zip"
BASISU_URL = "https://github.com/BinomialLLC/basis_universal/archive/refs/tags/v2_0_2.zip"
BASISU_FALLBACK_URL = "https://github.com/BinomialLLC/basis_universal/archive/refs/heads/master.zip"

PUGIXML_URL = "https://github.com/zeux/pugixml/archive/refs/tags/v1.16.zip"
PUGIXML_FALLBACK_URL = "https://github.com/zeux/pugixml/archive/refs/tags/v1.15.zip"
MESHOPT_URL = "https://github.com/zeux/meshoptimizer/archive/refs/tags/v1.3.zip"
MESHOPT_FALLBACK_URL = "https://github.com/zeux/meshoptimizer/archive/refs/tags/v0.22.zip"
DRACO_URL = "https://github.com/google/draco/archive/refs/tags/1.5.9.zip"
DRACO_FALLBACK_URL = "https://github.com/google/draco/archive/refs/tags/1.5.7.zip"
LIGHTUSD_URL = "https://github.com/lighttransport/LightUSD/archive/refs/tags/v1.0.0.zip"
LIGHTUSD_FALLBACK_URL = "https://github.com/lighttransport/LightUSD/archive/refs/heads/release.zip"
UFBX_URL = "https://github.com/ufbx/ufbx/archive/refs/tags/v0.23.1.zip"
UFBX_FALLBACK_URL = "https://github.com/ufbx/ufbx/archive/refs/heads/master.zip"

IMATH_URL = "https://github.com/AcademySoftwareFoundation/Imath/archive/refs/tags/v3.1.12.zip"
LIBDEFLATE_URL = "https://github.com/ebiggers/libdeflate/archive/refs/tags/v1.18.zip"
OPENEXR_URL = "https://github.com/AcademySoftwareFoundation/openexr/archive/refs/tags/v3.3.3.zip"
OCIO_URL = "https://github.com/AcademySoftwareFoundation/OpenColorIO/archive/refs/tags/v2.4.2.zip"

CBLOSC_VERSION = "v1.21.7"
CBLOSC_URL = f"https://github.com/Blosc/c-blosc/archive/refs/tags/{CBLOSC_VERSION}.zip"
CBLOSC_SHA256 = "6f4432f5b577ccdf9da27f673b9483ec75bebd6562db1306582a15ba5589ed35"

OPENVDB_VERSION = "v14.0.0"
OPENVDB_URL = (
    f"https://github.com/AcademySoftwareFoundation/openvdb/archive/refs/tags/{OPENVDB_VERSION}.zip"
)
OPENVDB_SHA256 = "d53508b64e50eabd8c01fb62310f2d55a2ef00475972a6b14e69ec0a6d6d05d1"

LIBTIFF_VERSION = "4.7.2"
LIBTIFF_URL = f"https://download.osgeo.org/libtiff/tiff-{LIBTIFF_VERSION}.zip"
LIBTIFF_SHA256 = "964f5556d97301a8ad63e792bac56b0387e3f5e65972d857fec5a059730dd24c"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        raise RuntimeError(
            f"SHA256 mismatch for {path.name}: expected {expected}, got {actual}"
        )


def download_file(
    url: str, dst: Path, force: bool = False, expected_sha256: str | None = None
) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not force and dst.exists() and dst.stat().st_size > 0:
        if expected_sha256 is None or sha256_file(dst).lower() == expected_sha256.lower():
            print(f"[cache] {dst.name}")
            return dst
        print(f"[warn] SHA256 mismatch on cached {dst.name}; re-downloading")
    print(f"[download] {url} -> {dst.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "pbrt-wavefront-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as out:
        shutil.copyfileobj(resp, out)
    if expected_sha256 is not None:
        verify_sha256(dst, expected_sha256)
    return dst


def resolve_embree_url() -> str:
    suffix = ".x86_64.linux.tar.gz" if IS_LINUX else ".x64.windows.zip"
    fallback_url = EMBREE_FALLBACK_URL_LINUX if IS_LINUX else EMBREE_FALLBACK_URL_WINDOWS
    api_url = "https://api.github.com/repos/RenderKit/embree/releases/latest"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "pbrt-wavefront-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for asset in data.get("assets", []):
            name = asset.get("name", "")
            if name.startswith("embree-4.") and name.endswith(suffix):
                return asset["browser_download_url"]
    except Exception as exc:
        print(f"[warn] GitHub API embree lookup failed ({exc}); using fallback {fallback_url}")
    return fallback_url


def resolve_optix_url() -> str:
    try:
        req = urllib.request.Request(
            OPTIX_DEV_TAGS_API, headers={"User-Agent": "pbrt-wavefront-fetch/1.0"}
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            tags = json.loads(resp.read().decode("utf-8"))
        candidates: list[tuple[tuple[int, int, int], str]] = []
        for entry in tags:
            name = entry.get("name", "")
            if not name.startswith("v"):
                continue
            parts = name[1:].split(".")
            if len(parts) != 3 or not all(p.isdigit() for p in parts):
                continue
            ver = (int(parts[0]), int(parts[1]), int(parts[2]))
            if ver <= (9, 1, 2):
                zip_url = entry.get("zipball_url") or (
                    f"https://github.com/NVIDIA/optix-dev/archive/refs/tags/{name}.zip"
                )
                candidates.append((ver, zip_url))
        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]
    except Exception as exc:
        print(
            f"[warn] GitHub API optix-dev lookup failed ({exc}); using fallback "
            f"{OPTIX_DEV_FALLBACK_URL}"
        )
    return OPTIX_DEV_FALLBACK_URL


def extract_archive(archive_path: Path, target_dir: Path, flatten_single_root: bool = True) -> None:
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"[exists] {target_dir.relative_to(ROOT)}")
        return
    tmp_dir = THIRD_PARTY / f"_tmp_{target_dir.name}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"[extract] {archive_path.name} -> {target_dir.relative_to(ROOT)}")
    lower_name = archive_path.name.lower()
    if lower_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(tmp_dir)
    elif lower_name.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            if hasattr(tarfile, "tar_filter"):
                tf.extractall(tmp_dir, filter="tar")
            else:
                tf.extractall(tmp_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name}")

    entries = list(tmp_dir.iterdir())
    if flatten_single_root and len(entries) == 1 and entries[0].is_dir():
        shutil.move(str(entries[0]), str(target_dir))
        shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        shutil.move(str(tmp_dir), str(target_dir))


def extract_zip(zip_path: Path, target_dir: Path, flatten_single_root: bool = True) -> None:
    extract_archive(zip_path, target_dir, flatten_single_root=flatten_single_root)


def extract_zip_subtree(
    zip_path: Path,
    src_prefix: str,
    target_dir: Path,
    dst_subpath: str = "",
    extra_files: tuple[tuple[str, str], ...] = (),
) -> None:
    tmp_dir = THIRD_PARTY / f"_tmp_{target_dir.name}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"[extract] {zip_path.name} ({src_prefix}) -> {target_dir.relative_to(ROOT)}")
    dst_root = tmp_dir / dst_subpath if dst_subpath else tmp_dir
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith(src_prefix):
                rel = name[len(src_prefix) :]
                if not rel or rel.endswith("/"):
                    continue
                out_path = dst_root / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, open(out_path, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
        for member, out_rel in extra_files:
            if member in zf.namelist():
                out_path = tmp_dir / out_rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src_f, open(out_path, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)

    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.move(str(tmp_dir), str(target_dir))


def find_vcvars64() -> Path | None:
    if os.name != "nt":
        return None
    vswhere_candidates: list[Path] = []
    which_vswhere = shutil.which("vswhere")
    if which_vswhere:
        vswhere_candidates.append(Path(which_vswhere))
    for env_var in ("ProgramFiles(x86)", "ProgramFiles"):
        base = os.environ.get(env_var)
        if base:
            vswhere_candidates.append(
                Path(base) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            )
    for vswhere in vswhere_candidates:
        if not vswhere.exists():
            continue
        proc = subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                inst = line.strip()
                if inst:
                    cand = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                    if cand.exists():
                        return cand

    discovered: list[Path] = []
    for env_var in ("ProgramFiles", "ProgramFiles(x86)"):
        base = os.environ.get(env_var)
        if not base:
            continue
        vs_root = Path(base) / "Microsoft Visual Studio"
        if vs_root.exists():
            discovered.extend(vs_root.glob("*/*/VC/Auxiliary/Build/vcvars64.bat"))
    if discovered:
        discovered.sort(reverse=True)
        return discovered[0]
    return None


def main() -> int:
    THIRD_PARTY.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Embree 4
    embree_dir = THIRD_PARTY / "embree"
    if not (embree_dir / "include").exists():
        embree_url = resolve_embree_url()
        embree_archive = download_file(embree_url, CACHE_DIR / Path(embree_url).name)
        extract_archive(embree_archive, embree_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/embree")

    # 2. OIDN 2.3.3
    oidn_dir = THIRD_PARTY / "oidn"
    if not (oidn_dir / "include").exists():
        oidn_url = OIDN_URL_LINUX if IS_LINUX else OIDN_URL_WINDOWS
        oidn_archive = download_file(oidn_url, CACHE_DIR / Path(oidn_url).name)
        extract_archive(oidn_archive, oidn_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/oidn")

    # 3. GLFW 3.4
    glfw_dir = THIRD_PARTY / "glfw"
    if not (glfw_dir / "CMakeLists.txt").exists():
        glfw_zip = download_file(GLFW_URL, CACHE_DIR / "glfw-3.4.zip")
        extract_zip(glfw_zip, glfw_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/glfw")

    # 4. Dear ImGui v1.91.8
    imgui_dir = THIRD_PARTY / "imgui"
    if not (imgui_dir / "imgui.h").exists():
        imgui_zip = download_file(IMGUI_URL, CACHE_DIR / "imgui-1.91.8.zip")
        extract_zip(imgui_zip, imgui_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/imgui")

    # 5. stb
    stb_dir = THIRD_PARTY / "stb"
    download_file(STB_IMAGE_URL, stb_dir / "stb_image.h")
    download_file(STB_IMAGE_WRITE_URL, stb_dir / "stb_image_write.h")

    # 6. Standalone miniz
    miniz_dir = THIRD_PARTY / "miniz"
    download_file(MINIZ_H_URL, miniz_dir / "miniz.h")
    download_file(MINIZ_C_URL, miniz_dir / "miniz.c")

    # 7. tinyobjloader, cgltf, miniply
    download_file(TINYOBJ_URL, THIRD_PARTY / "tinyobjloader" / "tiny_obj_loader.h")
    download_file(CGLTF_URL, THIRD_PARTY / "cgltf" / "cgltf.h")
    download_file(MINIPLY_H_URL, THIRD_PARTY / "miniply" / "miniply.h")
    download_file(MINIPLY_CPP_URL, THIRD_PARTY / "miniply" / "miniply.cpp")

    # 8. Header-only NVIDIA OptiX headers (NVIDIA/optix-dev)
    optix_dir = THIRD_PARTY / "optix"
    if not (optix_dir / "include" / "optix.h").exists():
        optix_url = resolve_optix_url()
        optix_zip = download_file(optix_url, CACHE_DIR / "optix-dev.zip")
        extract_zip(optix_zip, optix_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/optix")

    # 9. libwebp v1.5.0 (decode-only webpdecoder)
    webp_dir = THIRD_PARTY / "libwebp"
    if not (webp_dir / "CMakeLists.txt").exists():
        webp_zip = download_file(LIBWEBP_URL, CACHE_DIR / "libwebp-1.5.0.zip")
        extract_zip(webp_zip, webp_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/libwebp")

    # 10. basis_universal transcoder + zstd (KTX2 / BasisLZ / UASTC / Zstd)
    basisu_dir = THIRD_PARTY / "basisu"
    if not (basisu_dir / "transcoder" / "basisu_transcoder.cpp").exists():
        try:
            basisu_zip = download_file(BASISU_URL, CACHE_DIR / "basis_universal-v2_0_2.zip")
        except Exception as exc:
            print(f"[warn] basis_universal tag download failed ({exc}); using fallback")
            basisu_zip = download_file(BASISU_FALLBACK_URL, CACHE_DIR / "basis_universal.zip")
        extract_zip(basisu_zip, basisu_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/basisu")

    pugixml_dir = THIRD_PARTY / "pugixml"
    if not (pugixml_dir / "src" / "pugixml.cpp").exists():
        try:
            pugixml_zip = download_file(PUGIXML_URL, CACHE_DIR / "pugixml-v1.16.zip")
        except Exception as exc:
            print(f"[warn] pugixml v1.16 download failed ({exc}); using fallback")
            pugixml_zip = download_file(PUGIXML_FALLBACK_URL, CACHE_DIR / "pugixml-v1.15.zip")
        extract_zip(pugixml_zip, pugixml_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/pugixml")

    meshopt_dir = THIRD_PARTY / "meshoptimizer"
    if not (meshopt_dir / "src" / "vertexcodec.cpp").exists():
        try:
            meshopt_zip = download_file(MESHOPT_URL, CACHE_DIR / "meshoptimizer-v1.3.zip")
        except Exception as exc:
            print(f"[warn] meshoptimizer v1.3 download failed ({exc}); using fallback")
            meshopt_zip = download_file(MESHOPT_FALLBACK_URL, CACHE_DIR / "meshoptimizer-v0.22.zip")
        extract_zip(meshopt_zip, meshopt_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/meshoptimizer")

    draco_dir = THIRD_PARTY / "draco"
    if not (draco_dir / "CMakeLists.txt").exists():
        try:
            draco_zip = download_file(DRACO_URL, CACHE_DIR / "draco-1.5.9.zip")
        except Exception as exc:
            print(f"[warn] draco 1.5.9 download failed ({exc}); using fallback")
            draco_zip = download_file(DRACO_FALLBACK_URL, CACHE_DIR / "draco-1.5.7.zip")
        extract_zip(draco_zip, draco_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/draco")

    lightusd_dir = THIRD_PARTY / "lightusd"
    if not (lightusd_dir / "CMakeLists.txt").exists():
        try:
            lightusd_zip = download_file(LIGHTUSD_URL, CACHE_DIR / "lightusd-v1.0.0.zip")
        except Exception as exc:
            print(f"[warn] LightUSD v1.0.0 download failed ({exc}); using fallback")
            lightusd_zip = download_file(LIGHTUSD_FALLBACK_URL, CACHE_DIR / "lightusd-release.zip")
        extract_zip(lightusd_zip, lightusd_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/lightusd")

    ufbx_dir = THIRD_PARTY / "ufbx"
    if not (ufbx_dir / "ufbx.c").exists():
        try:
            ufbx_zip = download_file(UFBX_URL, CACHE_DIR / "ufbx-v0.23.1.zip")
        except Exception as exc:
            print(f"[warn] ufbx v0.23.1 download failed ({exc}); using fallback")
            ufbx_zip = download_file(UFBX_FALLBACK_URL, CACHE_DIR / "ufbx-master.zip")
        extract_zip(ufbx_zip, ufbx_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/ufbx")

    imath_dir = THIRD_PARTY / "imath"
    if not (imath_dir / "CMakeLists.txt").exists():
        imath_zip = download_file(IMATH_URL, CACHE_DIR / "Imath-v3.1.12.zip")
        extract_zip(imath_zip, imath_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/imath")

    libdeflate_dir = THIRD_PARTY / "libdeflate"
    if not (libdeflate_dir / "libdeflate.h").exists():
        deflate_zip = download_file(LIBDEFLATE_URL, CACHE_DIR / "libdeflate-v1.18.zip")
        extract_zip(deflate_zip, libdeflate_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/libdeflate")

    openexr_dir = THIRD_PARTY / "openexr"
    if not (openexr_dir / "CMakeLists.txt").exists():
        openexr_zip = download_file(OPENEXR_URL, CACHE_DIR / "openexr-v3.3.3.zip")
        extract_zip(openexr_zip, openexr_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/openexr")

    ocio_src_dir = THIRD_PARTY / "ocio_src"
    if not (ocio_src_dir / "CMakeLists.txt").exists():
        ocio_zip = download_file(OCIO_URL, CACHE_DIR / "OpenColorIO-v2.4.2.zip")
        extract_zip(ocio_zip, ocio_src_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/ocio_src")

    ocio_install_dir = THIRD_PARTY / "ocio"
    if not (ocio_install_dir / "include" / "OpenColorIO" / "OpenColorIO.h").exists():
        ocio_build_dir = THIRD_PARTY / "_build_ocio"
        if ocio_build_dir.exists():
            shutil.rmtree(ocio_build_dir, ignore_errors=True)
        cmake_configure = [
            "cmake",
            "-G",
            "Ninja",
            "-S",
            str(ocio_src_dir),
            "-B",
            str(ocio_build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
            f"-DCMAKE_INSTALL_PREFIX={ocio_install_dir}",
            "-DBUILD_SHARED_LIBS=ON",
            "-DOCIO_INSTALL_EXT_PACKAGES=ALL",
            "-DOCIO_BUILD_APPS=OFF",
            "-DOCIO_BUILD_TESTS=OFF",
            "-DOCIO_BUILD_GPU_TESTS=OFF",
            "-DOCIO_BUILD_PYTHON=OFF",
            "-DOCIO_BUILD_DOCS=OFF",
            "-DOCIO_BUILD_JAVA=OFF",
            "-DOCIO_WARNING_AS_ERROR=OFF",
        ]
        cmake_build = ["cmake", "--build", str(ocio_build_dir), "--target", "install"]
        print("[build] Building OpenColorIO v2.4.2 into third_party/ocio ...")
        ocio_env = os.environ.copy()
        ocio_env["CMAKE_POLICY_VERSION_MINIMUM"] = "3.5"
        vcvars = find_vcvars64()
        if os.name == "nt" and vcvars is not None:
            cmd = (
                f'call "{vcvars}" > nul && '
                f"{subprocess.list2cmdline(cmake_configure)} && "
                f"{subprocess.list2cmdline(cmake_build)}"
            )
            subprocess.run(cmd, shell=True, check=True, env=ocio_env)
        else:
            subprocess.run(cmake_configure, check=True, env=ocio_env)
            subprocess.run(cmake_build, check=True, env=ocio_env)
        shutil.rmtree(ocio_build_dir, ignore_errors=True)
    else:
        print("[exists] third_party/ocio")

    cblosc_dir = THIRD_PARTY / "c-blosc"
    if not (cblosc_dir / "CMakeLists.txt").exists():
        cblosc_zip = download_file(
            CBLOSC_URL,
            CACHE_DIR / f"c-blosc-{CBLOSC_VERSION}.zip",
            expected_sha256=CBLOSC_SHA256,
        )
        extract_zip(cblosc_zip, cblosc_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/c-blosc")

    nanovdb_dir = THIRD_PARTY / "nanovdb"
    if not (nanovdb_dir / "nanovdb" / "NanoVDB.h").exists():
        openvdb_zip = download_file(
            OPENVDB_URL,
            CACHE_DIR / f"openvdb-{OPENVDB_VERSION}.zip",
            expected_sha256=OPENVDB_SHA256,
        )
        root_name = f"openvdb-{OPENVDB_VERSION.lstrip('v')}"
        extract_zip_subtree(
            openvdb_zip,
            src_prefix=f"{root_name}/nanovdb/nanovdb/",
            target_dir=nanovdb_dir,
            dst_subpath="nanovdb",
            extra_files=((f"{root_name}/LICENSE", "LICENSE"),),
        )
    else:
        print("[exists] third_party/nanovdb")

    libtiff_dir = THIRD_PARTY / "libtiff"
    if not (libtiff_dir / "CMakeLists.txt").exists():
        libtiff_zip = download_file(
            LIBTIFF_URL,
            CACHE_DIR / f"tiff-{LIBTIFF_VERSION}.zip",
            expected_sha256=LIBTIFF_SHA256,
        )
        extract_zip(libtiff_zip, libtiff_dir, flatten_single_root=True)
    else:
        print("[exists] third_party/libtiff")

    print("All dependencies ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
