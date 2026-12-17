#!/usr/bin/env python3
"""Idempotent dependency downloader for pbrt-wavefront."""

from __future__ import annotations

import argparse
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

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from _toolchain import find_vcvars64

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


def _ensure_zip_dep(
    name: str,
    marker_rel: str,
    url: str,
    cache_name: str,
    *,
    fallback: tuple[str, str, str] | None = None,
    expected_sha256: str | None = None,
    use_generic_archive: bool = False,
) -> Path:
    target_dir = THIRD_PARTY / name
    if (target_dir / marker_rel).exists():
        print(f"[exists] third_party/{name}")
        return target_dir
    if fallback is not None:
        fb_label, fb_url, fb_cache = fallback
        try:
            archive = download_file(url, CACHE_DIR / cache_name, expected_sha256=expected_sha256)
        except Exception as exc:
            print(f"[warn] {fb_label} download failed ({exc}); using fallback")
            archive = download_file(fb_url, CACHE_DIR / fb_cache)
    else:
        archive = download_file(url, CACHE_DIR / cache_name, expected_sha256=expected_sha256)
    extractor = extract_archive if use_generic_archive else extract_zip
    extractor(archive, target_dir, flatten_single_root=True)
    return target_dir


def _build_ocio_if_needed(ocio_src_dir: Path) -> None:
    ocio_install_dir = THIRD_PARTY / "ocio"
    if (ocio_install_dir / "include" / "OpenColorIO" / "OpenColorIO.h").exists():
        print("[exists] third_party/ocio")
        return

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


def _ensure_nanovdb() -> None:
    nanovdb_dir = THIRD_PARTY / "nanovdb"
    if (nanovdb_dir / "nanovdb" / "NanoVDB.h").exists():
        print("[exists] third_party/nanovdb")
        return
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Idempotent dependency downloader for Momonga.")
    parser.add_argument(
        "--prune-downloads",
        action="store_true",
        help="Remove third_party/_downloads, third_party/_build_ocio, and third_party/ocio_src after setup.",
    )
    args = parser.parse_args(argv)
    THIRD_PARTY.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    embree_dir = THIRD_PARTY / "embree"
    if not (embree_dir / "include").exists():
        embree_url = resolve_embree_url()
        _ensure_zip_dep(
            "embree", "include", embree_url, Path(embree_url).name, use_generic_archive=True
        )
    else:
        print("[exists] third_party/embree")

    oidn_url = OIDN_URL_LINUX if IS_LINUX else OIDN_URL_WINDOWS
    _ensure_zip_dep("oidn", "include", oidn_url, Path(oidn_url).name, use_generic_archive=True)
    _ensure_zip_dep("glfw", "CMakeLists.txt", GLFW_URL, "glfw-3.4.zip")
    _ensure_zip_dep("imgui", "imgui.h", IMGUI_URL, "imgui-1.91.8.zip")

    single_files = (
        (STB_IMAGE_URL, THIRD_PARTY / "stb" / "stb_image.h"),
        (STB_IMAGE_WRITE_URL, THIRD_PARTY / "stb" / "stb_image_write.h"),
        (MINIZ_H_URL, THIRD_PARTY / "miniz" / "miniz.h"),
        (MINIZ_C_URL, THIRD_PARTY / "miniz" / "miniz.c"),
        (TINYOBJ_URL, THIRD_PARTY / "tinyobjloader" / "tiny_obj_loader.h"),
        (CGLTF_URL, THIRD_PARTY / "cgltf" / "cgltf.h"),
        (MINIPLY_H_URL, THIRD_PARTY / "miniply" / "miniply.h"),
        (MINIPLY_CPP_URL, THIRD_PARTY / "miniply" / "miniply.cpp"),
    )
    for url, dst in single_files:
        download_file(url, dst)

    optix_dir = THIRD_PARTY / "optix"
    if not (optix_dir / "include" / "optix.h").exists():
        _ensure_zip_dep("optix", "include/optix.h", resolve_optix_url(), "optix-dev.zip")
    else:
        print("[exists] third_party/optix")

    _ensure_zip_dep("libwebp", "CMakeLists.txt", LIBWEBP_URL, "libwebp-1.5.0.zip")
    _ensure_zip_dep(
        "basisu",
        "transcoder/basisu_transcoder.cpp",
        BASISU_URL,
        "basis_universal-v2_0_2.zip",
        fallback=("basis_universal tag", BASISU_FALLBACK_URL, "basis_universal.zip"),
    )
    _ensure_zip_dep(
        "pugixml",
        "src/pugixml.cpp",
        PUGIXML_URL,
        "pugixml-v1.16.zip",
        fallback=("pugixml v1.16", PUGIXML_FALLBACK_URL, "pugixml-v1.15.zip"),
    )
    _ensure_zip_dep(
        "meshoptimizer",
        "src/vertexcodec.cpp",
        MESHOPT_URL,
        "meshoptimizer-v1.3.zip",
        fallback=("meshoptimizer v1.3", MESHOPT_FALLBACK_URL, "meshoptimizer-v0.22.zip"),
    )
    _ensure_zip_dep(
        "draco",
        "CMakeLists.txt",
        DRACO_URL,
        "draco-1.5.9.zip",
        fallback=("draco 1.5.9", DRACO_FALLBACK_URL, "draco-1.5.7.zip"),
    )
    _ensure_zip_dep(
        "lightusd",
        "CMakeLists.txt",
        LIGHTUSD_URL,
        "lightusd-v1.0.0.zip",
        fallback=("LightUSD v1.0.0", LIGHTUSD_FALLBACK_URL, "lightusd-release.zip"),
    )
    _ensure_zip_dep(
        "ufbx",
        "ufbx.c",
        UFBX_URL,
        "ufbx-v0.23.1.zip",
        fallback=("ufbx v0.23.1", UFBX_FALLBACK_URL, "ufbx-master.zip"),
    )
    _ensure_zip_dep("imath", "CMakeLists.txt", IMATH_URL, "Imath-v3.1.12.zip")
    _ensure_zip_dep("libdeflate", "libdeflate.h", LIBDEFLATE_URL, "libdeflate-v1.18.zip")
    _ensure_zip_dep("openexr", "CMakeLists.txt", OPENEXR_URL, "openexr-v3.3.3.zip")

    ocio_install_header = THIRD_PARTY / "ocio" / "include" / "OpenColorIO" / "OpenColorIO.h"
    if ocio_install_header.exists():
        print("[exists] third_party/ocio")
    else:
        ocio_src_dir = _ensure_zip_dep("ocio_src", "CMakeLists.txt", OCIO_URL, "OpenColorIO-v2.4.2.zip")
        _build_ocio_if_needed(ocio_src_dir)

    _ensure_zip_dep(
        "c-blosc",
        "CMakeLists.txt",
        CBLOSC_URL,
        f"c-blosc-{CBLOSC_VERSION}.zip",
        expected_sha256=CBLOSC_SHA256,
    )
    _ensure_nanovdb()
    _ensure_zip_dep(
        "libtiff",
        "CMakeLists.txt",
        LIBTIFF_URL,
        f"tiff-{LIBTIFF_VERSION}.zip",
        expected_sha256=LIBTIFF_SHA256,
    )

    if args.prune_downloads:
        for temp_dir in (CACHE_DIR, THIRD_PARTY / "_build_ocio", THIRD_PARTY / "ocio_src"):
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
                print(f"[pruned] {temp_dir.relative_to(ROOT)}")

    print("All dependencies ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
