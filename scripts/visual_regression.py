#!/usr/bin/env python3
"""Declarative visual, backend-parity, and performance regression matrix runner for Momonga.

Subcommands:
  list      List parity pairs and golden scenes defined in tests/regression_matrix.json.
  parity    Render A-vs-B parity pairs, validate stats/NaN/all-black/bias/diff thresholds,
            and emit a combined contact sheet + JSON report.
  baseline  Capture versioned golden renders, stats, git metadata, and optional 3-trial
            Mrays/s benchmarks into a baseline directory.
  compare   Render current binary against a captured baseline, rank worst-regressed scenes,
            emit a combined contact sheet + JSON report, and gate on visual + perf thresholds.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import _toolchain


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "tests" / "regression_matrix.json"
DEFAULT_MAIN_CPP = REPO_ROOT / "src" / "main.cpp"
DEFAULT_BUILTIN_SCENES_HPP = REPO_ROOT / "src" / "scene" / "builtin_scenes.hpp"
RENDER_INSPECTOR = REPO_ROOT / "scripts" / "tools" / "render_inspector.py"
GPU_PROFILER = REPO_ROOT / "scripts" / "tools" / "gpu_profiler.py"
DEFAULT_REGRESSION_DIR = REPO_ROOT / "build" / "regression"
DEFAULT_PARITY_OUT = DEFAULT_REGRESSION_DIR / "parity"
DEFAULT_BASELINES_DIR = DEFAULT_REGRESSION_DIR / "baselines"
DEFAULT_COMPARE_OUT = DEFAULT_REGRESSION_DIR / "compare"
DEFAULT_EXE = _toolchain.default_momonga_exe(REPO_ROOT)

NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")

RESERVED_CASE_FLAGS = frozenset(
    {
        "-h",
        "--help",
        "--headless",
        "--benchmark",
        "--scene",
        "--file",
        "--width",
        "--height",
        "--spp",
        "--output",
        "--exr",
    }
)

TELEMETRY_RE = re.compile(
    r"^\[(?P<scene>[^\]]+)\]\s+GPU=(?P<gpu>.+?)\s+\|\s+Backend=(?P<backend>\S+)\s+\|\s+"
    r"(?P<width>\d+)x(?P<height>\d+)\s+@\s+(?P<spp>\d+)\s+spp\s+\|\s+"
    r"Accel:\s+(?P<nodes>\d+)\s+nodes,\s+(?P<tris>\d+)\s+tris,\s+depth\s+(?P<depth>\d+)\s+"
    r"\(build\s+(?P<build_ms>[0-9.]+)\s+ms\)\s+\|\s+"
    r"Lights:\s+(?P<lights>\d+)\s+\(\+(?P<punctual>\d+)\s+punctual\)\s+\|\s+"
    r"Tex:\s+(?P<textures>\d+)\s+\((?P<tex_mb>[0-9.]+)\s+MB\)\s+\|\s+"
    r"Env:\s+(?P<env>\S+)\s+\|\s+"
    r"Rays:\s+(?P<rays>\d+)\s+in\s+(?P<gpu_ms>[0-9.]+)\s+ms\s+\((?P<mrays>[0-9.]+)\s+Mrays/s\)\s+\|\s+"
    r"Denoise:\s+(?P<denoiser>.+?)\s*\((?P<denoise_ms>[0-9.]+)\s+ms\)\s+->\s+(?P<output>.+)$"
)


class ManifestValidationError(ValueError):
    """Raised when a regression matrix manifest fails schema or flag validation."""


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_path(path_like: str | Path, base: Path = REPO_ROOT) -> Path:
    p = Path(path_like)
    return p if p.is_absolute() else (base / p)


def _display_path(path: Path, base: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def get_git_metadata(root: Path = REPO_ROOT) -> dict[str, Any]:
    """Capture current git commit SHA, branch, and working-tree dirty state."""
    meta: dict[str, Any] = {"sha": None, "short_sha": None, "branch": None, "dirty": None}

    def _run_git(git_args: list[str]) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *git_args],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except OSError:
            pass
        return None

    meta["sha"] = _run_git(["rev-parse", "HEAD"])
    meta["short_sha"] = _run_git(["rev-parse", "--short", "HEAD"])
    meta["branch"] = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    status = _run_git(["status", "--porcelain"])
    if status is not None:
        meta["dirty"] = bool(status)
    return meta


def parse_momonga_telemetry(stdout: str) -> dict[str, Any]:
    """Parse Momonga headless render summary telemetry line from stdout."""
    for raw_line in stdout.splitlines():
        m = TELEMETRY_RE.match(raw_line.strip())
        if not m:
            continue
        d = m.groupdict()
        return {
            "scene": d["scene"],
            "gpu": d["gpu"].strip(),
            "backend": d["backend"].strip(),
            "width": int(d["width"]),
            "height": int(d["height"]),
            "spp": int(d["spp"]),
            "accel_nodes": int(d["nodes"]),
            "accel_tris": int(d["tris"]),
            "accel_depth": int(d["depth"]),
            "accel_build_ms": float(d["build_ms"]),
            "lights": int(d["lights"]),
            "punctual_lights": int(d["punctual"]),
            "textures": int(d["textures"]),
            "tex_mb": float(d["tex_mb"]),
            "env": d["env"],
            "rays": int(d["rays"]),
            "gpu_ms": float(d["gpu_ms"]),
            "mrays_per_sec": float(d["mrays"]),
            "denoiser": d["denoiser"].strip(),
            "denoise_ms": float(d["denoise_ms"]),
            "output": d["output"].strip(),
        }
    return {}


def extract_cli_flags_from_main_cpp(main_cpp_path: Path = DEFAULT_MAIN_CPP) -> dict[str, str]:
    """Parse GetCliFlagTable() in src/main.cpp into {flag_name: arg_spec}."""
    text = main_cpp_path.read_text(encoding="utf-8")
    start = text.find("GetCliFlagTable()")
    if start < 0:
        raise ValueError(f"GetCliFlagTable() not found in {main_cpp_path}")
    end = text.find("return kSpecs;", start)
    if end < 0:
        raise ValueError(f"return kSpecs; not found after GetCliFlagTable() in {main_cpp_path}")
    table = text[start:end]

    entries: list[str] = []
    specs_pos = table.find("kSpecs")
    if specs_pos < 0:
        raise ValueError(f"kSpecs not found in {main_cpp_path}")
    i = table.find("{", specs_pos) + 1
    n = len(table)

    while i < n:
        idx = table.find("{S::", i)
        if idx < 0:
            break
        depth = 0
        in_str = False
        j = idx
        while j < n:
            ch = table[j]
            if ch == '"' and (j == 0 or table[j - 1] != "\\"):
                in_str = not in_str
            elif not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        entries.append(table[idx : j + 1])
                        i = j + 1
                        break
            j += 1
        else:
            break

    flags: dict[str, str] = {}
    entry_re = re.compile(r'\{S::k[A-Za-z]+,\s*"(--?[a-z0-9-]+)",\s*"([^"]*)"')
    alias_re = re.compile(r',\s*"(--?[a-z0-9-]+)"(?:\s*,\s*"[^"]*")?\s*\}$')
    for entry in entries:
        m = entry_re.match(entry)
        if not m:
            continue
        name, arg_spec = m.group(1), m.group(2)
        flags[name] = arg_spec
        m_alias = alias_re.search(entry)
        if m_alias:
            alias = m_alias.group(1)
            if alias != name:
                flags[alias] = arg_spec
    if not flags:
        raise ValueError(f"No CLI flags extracted from {main_cpp_path}")
    return flags


def extract_builtin_scenes_from_header(
    header_path: Path = DEFAULT_BUILTIN_SCENES_HPP,
) -> set[str]:
    """Parse kBuiltinSceneDescriptors in src/scene/builtin_scenes.hpp into valid scene names."""
    text = header_path.read_text(encoding="utf-8")
    start = text.find("kBuiltinSceneDescriptors")
    if start < 0:
        raise ValueError(f"kBuiltinSceneDescriptors not found in {header_path}")
    end = text.find("}};", start)
    if end < 0:
        raise ValueError(f"Unterminated kBuiltinSceneDescriptors in {header_path}")
    block = text[start:end]

    names: set[str] = set()
    row_re = re.compile(
        r'\{BuiltinSceneId::\w+,\s*"([^"]+)",\s*"[^"]*",\s*\{([^}]*)\}\s*\}'
    )
    for m in row_re.finditer(block):
        names.add(m.group(1).lower())
        for alias in re.findall(r'"([^"]+)"', m.group(2)):
            if alias:
                names.add(alias.lower())
    return names


def validate_cli_arg_list(
    args: list[str],
    valid_flags: dict[str, str],
    *,
    context: str,
    allow_reserved: bool = False,
) -> list[str]:
    """Validate CLI flag names, arity, and reserved-flag rules against src/main.cpp."""
    errors: list[str] = []
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if not isinstance(tok, str) or not tok:
            errors.append(f"{context}[{i}]: expected non-empty string token")
            i += 1
            continue
        if not tok.startswith("-"):
            errors.append(f"{context}[{i}]: unexpected positional argument '{tok}'")
            i += 1
            continue
        if tok not in valid_flags:
            errors.append(f"{context}[{i}]: unknown momonga CLI flag '{tok}'")
            i += 1
            continue
        if not allow_reserved and tok in RESERVED_CASE_FLAGS:
            errors.append(
                f"{context}[{i}]: flag '{tok}' is runner-managed and must not appear in case args"
            )
        arg_spec = valid_flags[tok]
        if arg_spec == "":
            i += 1
            continue
        if arg_spec.startswith("["):
            if i + 1 < n and args[i + 1] in ("0", "1"):
                i += 2
            else:
                i += 1
            continue
        # Required value
        if i + 1 >= n:
            errors.append(f"{context}[{i}]: flag '{tok}' requires value {arg_spec}")
            break
        val = args[i + 1]
        if val in valid_flags and not NUMBER_RE.match(val):
            errors.append(
                f"{context}[{i}]: flag '{tok}' missing value {arg_spec} (got flag '{val}')"
            )
            i += 1
            continue
        i += 2
    return errors


def _validate_thresholds(
    thresholds: Any,
    *,
    context: str,
    require_max_abs_bias: bool,
    require_allow_nan: bool,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(thresholds, dict):
        return [f"{context}.thresholds must be an object"]

    for req_key in ("max_rmse", "min_psnr", "min_ssim"):
        if req_key not in thresholds:
            errors.append(f"{context}.thresholds missing required key '{req_key}'")
        elif not _is_number(thresholds[req_key]):
            errors.append(f"{context}.thresholds.{req_key} must be a finite number")

    if "max_rmse" in thresholds and _is_number(thresholds["max_rmse"]):
        if float(thresholds["max_rmse"]) < 0.0:
            errors.append(f"{context}.thresholds.max_rmse must be >= 0")

    if "min_ssim" in thresholds and _is_number(thresholds["min_ssim"]):
        ssim_v = float(thresholds["min_ssim"])
        if ssim_v < -1.0 or ssim_v > 1.0:
            errors.append(f"{context}.thresholds.min_ssim must be in [-1, 1]")

    if "max_abs_mean_bias" in thresholds:
        if not _is_number(thresholds["max_abs_mean_bias"]) or float(thresholds["max_abs_mean_bias"]) < 0.0:
            errors.append(f"{context}.thresholds.max_abs_mean_bias must be a number >= 0")
    elif require_max_abs_bias:
        errors.append(f"{context}.thresholds missing required key 'max_abs_mean_bias'")

    if "allow_nan" in thresholds:
        if not isinstance(thresholds["allow_nan"], bool):
            errors.append(f"{context}.thresholds.allow_nan must be a boolean")
    elif require_allow_nan:
        errors.append(f"{context}.thresholds missing required key 'allow_nan'")

    if "allow_black" in thresholds and not isinstance(thresholds["allow_black"], bool):
        errors.append(f"{context}.thresholds.allow_black must be a boolean")

    return errors


def _validate_common_case(entry: Any, *, context: str, seen_names: set[str]) -> list[str]:
    errors: list[str] = []
    if not isinstance(entry, dict):
        return [f"{context}: entry must be an object"]

    name = entry.get("name")
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        errors.append(f"{context}.name must be a non-empty identifier matching [A-Za-z0-9._-]+")
    elif name in seen_names:
        errors.append(f"{context}.name duplicate case '{name}'")
    else:
        seen_names.add(name)

    has_scene = "scene" in entry and entry["scene"] is not None
    has_file = "file" in entry and entry["file"] is not None
    if has_scene == has_file:
        errors.append(f"{context}: must specify exactly one of 'scene' or 'file'")
    elif has_scene and (not isinstance(entry["scene"], str) or not entry["scene"].strip()):
        errors.append(f"{context}.scene must be a non-empty string")
    elif has_file and (not isinstance(entry["file"], str) or not entry["file"].strip()):
        errors.append(f"{context}.file must be a non-empty string")

    for dim_key in ("width", "height", "spp"):
        val = entry.get(dim_key)
        if not _is_int(val) or val <= 0:
            errors.append(f"{context}.{dim_key} must be a positive integer")

    if "heatmap_gain" in entry:
        if not _is_number(entry["heatmap_gain"]) or float(entry["heatmap_gain"]) <= 0.0:
            errors.append(f"{context}.heatmap_gain must be a positive number")

    return errors


def validate_manifest_schema(manifest: Any) -> list[str]:
    """Validate structure, types, and value ranges of a regression matrix manifest."""
    if not isinstance(manifest, dict):
        return ["Manifest root must be a JSON object"]

    errors: list[str] = []
    if manifest.get("schema_version") != 1:
        errors.append("Manifest 'schema_version' must be 1")

    defaults = manifest.get("defaults", {})
    if not isinstance(defaults, dict):
        errors.append("Manifest 'defaults' must be an object if provided")
    else:
        if "heatmap_gain" in defaults and (
            not _is_number(defaults["heatmap_gain"]) or float(defaults["heatmap_gain"]) <= 0.0
        ):
            errors.append("defaults.heatmap_gain must be a positive number")
        if "all_black_max_luminance" in defaults and (
            not _is_number(defaults["all_black_max_luminance"])
            or float(defaults["all_black_max_luminance"]) < 0.0
        ):
            errors.append("defaults.all_black_max_luminance must be a number >= 0")
        if "bench_trials" in defaults and (
            not _is_int(defaults["bench_trials"]) or defaults["bench_trials"] < 1
        ):
            errors.append("defaults.bench_trials must be an integer >= 1")
        if "max_perf_regression_pct" in defaults and (
            not _is_number(defaults["max_perf_regression_pct"])
            or float(defaults["max_perf_regression_pct"]) < 0.0
        ):
            errors.append("defaults.max_perf_regression_pct must be a number >= 0")

    parity_pairs = manifest.get("parity_pairs")
    if not isinstance(parity_pairs, list):
        errors.append("Manifest 'parity_pairs' must be a list")
    else:
        seen_parity: set[str] = set()
        for idx, pair in enumerate(parity_pairs):
            ctx = f"parity_pairs[{idx}]"
            if isinstance(pair, dict) and isinstance(pair.get("name"), str):
                ctx = f"parity_pairs[{pair['name']}]"
            errors.extend(_validate_common_case(pair, context=ctx, seen_names=seen_parity))
            if not isinstance(pair, dict):
                continue
            for arg_key in ("a_args", "b_args"):
                arg_val = pair.get(arg_key)
                if not isinstance(arg_val, list) or not all(
                    isinstance(t, str) and t for t in arg_val
                ):
                    errors.append(f"{ctx}.{arg_key} must be a list of non-empty strings")
            errors.extend(
                _validate_thresholds(
                    pair.get("thresholds"),
                    context=ctx,
                    require_max_abs_bias=True,
                    require_allow_nan=True,
                )
            )

    golden_scenes = manifest.get("golden_scenes")
    if not isinstance(golden_scenes, list):
        errors.append("Manifest 'golden_scenes' must be a list")
    else:
        seen_golden: set[str] = set()
        for idx, scene_entry in enumerate(golden_scenes):
            ctx = f"golden_scenes[{idx}]"
            if isinstance(scene_entry, dict) and isinstance(scene_entry.get("name"), str):
                ctx = f"golden_scenes[{scene_entry['name']}]"
            errors.extend(_validate_common_case(scene_entry, context=ctx, seen_names=seen_golden))
            if not isinstance(scene_entry, dict):
                continue
            extra = scene_entry.get("extra_args", [])
            if not isinstance(extra, list) or not all(isinstance(t, str) and t for t in extra):
                errors.append(f"{ctx}.extra_args must be a list of non-empty strings")
            errors.extend(
                _validate_thresholds(
                    scene_entry.get("thresholds"),
                    context=ctx,
                    require_max_abs_bias=False,
                    require_allow_nan=False,
                )
            )
            if "bench_trials" in scene_entry and (
                not _is_int(scene_entry["bench_trials"]) or scene_entry["bench_trials"] < 1
            ):
                errors.append(f"{ctx}.bench_trials must be an integer >= 1")
            if "max_perf_regression_pct" in scene_entry and (
                not _is_number(scene_entry["max_perf_regression_pct"])
                or float(scene_entry["max_perf_regression_pct"]) < 0.0
            ):
                errors.append(f"{ctx}.max_perf_regression_pct must be a number >= 0")

    return errors


def validate_manifest_flags(
    manifest: dict[str, Any],
    *,
    main_cpp_path: Path = DEFAULT_MAIN_CPP,
    builtin_scenes_hpp: Path = DEFAULT_BUILTIN_SCENES_HPP,
) -> list[str]:
    """Validate all manifest CLI flags against src/main.cpp and builtin scenes against builtin_scenes.hpp."""
    valid_flags = extract_cli_flags_from_main_cpp(main_cpp_path)
    valid_scenes = (
        extract_builtin_scenes_from_header(builtin_scenes_hpp)
        if builtin_scenes_hpp.exists()
        else set()
    )
    errors: list[str] = []

    for pair in manifest.get("parity_pairs", []):
        name = pair.get("name", "<unnamed>")
        if "scene" in pair and valid_scenes and pair["scene"].lower() not in valid_scenes:
            errors.append(
                f"parity_pairs[{name}].scene '{pair['scene']}' not in builtin scenes {sorted(valid_scenes)}"
            )
        errors.extend(
            validate_cli_arg_list(
                pair.get("a_args", []), valid_flags, context=f"parity_pairs[{name}].a_args"
            )
        )
        errors.extend(
            validate_cli_arg_list(
                pair.get("b_args", []), valid_flags, context=f"parity_pairs[{name}].b_args"
            )
        )

    for entry in manifest.get("golden_scenes", []):
        name = entry.get("name", "<unnamed>")
        if "scene" in entry and valid_scenes and entry["scene"].lower() not in valid_scenes:
            errors.append(
                f"golden_scenes[{name}].scene '{entry['scene']}' not in builtin scenes {sorted(valid_scenes)}"
            )
        errors.extend(
            validate_cli_arg_list(
                entry.get("extra_args", []), valid_flags, context=f"golden_scenes[{name}].extra_args"
            )
        )

    return errors


def load_manifest(
    path: Path = DEFAULT_MANIFEST,
    *,
    validate_flags: bool = False,
    main_cpp_path: Path = DEFAULT_MAIN_CPP,
    builtin_scenes_hpp: Path = DEFAULT_BUILTIN_SCENES_HPP,
) -> dict[str, Any]:
    """Load and validate a regression matrix manifest JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Regression manifest not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ManifestValidationError(f"Invalid JSON in {path}: {exc}") from exc

    errors = validate_manifest_schema(data)
    if validate_flags and not errors:
        errors.extend(
            validate_manifest_flags(
                data, main_cpp_path=main_cpp_path, builtin_scenes_hpp=builtin_scenes_hpp
            )
        )
    if errors:
        raise ManifestValidationError(
            f"Manifest validation failed for {path}:\n  - " + "\n  - ".join(errors)
        )
    return data


def select_cases(entries: list[dict[str, Any]], requested: list[str] | None) -> list[dict[str, Any]]:
    """Filter manifest entries by requested case names (supports repeatable and comma-separated)."""
    if not requested:
        return list(entries)

    wanted: list[str] = []
    for raw in requested:
        for item in raw.split(","):
            s = item.strip()
            if s and s not in wanted:
                wanted.append(s)

    by_name = {e["name"]: e for e in entries}
    unknown = [w for w in wanted if w not in by_name]
    if unknown:
        raise ValueError(
            f"Unknown case(s): {unknown}. Available: {[e['name'] for e in entries]}"
        )
    return [by_name[w] for w in wanted]


def build_render_command(
    exe: Path,
    entry: dict[str, Any],
    extra_args: list[str],
    out_png: Path,
    *,
    out_exr: Path | None = None,
    spp_override: int | None = None,
) -> list[str]:
    """Build exact momonga.exe headless render command for a manifest entry."""
    spp = int(spp_override) if spp_override is not None else int(entry["spp"])
    if spp <= 0:
        raise ValueError(f"spp must be positive, got {spp}")

    cmd = [str(exe), "--headless"]
    if entry.get("file"):
        cmd.extend(["--file", str(entry["file"])])
    else:
        cmd.extend(["--scene", str(entry["scene"])])
    cmd.extend(
        [
            "--width",
            str(int(entry["width"])),
            "--height",
            str(int(entry["height"])),
            "--spp",
            str(spp),
            "--output",
            str(out_png),
        ]
    )
    if out_exr is not None:
        cmd.extend(["--exr", str(out_exr)])
    cmd.extend(list(extra_args))
    return cmd


def build_inspector_stats_command(
    image_path: Path,
    *,
    layer: str | None = None,
    python_exe: str = sys.executable,
) -> list[str]:
    cmd = [python_exe, str(RENDER_INSPECTOR), "stats", str(image_path)]
    if layer is not None:
        cmd.extend(["--layer", layer])
    cmd.append("--json")
    return cmd


def build_inspector_diff_command(
    ref_path: Path,
    test_path: Path,
    *,
    heatmap_out: Path | None = None,
    gain: float = 4.0,
    python_exe: str = sys.executable,
) -> list[str]:
    cmd = [python_exe, str(RENDER_INSPECTOR), "diff", str(ref_path), str(test_path)]
    if heatmap_out is not None:
        cmd.extend(["--out", str(heatmap_out)])
    cmd.extend(["--gain", str(gain), "--json"])
    return cmd


def _split_denoise_from_extra(extra_args: list[str]) -> tuple[int, list[str]]:
    """Extract --denoise <0|1> for gpu_profiler.py bench, returning (denoise_val, remaining_args)."""
    denoise = 0
    saw_denoise = False
    remaining: list[str] = []
    i = 0
    n = len(extra_args)
    while i < n:
        if extra_args[i] == "--denoise" and i + 1 < n:
            try:
                denoise = int(extra_args[i + 1])
                saw_denoise = True
                i += 2
                continue
            except ValueError:
                pass
        remaining.append(extra_args[i])
        i += 1
    if not saw_denoise:
        denoise = 1
    return denoise, remaining


def build_profiler_bench_command(
    exe: Path,
    entry: dict[str, Any],
    trials: int,
    *,
    save_baseline: Path | None = None,
    compare_baseline: Path | None = None,
    max_regression_pct: float | None = None,
    out_json: Path | None = None,
    spp_override: int | None = None,
    python_exe: str = sys.executable,
) -> list[str]:
    """Build exact scripts/tools/gpu_profiler.py bench command for a golden scene."""
    spp = int(spp_override) if spp_override is not None else int(entry["spp"])
    denoise, remaining = _split_denoise_from_extra(list(entry.get("extra_args", [])))

    cmd = [
        python_exe,
        str(GPU_PROFILER),
        "bench",
        "--exe",
        str(exe),
    ]
    if entry.get("file"):
        cmd.extend(["--file", str(entry["file"])])
    else:
        cmd.extend(["--scene", str(entry["scene"])])
    cmd.extend(
        [
            "--width",
            str(int(entry["width"])),
            "--height",
            str(int(entry["height"])),
            "--spp",
            str(spp),
            "--denoise",
            str(denoise),
            "--trials",
            str(max(1, int(trials))),
        ]
    )
    if remaining:
        # Use --extra=<str> so argparse does not mistake leading '--flag' for an option.
        extra_str = " ".join(shlex.quote(tok) for tok in remaining)
        cmd.append(f"--extra={extra_str}")
    if save_baseline is not None:
        cmd.extend(["--save-baseline", str(save_baseline)])
    if compare_baseline is not None:
        cmd.extend(["--compare", str(compare_baseline)])
    if max_regression_pct is not None:
        cmd.extend(["--max-regression-pct", str(max_regression_pct)])
    if out_json is not None:
        cmd.extend(["--out", str(out_json)])
    cmd.append("--json")
    return cmd


def _run_json_subprocess(cmd: list[str], cwd: Path = REPO_ROOT) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout.strip()
    if out:
        try:
            payload = json.loads(out)
            if isinstance(payload, dict):
                return proc.returncode, payload
            return proc.returncode, {"data": payload}
        except json.JSONDecodeError:
            pass
    return proc.returncode, {
        "error": (proc.stderr or proc.stdout or f"Command exited {proc.returncode}").strip(),
        "raw_stdout": proc.stdout,
        "raw_stderr": proc.stderr,
    }


def _run_momonga_render(cmd: list[str], cwd: Path = REPO_ROOT) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "command": cmd,
        "exit_code": proc.returncode,
        "wall_ms": wall_ms,
        "telemetry": parse_momonga_telemetry(proc.stdout),
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def evaluate_render_stats(
    stats: dict[str, Any] | None,
    *,
    label: str,
    allow_nan: bool = False,
    allow_black: bool = False,
    all_black_max_lum: float = 1e-6,
) -> list[str]:
    """Validate single-render stats for NaN/Inf defects and degenerate all-black output."""
    if not isinstance(stats, dict) or "error" in stats:
        err = stats.get("error") if isinstance(stats, dict) else "missing stats"
        return [f"{label}: stats failed ({err})"]

    failures: list[str] = []
    defects = stats.get("defects")
    lum = stats.get("luminance")
    if not isinstance(defects, dict) or not isinstance(lum, dict):
        return [f"{label}: malformed stats payload (missing defects or luminance)"]

    nan_px = int(defects.get("nan_pixels", 0))
    inf_px = int(defects.get("inf_pixels", 0))
    if not allow_nan:
        if nan_px > 0:
            failures.append(f"{label}: detected {nan_px} NaN pixel(s)")
        if inf_px > 0:
            failures.append(f"{label}: detected {inf_px} Inf pixel(s)")

    max_lum = lum.get("max")
    if not _is_number(max_lum):
        failures.append(f"{label}: non-finite max luminance ({max_lum})")
    elif not allow_black and float(max_lum) <= all_black_max_lum:
        failures.append(
            f"{label}: degenerate all-black render (max luminance {float(max_lum):.6g} <= {all_black_max_lum:.6g})"
        )
    return failures


def evaluate_diff_thresholds(
    diff: dict[str, Any] | None,
    thresholds: dict[str, Any],
    *,
    stats_a: dict[str, Any] | None = None,
    stats_b: dict[str, Any] | None = None,
    exr_stats_a: dict[str, Any] | None = None,
    exr_stats_b: dict[str, Any] | None = None,
    label_a: str = "A",
    label_b: str = "B",
    all_black_max_lum: float = 1e-6,
) -> dict[str, Any]:
    """Evaluate visual diff metrics, signed mean bias, NaN/Inf, and all-black gates."""
    failures: list[str] = []
    allow_nan = bool(thresholds.get("allow_nan", False))
    allow_black = bool(thresholds.get("allow_black", False))

    if stats_a is not None:
        failures.extend(
            evaluate_render_stats(
                stats_a,
                label=label_a,
                allow_nan=allow_nan,
                allow_black=allow_black,
                all_black_max_lum=all_black_max_lum,
            )
        )
    if stats_b is not None:
        failures.extend(
            evaluate_render_stats(
                stats_b,
                label=label_b,
                allow_nan=allow_nan,
                allow_black=allow_black,
                all_black_max_lum=all_black_max_lum,
            )
        )
    if exr_stats_a is not None:
        failures.extend(
            evaluate_render_stats(
                exr_stats_a,
                label=f"{label_a} (EXR)",
                allow_nan=allow_nan,
                allow_black=allow_black,
                all_black_max_lum=all_black_max_lum,
            )
        )
    if exr_stats_b is not None:
        failures.extend(
            evaluate_render_stats(
                exr_stats_b,
                label=f"{label_b} (EXR)",
                allow_nan=allow_nan,
                allow_black=allow_black,
                all_black_max_lum=all_black_max_lum,
            )
        )

    metrics: dict[str, Any] = {
        "rmse": None,
        "mae": None,
        "psnr_db": None,
        "ssim": None,
        "signed_mean_diff_rgb": None,
        "signed_mean_diff_lum": None,
        "max_abs_mean_bias": None,
        "max_abs_diff": None,
    }

    if not isinstance(diff, dict) or "error" in diff:
        err = diff.get("error") if isinstance(diff, dict) else "missing diff"
        failures.append(f"diff failed ({err})")
        return {"passed": False, "failures": failures, "metrics": metrics}

    rmse = diff.get("rmse")
    psnr_db = diff.get("psnr_db")
    ssim = diff.get("ssim")
    signed_rgb = diff.get("signed_mean_diff_rgb")
    signed_lum = diff.get("signed_mean_diff_lum")

    max_abs_bias: float | None = None
    if isinstance(signed_rgb, list) and len(signed_rgb) == 3 and all(_is_number(v) for v in signed_rgb):
        max_abs_bias = round(max(abs(float(v)) for v in signed_rgb), 6)

    metrics.update(
        {
            "rmse": float(rmse) if _is_number(rmse) else None,
            "mae": float(diff["mae"]) if _is_number(diff.get("mae")) else None,
            "psnr_db": float(psnr_db) if _is_number(psnr_db) else None,
            "ssim": float(ssim) if _is_number(ssim) else None,
            "signed_mean_diff_rgb": signed_rgb,
            "signed_mean_diff_lum": float(signed_lum) if _is_number(signed_lum) else None,
            "max_abs_mean_bias": max_abs_bias,
            "max_abs_diff": float(diff["max_abs_diff"]) if _is_number(diff.get("max_abs_diff")) else None,
        }
    )

    if not _is_number(rmse):
        failures.append(f"non-finite RMSE ({rmse})")
    elif "max_rmse" in thresholds and float(rmse) > float(thresholds["max_rmse"]):
        failures.append(
            f"RMSE {float(rmse):.6f} > max_rmse {float(thresholds['max_rmse']):.6f}"
        )

    if not _is_number(psnr_db):
        failures.append(f"non-finite PSNR ({psnr_db})")
    elif "min_psnr" in thresholds and float(psnr_db) < float(thresholds["min_psnr"]):
        failures.append(
            f"PSNR {float(psnr_db):.3f} dB < min_psnr {float(thresholds['min_psnr']):.3f} dB"
        )

    if not _is_number(ssim):
        failures.append(f"non-finite SSIM ({ssim})")
    elif "min_ssim" in thresholds and float(ssim) < float(thresholds["min_ssim"]):
        failures.append(
            f"SSIM {float(ssim):.6f} < min_ssim {float(thresholds['min_ssim']):.6f}"
        )

    if "max_abs_mean_bias" in thresholds:
        limit = float(thresholds["max_abs_mean_bias"])
        if max_abs_bias is None:
            failures.append("missing or invalid signed_mean_diff_rgb for bias gate")
        elif max_abs_bias > limit:
            failures.append(
                f"max |signed mean bias| {max_abs_bias:.6f} > max_abs_mean_bias {limit:.6f} "
                f"(rgb={signed_rgb})"
            )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "metrics": metrics,
    }


def evaluate_perf_regression(
    baseline_bench: dict[str, Any] | None,
    current_bench: dict[str, Any] | None,
    max_regression_pct: float,
) -> dict[str, Any]:
    """Evaluate 3-trial Mrays/s throughput delta against a regression threshold."""
    failures: list[str] = []
    if not isinstance(baseline_bench, dict) or not baseline_bench.get("parsed"):
        return {
            "passed": False,
            "failures": ["baseline benchmark missing or unparsed"],
            "baseline_mrays_per_sec": None,
            "current_mrays_per_sec": None,
            "mrays_delta_pct": None,
            "baseline_gpu_ms": None,
            "current_gpu_ms": None,
            "gpu_ms_delta_pct": None,
            "max_regression_pct": float(max_regression_pct),
        }
    if not isinstance(current_bench, dict) or not current_bench.get("parsed"):
        err = current_bench.get("error") if isinstance(current_bench, dict) else "missing"
        return {
            "passed": False,
            "failures": [f"current benchmark missing or unparsed ({err})"],
            "baseline_mrays_per_sec": baseline_bench.get("mrays_per_sec"),
            "current_mrays_per_sec": None,
            "mrays_delta_pct": None,
            "baseline_gpu_ms": baseline_bench.get("gpu_ms"),
            "current_gpu_ms": None,
            "gpu_ms_delta_pct": None,
            "max_regression_pct": float(max_regression_pct),
        }

    b_mrays = float(baseline_bench.get("mrays_per_sec", 0.0))
    c_mrays = float(current_bench.get("mrays_per_sec", 0.0))
    b_ms = float(baseline_bench.get("gpu_ms", 0.0))
    c_ms = float(current_bench.get("gpu_ms", 0.0))

    if b_mrays <= 0.0 or c_mrays <= 0.0:
        failures.append(f"invalid Mrays/s values (baseline={b_mrays}, current={c_mrays})")
        mr_delta = 0.0
    else:
        mr_delta = round(((c_mrays - b_mrays) / b_mrays) * 100.0, 2)

    ms_delta = round(((c_ms - b_ms) / b_ms) * 100.0, 2) if b_ms > 0.0 else 0.0

    if mr_delta < -float(max_regression_pct):
        failures.append(
            f"throughput regressed {mr_delta:+.2f}% ({b_mrays:.2f} -> {c_mrays:.2f} Mrays/s, "
            f"limit -{float(max_regression_pct):.2f}%)"
        )
    elif current_bench.get("regression_failed") and not failures:
        failures.append("gpu_profiler reported performance regression failure")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "baseline_mrays_per_sec": b_mrays,
        "current_mrays_per_sec": c_mrays,
        "mrays_delta_pct": mr_delta,
        "baseline_gpu_ms": b_ms,
        "current_gpu_ms": c_ms,
        "gpu_ms_delta_pct": ms_delta,
        "max_regression_pct": float(max_regression_pct),
    }


def _regression_severity(result: dict[str, Any]) -> float:
    """Compute a normalized severity score where higher means worse regression."""
    thresholds = result.get("thresholds") or {}
    metrics = result.get("metrics") or {}
    score = 0.0

    rmse = metrics.get("rmse")
    max_rmse = thresholds.get("max_rmse")
    if _is_number(rmse) and _is_number(max_rmse):
        score = max(score, float(rmse) / max(float(max_rmse), 1e-6))

    ssim = metrics.get("ssim")
    min_ssim = thresholds.get("min_ssim")
    if _is_number(ssim) and _is_number(min_ssim):
        denom = max(1.0 - float(min_ssim), 1e-6)
        score = max(score, (1.0 - float(ssim)) / denom)

    bias = metrics.get("max_abs_mean_bias")
    max_bias = thresholds.get("max_abs_mean_bias")
    if _is_number(bias) and _is_number(max_bias):
        score = max(score, float(bias) / max(float(max_bias), 1e-6))

    perf = result.get("perf")
    if isinstance(perf, dict):
        delta = perf.get("mrays_delta_pct")
        limit = perf.get("max_regression_pct")
        if _is_number(delta) and float(delta) < 0.0 and _is_number(limit) and float(limit) > 0.0:
            score = max(score, (-float(delta)) / float(limit))

    if not result.get("passed") and score < 1.0:
        score = 1.0 + score
    return round(score, 6)


def rank_compare_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank compare results from worst-regressed to best."""
    scored: list[tuple[tuple[Any, ...], dict[str, Any], float]] = []
    for res in results:
        sev = _regression_severity(res)
        metrics = res.get("metrics") or {}
        rmse_val = float(metrics["rmse"]) if _is_number(metrics.get("rmse")) else float("inf")
        perf = res.get("perf") if isinstance(res.get("perf"), dict) else {}
        mr_delta = perf.get("mrays_delta_pct")
        perf_drop = -float(mr_delta) if _is_number(mr_delta) else 0.0
        key = (
            0 if not res.get("passed") else 1,
            -sev,
            -rmse_val,
            -perf_drop,
            str(res.get("name", "")),
        )
        scored.append((key, res, sev))

    scored.sort(key=lambda item: item[0])
    ranking: list[dict[str, Any]] = []
    for idx, (_key, res, sev) in enumerate(scored, start=1):
        metrics = res.get("metrics") or {}
        perf = res.get("perf") if isinstance(res.get("perf"), dict) else None
        ranking.append(
            {
                "rank": idx,
                "name": res["name"],
                "passed": bool(res["passed"]),
                "severity": sev,
                "rmse": metrics.get("rmse"),
                "psnr_db": metrics.get("psnr_db"),
                "ssim": metrics.get("ssim"),
                "max_abs_mean_bias": metrics.get("max_abs_mean_bias"),
                "mrays_delta_pct": perf.get("mrays_delta_pct") if perf else None,
                "failures": list(res.get("failures", [])),
            }
        )
    return ranking


def _load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _fit_image_to_width(im: Image.Image, target_w: int) -> Image.Image:
    if im.width == target_w or im.width <= 0:
        return im
    scale = target_w / float(im.width)
    target_h = max(1, int(round(im.height * scale)))
    return im.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)


def build_diff_contact_sheet(
    rows: list[dict[str, Any]],
    out_path: Path,
    *,
    title: str,
    max_row_width: int = 1200,
) -> dict[str, Any]:
    """Assemble a combined vertical contact sheet summarizing parity or compare diffs."""
    font = ImageFont.load_default()
    banner_h = 34
    row_hdr_h = 26
    pad = 8

    prepared: list[tuple[dict[str, Any], Image.Image]] = []
    natural_widths: list[int] = []
    for row in rows:
        img: Image.Image | None = None
        hmap = row.get("heatmap_path")
        if hmap is not None and Path(hmap).exists():
            img = _load_rgb_image(Path(hmap))
        else:
            ref_p = row.get("ref_path")
            test_p = row.get("test_path")
            imgs = [
                _load_rgb_image(Path(p))
                for p in (ref_p, test_p)
                if p is not None and Path(p).exists()
            ]
            if imgs:
                w_sum = sum(i.width for i in imgs)
                h_max = max(i.height for i in imgs)
                strip = Image.new("RGB", (w_sum, h_max), (16, 16, 20))
                x_off = 0
                for im_part in imgs:
                    strip.paste(im_part, (x_off, 0))
                    x_off += im_part.width
                img = strip
        if img is None:
            img = Image.new("RGB", (768, 96), (36, 20, 24))
            d_ph = ImageDraw.Draw(img)
            d_ph.text((12, 40), f"No image rendered for {row.get('name', '?')}", fill=(240, 180, 180), font=font)
        prepared.append((row, img))
        natural_widths.append(img.width)

    target_w = min(max_row_width, max(natural_widths, default=768))
    target_w = max(480, target_w)

    fitted: list[tuple[dict[str, Any], Image.Image]] = [
        (row, _fit_image_to_width(img, target_w)) for row, img in prepared
    ]

    total_h = banner_h + pad
    for _row, img in fitted:
        total_h += row_hdr_h + img.height + pad
    if not fitted:
        total_h += 48

    canvas_w = target_w + 2 * pad
    sheet = Image.new("RGB", (canvas_w, total_h), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)

    passed_cnt = sum(1 for r, _ in fitted if r.get("passed"))
    failed_cnt = len(fitted) - passed_cnt
    top_bg = (22, 46, 30) if failed_cnt == 0 else (64, 22, 26)
    draw.rectangle([0, 0, canvas_w - 1, banner_h - 1], fill=top_bg)
    draw.text(
        (pad, 10),
        f"{title}  |  Passed: {passed_cnt}/{len(fitted)}  Failed: {failed_cnt}",
        fill=(240, 244, 248),
        font=font,
    )

    y = banner_h + pad
    for row, img in fitted:
        ok = bool(row.get("passed"))
        hdr_bg = (26, 56, 36) if ok else (84, 26, 30)
        hdr_fg = (225, 250, 232) if ok else (255, 225, 225)
        draw.rectangle([pad, y, pad + target_w - 1, y + row_hdr_h - 1], fill=hdr_bg)
        label = str(row.get("summary_line") or row.get("name", ""))
        draw.text((pad + 8, y + 7), label, fill=hdr_fg, font=font)
        y += row_hdr_h
        sheet.paste(img, (pad, y))
        y += img.height + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return {
        "out_png": str(out_path),
        "width": sheet.width,
        "height": sheet.height,
        "row_count": len(fitted),
    }


def build_baseline_contact_sheet(
    rows: list[dict[str, Any]],
    out_path: Path,
    *,
    title: str,
    tile_width: int = 360,
    cols: int = 3,
) -> dict[str, Any]:
    """Assemble a grid contact sheet summarizing captured golden baseline renders."""
    font = ImageFont.load_default()
    banner_h = 34
    hdr_h = 26
    pad = 8

    tiles: list[Image.Image] = []
    for row in rows:
        img_p = row.get("image_path")
        if img_p is not None and Path(img_p).exists():
            img = _fit_image_to_width(_load_rgb_image(Path(img_p)), tile_width)
        else:
            img = Image.new("RGB", (tile_width, 200), (36, 20, 24))
        ok = bool(row.get("passed", True))
        tile = Image.new("RGB", (tile_width, hdr_h + img.height), (22, 24, 28))
        d = ImageDraw.Draw(tile)
        d.rectangle([0, 0, tile_width - 1, hdr_h - 1], fill=(26, 52, 36) if ok else (84, 26, 30))
        d.text((6, 7), str(row.get("summary_line") or row.get("name", "")), fill=(238, 242, 248), font=font)
        tile.paste(img, (0, hdr_h))
        tiles.append(tile)

    if not tiles:
        sheet = Image.new("RGB", (480, banner_h + 48), (16, 16, 20))
        draw = ImageDraw.Draw(sheet)
        draw.text((pad, 10), f"{title} (0 scenes)", fill=(240, 244, 248), font=font)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path)
        return {"out_png": str(out_path), "width": sheet.width, "height": sheet.height, "tile_count": 0}

    eff_cols = max(1, min(cols, len(tiles)))
    n_rows = (len(tiles) + eff_cols - 1) // eff_cols
    row_heights: list[int] = []
    for r in range(n_rows):
        chunk = tiles[r * eff_cols : (r + 1) * eff_cols]
        row_heights.append(max(t.height for t in chunk))

    canvas_w = pad + eff_cols * (tile_width + pad)
    canvas_h = banner_h + pad + sum(h + pad for h in row_heights)
    sheet = Image.new("RGB", (canvas_w, canvas_h), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)
    passed_cnt = sum(1 for r in rows if r.get("passed", True))
    draw.rectangle(
        [0, 0, canvas_w - 1, banner_h - 1],
        fill=(22, 46, 30) if passed_cnt == len(rows) else (64, 22, 26),
    )
    draw.text(
        (pad, 10),
        f"{title}  |  Captured: {passed_cnt}/{len(rows)}",
        fill=(240, 244, 248),
        font=font,
    )

    y = banner_h + pad
    for r in range(n_rows):
        for c in range(eff_cols):
            idx = r * eff_cols + c
            if idx >= len(tiles):
                break
            x = pad + c * (tile_width + pad)
            sheet.paste(tiles[idx], (x, y))
        y += row_heights[r] + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return {
        "out_png": str(out_path),
        "width": sheet.width,
        "height": sheet.height,
        "tile_count": len(tiles),
    }


def _fmt_metric(val: Any, fmt: str) -> str:
    if not _is_number(val):
        return "n/a"
    return format(float(val), fmt)


def cmd_list(args: argparse.Namespace) -> int:
    manifest_path = _resolve_path(args.manifest)
    manifest = load_manifest(manifest_path, validate_flags=bool(args.validate_flags))

    parity = manifest.get("parity_pairs", [])
    golden = manifest.get("golden_scenes", [])
    kind = args.kind

    payload: dict[str, Any] = {
        "manifest": _display_path(manifest_path),
        "schema_version": manifest["schema_version"],
        "defaults": manifest.get("defaults", {}),
    }
    if kind in ("all", "parity"):
        payload["parity_pairs"] = parity
    if kind in ("all", "golden"):
        payload["golden_scenes"] = golden

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Manifest: {_display_path(manifest_path)} (schema v{manifest['schema_version']})")
    if kind in ("all", "parity"):
        print(f"\nParity Pairs ({len(parity)}):")
        for p in parity:
            src = f"--file {p['file']}" if p.get("file") else f"--scene {p['scene']}"
            th = p["thresholds"]
            print(
                f"  - {p['name']:28s} {src:22s} {p['width']}x{p['height']} @ {p['spp']:3d} spp  "
                f"rmse<={th['max_rmse']} psnr>={th['min_psnr']} ssim>={th['min_ssim']} "
                f"|bias|<={th['max_abs_mean_bias']}"
            )
    if kind in ("all", "golden"):
        print(f"\nGolden Scenes ({len(golden)}):")
        for g in golden:
            src = f"--file {g['file']}" if g.get("file") else f"--scene {g['scene']}"
            th = g["thresholds"]
            bt = g.get("bench_trials", manifest.get("defaults", {}).get("bench_trials", 3))
            mr = g.get(
                "max_perf_regression_pct",
                manifest.get("defaults", {}).get("max_perf_regression_pct", 8.0),
            )
            print(
                f"  - {g['name']:28s} {src:22s} {g['width']}x{g['height']} @ {g['spp']:3d} spp  "
                f"rmse<={th['max_rmse']} psnr>={th['min_psnr']} ssim>={th['min_ssim']}  "
                f"bench={bt}x (-{mr}%)"
            )
    return 0


def cmd_parity(args: argparse.Namespace) -> int:
    manifest_path = _resolve_path(args.manifest)
    manifest = load_manifest(manifest_path, validate_flags=False)
    defaults = manifest.get("defaults", {})
    default_gain = float(defaults.get("heatmap_gain", 4.0))
    all_black_lum = float(defaults.get("all_black_max_luminance", 1e-6))

    pairs = select_cases(manifest.get("parity_pairs", []), args.case)
    out_dir = _resolve_path(args.out_dir)
    exe = _resolve_path(args.exe)
    use_exr = not bool(args.no_exr)

    if args.dry_run:
        plan: list[dict[str, Any]] = []
        for p in pairs:
            name = p["name"]
            gain = float(args.gain) if args.gain is not None else float(p.get("heatmap_gain", default_gain))
            a_png = out_dir / "renders" / f"{name}_a.png"
            b_png = out_dir / "renders" / f"{name}_b.png"
            a_exr = (out_dir / "renders" / f"{name}_a.exr") if use_exr else None
            b_exr = (out_dir / "renders" / f"{name}_b.exr") if use_exr else None
            hmap = out_dir / "diffs" / f"{name}_diff.png"
            plan.append(
                {
                    "name": name,
                    "a_label": p.get("a_label", "A"),
                    "b_label": p.get("b_label", "B"),
                    "render_a_cmd": build_render_command(
                        exe, p, p["a_args"], a_png, out_exr=a_exr, spp_override=args.spp_override
                    ),
                    "render_b_cmd": build_render_command(
                        exe, p, p["b_args"], b_png, out_exr=b_exr, spp_override=args.spp_override
                    ),
                    "stats_a_cmd": build_inspector_stats_command(a_png),
                    "stats_b_cmd": build_inspector_stats_command(b_png),
                    "stats_a_exr_cmd": build_inspector_stats_command(a_exr, layer="beauty") if a_exr else None,
                    "stats_b_exr_cmd": build_inspector_stats_command(b_exr, layer="beauty") if b_exr else None,
                    "diff_cmd": build_inspector_diff_command(a_png, b_png, heatmap_out=hmap, gain=gain),
                    "thresholds": p["thresholds"],
                }
            )
        dry_payload = {
            "mode": "parity",
            "dry_run": True,
            "manifest": _display_path(manifest_path),
            "exe": str(exe),
            "out_dir": _display_path(out_dir),
            "contact_sheet": _display_path(out_dir / "parity_contact_sheet.png"),
            "report_json": _display_path(out_dir / "parity_report.json"),
            "case_count": len(plan),
            "cases": plan,
        }
        if args.json:
            print(json.dumps(dry_payload, indent=2))
        else:
            print(f"[DRY-RUN] parity ({len(plan)} pair(s)) -> {_display_path(out_dir)}")
            for item in plan:
                print(f"  * {item['name']} ({item['a_label']} vs {item['b_label']})")
                print(f"      A: {' '.join(item['render_a_cmd'])}")
                print(f"      B: {' '.join(item['render_b_cmd'])}")
                print(f"      diff: {' '.join(item['diff_cmd'])}")
        return 0

    if not exe.exists():
        err_obj = {"ok": False, "error": f"Renderer binary not found: {exe}"}
        if args.json:
            print(json.dumps(err_obj, indent=2))
        else:
            print(f"Error: {err_obj['error']}", file=sys.stderr)
        return 1

    (out_dir / "renders").mkdir(parents=True, exist_ok=True)
    (out_dir / "diffs").mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    sheet_rows: list[dict[str, Any]] = []

    for p in pairs:
        name = p["name"]
        a_label = p.get("a_label", "A")
        b_label = p.get("b_label", "B")
        gain = float(args.gain) if args.gain is not None else float(p.get("heatmap_gain", default_gain))
        a_png = out_dir / "renders" / f"{name}_a.png"
        b_png = out_dir / "renders" / f"{name}_b.png"
        a_exr = (out_dir / "renders" / f"{name}_a.exr") if use_exr else None
        b_exr = (out_dir / "renders" / f"{name}_b.exr") if use_exr else None
        hmap = out_dir / "diffs" / f"{name}_diff.png"

        cmd_a = build_render_command(
            exe, p, p["a_args"], a_png, out_exr=a_exr, spp_override=args.spp_override
        )
        cmd_b = build_render_command(
            exe, p, p["b_args"], b_png, out_exr=b_exr, spp_override=args.spp_override
        )

        run_a = _run_momonga_render(cmd_a)
        run_b = _run_momonga_render(cmd_b)

        failures: list[str] = []
        if run_a["exit_code"] != 0:
            failures.append(f"{a_label} render failed (exit {run_a['exit_code']}): {run_a['stderr'][:300]}")
        elif not a_png.exists():
            failures.append(f"{a_label} did not produce PNG output: {a_png}")

        if run_b["exit_code"] != 0:
            failures.append(f"{b_label} render failed (exit {run_b['exit_code']}): {run_b['stderr'][:300]}")
        elif not b_png.exists():
            failures.append(f"{b_label} did not produce PNG output: {b_png}")

        stats_a = stats_b = exr_stats_a = exr_stats_b = diff_res = None
        eval_res: dict[str, Any] = {"passed": False, "failures": [], "metrics": {}}

        if not failures:
            rc_sa, stats_a = _run_json_subprocess(build_inspector_stats_command(a_png))
            if rc_sa != 0 and "error" not in stats_a:
                stats_a["error"] = f"exit {rc_sa}"
            rc_sb, stats_b = _run_json_subprocess(build_inspector_stats_command(b_png))
            if rc_sb != 0 and "error" not in stats_b:
                stats_b["error"] = f"exit {rc_sb}"

            if a_exr is not None and a_exr.exists():
                rc_ea, exr_stats_a = _run_json_subprocess(
                    build_inspector_stats_command(a_exr, layer="beauty")
                )
                if rc_ea != 0 and "error" not in exr_stats_a:
                    exr_stats_a["error"] = f"exit {rc_ea}"
            if b_exr is not None and b_exr.exists():
                rc_eb, exr_stats_b = _run_json_subprocess(
                    build_inspector_stats_command(b_exr, layer="beauty")
                )
                if rc_eb != 0 and "error" not in exr_stats_b:
                    exr_stats_b["error"] = f"exit {rc_eb}"

            rc_d, diff_res = _run_json_subprocess(
                build_inspector_diff_command(a_png, b_png, heatmap_out=hmap, gain=gain)
            )
            if rc_d != 0 and "error" not in diff_res:
                diff_res["error"] = f"exit {rc_d}"

            eval_res = evaluate_diff_thresholds(
                diff_res,
                p["thresholds"],
                stats_a=stats_a,
                stats_b=stats_b,
                exr_stats_a=exr_stats_a,
                exr_stats_b=exr_stats_b,
                label_a=a_label,
                label_b=b_label,
                all_black_max_lum=all_black_lum,
            )
            failures.extend(eval_res["failures"])

        passed = len(failures) == 0
        metrics = eval_res.get("metrics", {})
        th = p["thresholds"]
        status_tag = "PASS" if passed else "FAIL"
        summary_line = (
            f"[{status_tag}] {name} ({a_label} vs {b_label}) | "
            f"RMSE={_fmt_metric(metrics.get('rmse'), '.5f')}(<={th['max_rmse']}) "
            f"PSNR={_fmt_metric(metrics.get('psnr_db'), '.2f')}dB(>={th['min_psnr']}) "
            f"SSIM={_fmt_metric(metrics.get('ssim'), '.5f')}(>={th['min_ssim']}) "
            f"|Bias|={_fmt_metric(metrics.get('max_abs_mean_bias'), '.5f')}(<={th['max_abs_mean_bias']})"
        )
        sheet_rows.append(
            {
                "name": name,
                "passed": passed,
                "heatmap_path": hmap if hmap.exists() else None,
                "ref_path": a_png if a_png.exists() else None,
                "test_path": b_png if b_png.exists() else None,
                "summary_line": summary_line,
            }
        )
        results.append(
            {
                "name": name,
                "passed": passed,
                "a_label": a_label,
                "b_label": b_label,
                "spp": int(args.spp_override) if args.spp_override is not None else int(p["spp"]),
                "thresholds": th,
                "metrics": metrics,
                "failures": failures,
                "artifacts": {
                    "a_png": _display_path(a_png),
                    "b_png": _display_path(b_png),
                    "a_exr": _display_path(a_exr) if a_exr and a_exr.exists() else None,
                    "b_exr": _display_path(b_exr) if b_exr and b_exr.exists() else None,
                    "heatmap_png": _display_path(hmap) if hmap.exists() else None,
                },
                "stats_a": stats_a,
                "stats_b": stats_b,
                "exr_stats_a": exr_stats_a,
                "exr_stats_b": exr_stats_b,
                "diff": diff_res,
                "render_a": {k: v for k, v in run_a.items() if k not in ("stdout", "stderr")},
                "render_b": {k: v for k, v in run_b.items() if k not in ("stdout", "stderr")},
            }
        )

    sheet_path = out_dir / "parity_contact_sheet.png"
    sheet_info = build_diff_contact_sheet(
        sheet_rows,
        sheet_path,
        title="Momonga Parity Regression Matrix",
    )

    passed_count = sum(1 for r in results if r["passed"])
    failed_count = len(results) - passed_count
    report = {
        "ok": failed_count == 0,
        "mode": "parity",
        "timestamp_utc": _utc_now(),
        "git": get_git_metadata(),
        "manifest": _display_path(manifest_path),
        "exe": str(exe),
        "out_dir": _display_path(out_dir),
        "summary": {
            "total": len(results),
            "passed": passed_count,
            "failed": failed_count,
        },
        "contact_sheet": {
            **sheet_info,
            "out_png": _display_path(sheet_path),
        },
        "results": results,
    }
    report_path = out_dir / "parity_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_json"] = _display_path(report_path)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Parity Matrix: {passed_count}/{len(results)} passed, {failed_count} failed")
        for r in results:
            tag = "PASS" if r["passed"] else "FAIL"
            m = r["metrics"]
            print(
                f"  [{tag}] {r['name']:28s} RMSE={_fmt_metric(m.get('rmse'), '.5f')} "
                f"PSNR={_fmt_metric(m.get('psnr_db'), '.2f')}dB "
                f"SSIM={_fmt_metric(m.get('ssim'), '.5f')} "
                f"|Bias|={_fmt_metric(m.get('max_abs_mean_bias'), '.6f')}"
            )
            for f_msg in r["failures"]:
                print(f"         -> {f_msg}")
        print(f"Contact sheet: {_display_path(sheet_path)}")
        print(f"JSON report:   {_display_path(report_path)}")

    return 0 if report["ok"] else 1


def _resolve_baseline_out_dir(out_dir_arg: str | None, tag_arg: str | None) -> Path:
    if out_dir_arg:
        return _resolve_path(out_dir_arg)
    if tag_arg:
        if not NAME_RE.fullmatch(tag_arg):
            raise ValueError(
                f"Invalid baseline tag '{tag_arg}': use only [A-Za-z0-9._-]"
            )
        tag = tag_arg
    else:
        git = get_git_metadata()
        tag = git.get("short_sha") or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return DEFAULT_BASELINES_DIR / tag


def cmd_baseline(args: argparse.Namespace) -> int:
    manifest_path = _resolve_path(args.manifest)
    manifest = load_manifest(manifest_path, validate_flags=False)
    defaults = manifest.get("defaults", {})
    default_trials = int(defaults.get("bench_trials", 3))
    all_black_lum = float(defaults.get("all_black_max_luminance", 1e-6))

    scenes = select_cases(manifest.get("golden_scenes", []), args.case)
    out_dir = _resolve_baseline_out_dir(args.out_dir, args.tag)
    exe = _resolve_path(args.exe)
    use_exr = not bool(args.no_exr)

    if args.dry_run:
        plan: list[dict[str, Any]] = []
        for s in scenes:
            name = s["name"]
            png_path = out_dir / "renders" / f"{name}.png"
            exr_path = (out_dir / "renders" / f"{name}.exr") if use_exr else None
            trials = int(args.bench_trials) if args.bench_trials is not None else int(s.get("bench_trials", default_trials))
            bench_json = (out_dir / "bench" / f"{name}_bench.json") if args.with_bench else None
            plan.append(
                {
                    "name": name,
                    "render_cmd": build_render_command(
                        exe, s, s.get("extra_args", []), png_path, out_exr=exr_path, spp_override=args.spp_override
                    ),
                    "stats_cmd": build_inspector_stats_command(png_path),
                    "stats_exr_cmd": build_inspector_stats_command(exr_path, layer="beauty") if exr_path else None,
                    "bench_cmd": (
                        build_profiler_bench_command(
                            exe,
                            s,
                            trials,
                            save_baseline=bench_json,
                            spp_override=args.spp_override,
                        )
                        if bench_json is not None
                        else None
                    ),
                }
            )
        dry_payload = {
            "mode": "baseline",
            "dry_run": True,
            "manifest": _display_path(manifest_path),
            "exe": str(exe),
            "out_dir": _display_path(out_dir),
            "with_bench": bool(args.with_bench),
            "baseline_json": _display_path(out_dir / "baseline.json"),
            "contact_sheet": _display_path(out_dir / "baseline_contact_sheet.png"),
            "case_count": len(plan),
            "cases": plan,
        }
        if args.json:
            print(json.dumps(dry_payload, indent=2))
        else:
            print(f"[DRY-RUN] baseline ({len(plan)} scene(s), with_bench={bool(args.with_bench)}) -> {_display_path(out_dir)}")
            for item in plan:
                print(f"  * {item['name']}")
                print(f"      render: {' '.join(item['render_cmd'])}")
                if item["bench_cmd"]:
                    print(f"      bench:  {' '.join(item['bench_cmd'])}")
        return 0

    if not exe.exists():
        err_obj = {"ok": False, "error": f"Renderer binary not found: {exe}"}
        if args.json:
            print(json.dumps(err_obj, indent=2))
        else:
            print(f"Error: {err_obj['error']}", file=sys.stderr)
        return 1

    (out_dir / "renders").mkdir(parents=True, exist_ok=True)
    if args.with_bench:
        (out_dir / "bench").mkdir(parents=True, exist_ok=True)

    captured: dict[str, dict[str, Any]] = {}
    sheet_rows: list[dict[str, Any]] = []
    any_failed = False

    for s in scenes:
        name = s["name"]
        png_path = out_dir / "renders" / f"{name}.png"
        exr_path = (out_dir / "renders" / f"{name}.exr") if use_exr else None
        cmd = build_render_command(
            exe, s, s.get("extra_args", []), png_path, out_exr=exr_path, spp_override=args.spp_override
        )
        run_res = _run_momonga_render(cmd)

        failures: list[str] = []
        if run_res["exit_code"] != 0:
            failures.append(f"render failed (exit {run_res['exit_code']}): {run_res['stderr'][:300]}")
        elif not png_path.exists():
            failures.append(f"missing PNG output: {png_path}")

        stats_png = stats_exr = bench_res = None
        bench_rel: str | None = None
        allow_nan = bool(s["thresholds"].get("allow_nan", False))
        allow_black = bool(s["thresholds"].get("allow_black", False))

        if not failures:
            rc_st, stats_png = _run_json_subprocess(build_inspector_stats_command(png_path))
            if rc_st != 0 and "error" not in stats_png:
                stats_png["error"] = f"exit {rc_st}"
            failures.extend(
                evaluate_render_stats(
                    stats_png,
                    label=name,
                    allow_nan=allow_nan,
                    allow_black=allow_black,
                    all_black_max_lum=all_black_lum,
                )
            )
            if exr_path is not None and exr_path.exists():
                rc_ex, stats_exr = _run_json_subprocess(
                    build_inspector_stats_command(exr_path, layer="beauty")
                )
                if rc_ex != 0 and "error" not in stats_exr:
                    stats_exr["error"] = f"exit {rc_ex}"
                failures.extend(
                    evaluate_render_stats(
                        stats_exr,
                        label=f"{name} (EXR)",
                        allow_nan=allow_nan,
                        allow_black=allow_black,
                        all_black_max_lum=all_black_lum,
                    )
                )

        if args.with_bench and not failures:
            trials = int(args.bench_trials) if args.bench_trials is not None else int(s.get("bench_trials", default_trials))
            bench_json_path = out_dir / "bench" / f"{name}_bench.json"
            b_cmd = build_profiler_bench_command(
                exe,
                s,
                trials,
                save_baseline=bench_json_path,
                spp_override=args.spp_override,
            )
            rc_b, bench_res = _run_json_subprocess(b_cmd)
            if rc_b != 0 or not bench_res.get("parsed"):
                failures.append(f"benchmark failed: {bench_res.get('error', 'unparsed output')}")
            else:
                bench_rel = f"bench/{name}_bench.json"

        ok = len(failures) == 0
        if not ok:
            any_failed = True

        lum_mean = (stats_png.get("luminance") or {}).get("mean") if isinstance(stats_png, dict) else None
        mrays_txt = (
            f" {bench_res['mrays_per_sec']:.1f}Mr/s"
            if isinstance(bench_res, dict) and _is_number(bench_res.get("mrays_per_sec"))
            else ""
        )
        eff_spp = int(args.spp_override) if args.spp_override is not None else int(s["spp"])
        sheet_rows.append(
            {
                "name": name,
                "passed": ok,
                "image_path": png_path if png_path.exists() else None,
                "summary_line": f"[{'OK' if ok else 'FAIL'}] {name} {s['width']}x{s['height']}@{eff_spp} lum={_fmt_metric(lum_mean, '.3f')}{mrays_txt}",
            }
        )
        captured[name] = {
            "name": name,
            "passed": ok,
            "scene": s.get("scene"),
            "file": s.get("file"),
            "width": int(s["width"]),
            "height": int(s["height"]),
            "spp": eff_spp,
            "extra_args": list(s.get("extra_args", [])),
            "image_rel": f"renders/{name}.png",
            "exr_rel": f"renders/{name}.exr" if exr_path and exr_path.exists() else None,
            "bench_rel": bench_rel,
            "stats": stats_png,
            "exr_stats": stats_exr,
            "telemetry": run_res["telemetry"],
            "wall_ms": run_res["wall_ms"],
            "bench": bench_res,
            "failures": failures,
        }

    sheet_path = out_dir / "baseline_contact_sheet.png"
    sheet_info = build_baseline_contact_sheet(
        sheet_rows,
        sheet_path,
        title=f"Momonga Golden Baseline ({out_dir.name})",
    )

    baseline_doc = {
        "ok": not any_failed,
        "schema_version": 1,
        "mode": "baseline",
        "timestamp_utc": _utc_now(),
        "git": get_git_metadata(),
        "manifest": _display_path(manifest_path),
        "exe": str(exe),
        "with_bench": bool(args.with_bench),
        "summary": {
            "total": len(captured),
            "passed": sum(1 for v in captured.values() if v["passed"]),
            "failed": sum(1 for v in captured.values() if not v["passed"]),
        },
        "contact_sheet": {
            **sheet_info,
            "out_png": _display_path(sheet_path),
        },
        "scenes": captured,
    }
    baseline_json = out_dir / "baseline.json"
    baseline_json.write_text(json.dumps(baseline_doc, indent=2), encoding="utf-8")
    baseline_doc["baseline_json"] = _display_path(baseline_json)

    if args.json:
        print(json.dumps(baseline_doc, indent=2))
    else:
        s_sum = baseline_doc["summary"]
        print(f"Baseline captured to {_display_path(out_dir)}: {s_sum['passed']}/{s_sum['total']} OK")
        for sc_name, rec in captured.items():
            tag = "OK" if rec["passed"] else "FAIL"
            b_mr = (rec.get("bench") or {}).get("mrays_per_sec")
            b_str = f"  bench={b_mr:.2f} Mrays/s" if _is_number(b_mr) else ""
            print(f"  [{tag}] {sc_name:20s} {rec['width']}x{rec['height']} @ {rec['spp']} spp{b_str}")
            for f_msg in rec["failures"]:
                print(f"        -> {f_msg}")
        print(f"Baseline JSON: {_display_path(baseline_json)}")
        print(f"Contact sheet: {_display_path(sheet_path)}")

    return 0 if baseline_doc["ok"] else 1


def cmd_compare(args: argparse.Namespace) -> int:
    manifest_path = _resolve_path(args.manifest)
    manifest = load_manifest(manifest_path, validate_flags=False)
    defaults = manifest.get("defaults", {})
    default_gain = float(defaults.get("heatmap_gain", 4.0))
    default_trials = int(defaults.get("bench_trials", 3))
    default_max_reg = float(defaults.get("max_perf_regression_pct", 8.0))
    all_black_lum = float(defaults.get("all_black_max_luminance", 1e-6))

    scenes = select_cases(manifest.get("golden_scenes", []), args.case)
    baseline_dir = _resolve_path(args.baseline)
    out_dir = _resolve_path(args.out_dir)
    exe = _resolve_path(args.exe)
    use_exr = not bool(args.no_exr)

    baseline_meta_path = baseline_dir / "baseline.json"
    baseline_doc: dict[str, Any] | None = None
    if baseline_meta_path.exists():
        baseline_doc = json.loads(baseline_meta_path.read_text(encoding="utf-8-sig"))

    if args.dry_run:
        plan: list[dict[str, Any]] = []
        base_scenes = (baseline_doc or {}).get("scenes", {})
        for s in scenes:
            name = s["name"]
            gain = float(args.gain) if args.gain is not None else float(s.get("heatmap_gain", default_gain))
            base_rec = base_scenes.get(name, {})
            base_png = baseline_dir / base_rec.get("image_rel", f"renders/{name}.png")
            base_bench = baseline_dir / (base_rec.get("bench_rel") or f"bench/{name}_bench.json")
            cur_png = out_dir / "renders" / f"{name}.png"
            cur_exr = (out_dir / "renders" / f"{name}.exr") if use_exr else None
            hmap = out_dir / "diffs" / f"{name}_diff.png"
            trials = int(args.bench_trials) if args.bench_trials is not None else int(s.get("bench_trials", default_trials))
            max_reg = float(s.get("max_perf_regression_pct", default_max_reg))
            cur_bench_out = (out_dir / "bench" / f"{name}_bench.json") if args.with_bench else None

            plan.append(
                {
                    "name": name,
                    "baseline_png": str(base_png),
                    "baseline_png_exists": base_png.exists(),
                    "render_cmd": build_render_command(
                        exe, s, s.get("extra_args", []), cur_png, out_exr=cur_exr, spp_override=args.spp_override
                    ),
                    "stats_cmd": build_inspector_stats_command(cur_png),
                    "stats_exr_cmd": build_inspector_stats_command(cur_exr, layer="beauty") if cur_exr else None,
                    "diff_cmd": build_inspector_diff_command(base_png, cur_png, heatmap_out=hmap, gain=gain),
                    "bench_cmd": (
                        build_profiler_bench_command(
                            exe,
                            s,
                            trials,
                            compare_baseline=base_bench,
                            max_regression_pct=max_reg,
                            out_json=cur_bench_out,
                            spp_override=args.spp_override,
                        )
                        if cur_bench_out is not None
                        else None
                    ),
                    "thresholds": s["thresholds"],
                    "max_perf_regression_pct": max_reg if args.with_bench else None,
                }
            )
        dry_payload = {
            "mode": "compare",
            "dry_run": True,
            "manifest": _display_path(manifest_path),
            "exe": str(exe),
            "baseline_dir": _display_path(baseline_dir),
            "baseline_exists": baseline_meta_path.exists(),
            "out_dir": _display_path(out_dir),
            "with_bench": bool(args.with_bench),
            "contact_sheet": _display_path(out_dir / "compare_contact_sheet.png"),
            "report_json": _display_path(out_dir / "compare_report.json"),
            "case_count": len(plan),
            "cases": plan,
        }
        if args.json:
            print(json.dumps(dry_payload, indent=2))
        else:
            print(
                f"[DRY-RUN] compare ({len(plan)} scene(s), with_bench={bool(args.with_bench)}) "
                f"vs {_display_path(baseline_dir)} -> {_display_path(out_dir)}"
            )
            if not baseline_meta_path.exists():
                print(f"  (note: baseline metadata not yet present at {_display_path(baseline_meta_path)})")
            for item in plan:
                print(f"  * {item['name']}")
                print(f"      render: {' '.join(item['render_cmd'])}")
                print(f"      diff:   {' '.join(item['diff_cmd'])}")
                if item["bench_cmd"]:
                    print(f"      bench:  {' '.join(item['bench_cmd'])}")
        return 0

    if not exe.exists():
        err_obj = {"ok": False, "error": f"Renderer binary not found: {exe}"}
        if args.json:
            print(json.dumps(err_obj, indent=2))
        else:
            print(f"Error: {err_obj['error']}", file=sys.stderr)
        return 1

    if not baseline_dir.exists():
        err_obj = {"ok": False, "error": f"Baseline directory not found: {baseline_dir}"}
        if args.json:
            print(json.dumps(err_obj, indent=2))
        else:
            print(f"Error: {err_obj['error']}", file=sys.stderr)
        return 1

    (out_dir / "renders").mkdir(parents=True, exist_ok=True)
    (out_dir / "diffs").mkdir(parents=True, exist_ok=True)
    if args.with_bench:
        (out_dir / "bench").mkdir(parents=True, exist_ok=True)

    base_scenes = (baseline_doc or {}).get("scenes", {})
    results: list[dict[str, Any]] = []

    for s in scenes:
        name = s["name"]
        gain = float(args.gain) if args.gain is not None else float(s.get("heatmap_gain", default_gain))
        base_rec = base_scenes.get(name, {})
        base_png = baseline_dir / base_rec.get("image_rel", f"renders/{name}.png")
        cur_png = out_dir / "renders" / f"{name}.png"
        cur_exr = (out_dir / "renders" / f"{name}.exr") if use_exr else None
        hmap = out_dir / "diffs" / f"{name}_diff.png"

        failures: list[str] = []
        run_res: dict[str, Any] = {"command": [], "exit_code": None, "wall_ms": 0.0, "telemetry": {}}
        if not base_png.exists():
            failures.append(f"baseline render missing: {base_png}")
        else:
            cmd = build_render_command(
                exe, s, s.get("extra_args", []), cur_png, out_exr=cur_exr, spp_override=args.spp_override
            )
            run_res = _run_momonga_render(cmd)
            if run_res["exit_code"] != 0:
                failures.append(
                    f"current render failed (exit {run_res['exit_code']}): {run_res['stderr'][:300]}"
                )
            elif not cur_png.exists():
                failures.append(f"current render did not produce PNG output: {cur_png}")

        stats_base = stats_cur = exr_stats_cur = diff_res = None
        eval_res: dict[str, Any] = {"passed": False, "failures": [], "metrics": {}}

        if not failures:
            rc_sb, stats_base = _run_json_subprocess(build_inspector_stats_command(base_png))
            if rc_sb != 0 and "error" not in stats_base:
                stats_base["error"] = f"exit {rc_sb}"
            rc_sc, stats_cur = _run_json_subprocess(build_inspector_stats_command(cur_png))
            if rc_sc != 0 and "error" not in stats_cur:
                stats_cur["error"] = f"exit {rc_sc}"

            if cur_exr is not None and cur_exr.exists():
                rc_ec, exr_stats_cur = _run_json_subprocess(
                    build_inspector_stats_command(cur_exr, layer="beauty")
                )
                if rc_ec != 0 and "error" not in exr_stats_cur:
                    exr_stats_cur["error"] = f"exit {rc_ec}"

            rc_d, diff_res = _run_json_subprocess(
                build_inspector_diff_command(base_png, cur_png, heatmap_out=hmap, gain=gain)
            )
            if rc_d != 0 and "error" not in diff_res:
                diff_res["error"] = f"exit {rc_d}"

            eval_res = evaluate_diff_thresholds(
                diff_res,
                s["thresholds"],
                stats_a=stats_base,
                stats_b=stats_cur,
                exr_stats_b=exr_stats_cur,
                label_a="baseline",
                label_b="current",
                all_black_max_lum=all_black_lum,
            )
            failures.extend(eval_res["failures"])

        perf_eval: dict[str, Any] | None = None
        cur_bench_res: dict[str, Any] | None = None
        if args.with_bench:
            trials = int(args.bench_trials) if args.bench_trials is not None else int(s.get("bench_trials", default_trials))
            max_reg = float(s.get("max_perf_regression_pct", default_max_reg))
            base_bench_rel = base_rec.get("bench_rel") or f"bench/{name}_bench.json"
            base_bench_path = baseline_dir / base_bench_rel
            if not base_bench_path.exists():
                perf_eval = {
                    "passed": False,
                    "failures": [
                        f"baseline missing benchmark file '{base_bench_path}'; recapture baseline with --with-bench"
                    ],
                    "mrays_delta_pct": None,
                    "max_regression_pct": max_reg,
                }
                failures.extend(perf_eval["failures"])
            else:
                base_bench_data = json.loads(base_bench_path.read_text(encoding="utf-8-sig"))
                cur_bench_path = out_dir / "bench" / f"{name}_bench.json"
                b_cmd = build_profiler_bench_command(
                    exe,
                    s,
                    trials,
                    compare_baseline=base_bench_path,
                    max_regression_pct=max_reg,
                    out_json=cur_bench_path,
                    spp_override=args.spp_override,
                )
                _rc_b, cur_bench_res = _run_json_subprocess(b_cmd)
                perf_eval = evaluate_perf_regression(base_bench_data, cur_bench_res, max_reg)
                failures.extend(perf_eval["failures"])

        passed = len(failures) == 0
        results.append(
            {
                "name": name,
                "passed": passed,
                "thresholds": s["thresholds"],
                "metrics": eval_res.get("metrics", {}),
                "perf": perf_eval,
                "failures": failures,
                "artifacts": {
                    "baseline_png": _display_path(base_png),
                    "current_png": _display_path(cur_png),
                    "current_exr": _display_path(cur_exr) if cur_exr and cur_exr.exists() else None,
                    "heatmap_png": _display_path(hmap) if hmap.exists() else None,
                },
                "stats_baseline": stats_base,
                "stats_current": stats_cur,
                "exr_stats_current": exr_stats_cur,
                "diff": diff_res,
                "bench_current": cur_bench_res,
                "render": {k: v for k, v in run_res.items() if k not in ("stdout", "stderr")},
            }
        )

    ranking = rank_compare_results(results)
    by_name = {r["name"]: r for r in results}

    sheet_rows: list[dict[str, Any]] = []
    for rk in ranking:
        rec = by_name[rk["name"]]
        m = rec["metrics"]
        th = rec["thresholds"]
        tag = "PASS" if rec["passed"] else "FAIL"
        perf_part = ""
        if isinstance(rec.get("perf"), dict) and _is_number(rec["perf"].get("mrays_delta_pct")):
            perf_part = f" Perf={rec['perf']['mrays_delta_pct']:+.2f}%"
        hmap_str = rec["artifacts"].get("heatmap_png")
        summary_line = (
            f"#{rk['rank']} [{tag}] {rec['name']} | "
            f"RMSE={_fmt_metric(m.get('rmse'), '.5f')}(<={th['max_rmse']}) "
            f"PSNR={_fmt_metric(m.get('psnr_db'), '.2f')}dB(>={th['min_psnr']}) "
            f"SSIM={_fmt_metric(m.get('ssim'), '.5f')}(>={th['min_ssim']}){perf_part}"
        )
        sheet_rows.append(
            {
                "name": rec["name"],
                "passed": rec["passed"],
                "heatmap_path": _resolve_path(hmap_str) if hmap_str else None,
                "ref_path": _resolve_path(rec["artifacts"]["baseline_png"]),
                "test_path": _resolve_path(rec["artifacts"]["current_png"]),
                "summary_line": summary_line,
            }
        )

    sheet_path = out_dir / "compare_contact_sheet.png"
    sheet_info = build_diff_contact_sheet(
        sheet_rows,
        sheet_path,
        title=f"Momonga Visual Regression Compare vs {baseline_dir.name} (Worst First)",
    )

    passed_count = sum(1 for r in results if r["passed"])
    failed_count = len(results) - passed_count
    report = {
        "ok": failed_count == 0,
        "mode": "compare",
        "timestamp_utc": _utc_now(),
        "git": get_git_metadata(),
        "baseline": {
            "dir": _display_path(baseline_dir),
            "git": (baseline_doc or {}).get("git"),
            "timestamp_utc": (baseline_doc or {}).get("timestamp_utc"),
        },
        "manifest": _display_path(manifest_path),
        "exe": str(exe),
        "out_dir": _display_path(out_dir),
        "with_bench": bool(args.with_bench),
        "summary": {
            "total": len(results),
            "passed": passed_count,
            "failed": failed_count,
        },
        "ranking": ranking,
        "contact_sheet": {
            **sheet_info,
            "out_png": _display_path(sheet_path),
        },
        "results": [by_name[rk["name"]] for rk in ranking],
    }
    report_path = out_dir / "compare_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_json"] = _display_path(report_path)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"Compare vs {_display_path(baseline_dir)}: {passed_count}/{len(results)} passed, "
            f"{failed_count} failed (ranked worst-first)"
        )
        for rk in ranking:
            tag = "PASS" if rk["passed"] else "FAIL"
            perf_str = (
                f" Perf={rk['mrays_delta_pct']:+.2f}%"
                if _is_number(rk.get("mrays_delta_pct"))
                else ""
            )
            print(
                f"  #{rk['rank']} [{tag}] {rk['name']:20s} "
                f"RMSE={_fmt_metric(rk.get('rmse'), '.5f')} "
                f"PSNR={_fmt_metric(rk.get('psnr_db'), '.2f')}dB "
                f"SSIM={_fmt_metric(rk.get('ssim'), '.5f')} "
                f"sev={rk['severity']:.3f}{perf_str}"
            )
            for f_msg in rk["failures"]:
                print(f"          -> {f_msg}")
        print(f"Contact sheet: {_display_path(sheet_path)}")
        print(f"JSON report:   {_display_path(report_path)}")

    return 0 if report["ok"] else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Declarative visual, backend-parity, and performance regression runner for Momonga."
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help="Path to regression_matrix.json manifest.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List parity pairs and golden scenes from manifest.")
    p_list.add_argument("--manifest", default=argparse.SUPPRESS)
    p_list.add_argument("--kind", choices=("all", "parity", "golden"), default="all")
    p_list.add_argument(
        "--validate-flags",
        action="store_true",
        help="Also validate all manifest CLI flags against src/main.cpp.",
    )
    p_list.add_argument("--json", action="store_true")

    p_parity = sub.add_parser("parity", help="Run A-vs-B backend/mode parity matrix.")
    p_parity.add_argument("--manifest", default=argparse.SUPPRESS)
    p_parity.add_argument(
        "--case",
        action="append",
        default=None,
        help="Parity pair name(s) to run (repeatable or comma-separated).",
    )
    p_parity.add_argument("--out-dir", default=str(DEFAULT_PARITY_OUT))
    p_parity.add_argument("--exe", default=str(DEFAULT_EXE))
    p_parity.add_argument("--spp-override", type=int, default=None)
    p_parity.add_argument("--gain", type=float, default=None, help="Override diff heatmap gain.")
    p_parity.add_argument("--no-exr", action="store_true", help="Skip auxiliary HDR EXR output.")
    p_parity.add_argument("--dry-run", action="store_true")
    p_parity.add_argument("--json", action="store_true")

    p_base = sub.add_parser("baseline", help="Capture golden renders, stats, and optional benchmarks.")
    p_base.add_argument("--manifest", default=argparse.SUPPRESS)
    p_base.add_argument(
        "--case",
        action="append",
        default=None,
        help="Golden scene name(s) to capture (repeatable or comma-separated).",
    )
    p_base.add_argument(
        "--out-dir",
        default=None,
        help="Baseline output directory (default: build/regression/baselines/<tag-or-git-sha>).",
    )
    p_base.add_argument("--tag", default=None, help="Version tag subdirectory under build/regression/baselines/.")
    p_base.add_argument("--with-bench", action="store_true", help="Capture multi-trial Mrays/s benchmarks.")
    p_base.add_argument("--bench-trials", type=int, default=None, help="Override benchmark trial count.")
    p_base.add_argument("--exe", default=str(DEFAULT_EXE))
    p_base.add_argument("--spp-override", type=int, default=None)
    p_base.add_argument("--no-exr", action="store_true", help="Skip auxiliary HDR EXR output.")
    p_base.add_argument("--dry-run", action="store_true")
    p_base.add_argument("--json", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare current binary against a captured golden baseline.")
    p_cmp.add_argument("--manifest", default=argparse.SUPPRESS)
    p_cmp.add_argument("--baseline", required=True, help="Baseline directory captured via 'baseline'.")
    p_cmp.add_argument(
        "--case",
        action="append",
        default=None,
        help="Golden scene name(s) to compare (repeatable or comma-separated).",
    )
    p_cmp.add_argument("--out-dir", default=str(DEFAULT_COMPARE_OUT))
    p_cmp.add_argument("--with-bench", action="store_true", help="Also run and gate Mrays/s benchmarks.")
    p_cmp.add_argument("--bench-trials", type=int, default=None, help="Override benchmark trial count.")
    p_cmp.add_argument("--exe", default=str(DEFAULT_EXE))
    p_cmp.add_argument("--spp-override", type=int, default=None)
    p_cmp.add_argument("--gain", type=float, default=None, help="Override diff heatmap gain.")
    p_cmp.add_argument("--no-exr", action="store_true", help="Skip auxiliary HDR EXR output.")
    p_cmp.add_argument("--dry-run", action="store_true")
    p_cmp.add_argument("--json", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "list":
            return cmd_list(args)
        if args.cmd == "parity":
            return cmd_parity(args)
        if args.cmd == "baseline":
            return cmd_baseline(args)
        if args.cmd == "compare":
            return cmd_compare(args)
        raise ValueError(f"Unknown command: {args.cmd}")
    except (ManifestValidationError, FileNotFoundError, ValueError) as exc:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
