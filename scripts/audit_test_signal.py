#!/usr/bin/env python3
"""Objective test-signal auditor and live fault-injection mutation runner for Momonga."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
import _toolchain

TEST_FN_RE = re.compile(r"^(?:static\s+)?bool\s+((?:Test|Oracle)[A-Za-z0-9_]+)\s*\(")
RUNNER_REG_RE = re.compile(r'\brunner\.Run(?:Sanitized)?\s*\(\s*"([^"]+)"\s*,')
QUANT_RE = re.compile(
    r"\bfabsf?\s*\(|\bLength\s*\([^)]*-|\bMaxComponent\s*\(\s*Abs\s*\(|"
    r"\b(?:rmse|relErr|relDiff|maxErr|rmsErr|maxDiff|diff|mae|chi2|asym|err)\b|"
    r"==\s*\d+|\b(?:expf?|cosf?|sinf?|sqrtf?)\s*\(|<\s*(?:1e-[2-6]|0\.0\d|0\.1[0-5])\b|"
    r">\s*0\.[89]\d?f?\b|\b(?:mismatches|validCount|convergedPixels)\s*==\s*0",
    re.I,
)
SMOKE_RE = re.compile(
    r"\b(?:IsFinite|std::isfinite)\b|>\s*0\.0[0-5]f?\b|<\s*(?:10|100)\.0f?\b|"
    r">\s*0\.[1-5]f?\b|\bSave(?:PNG|MultiLayerEXR)\s*\(|\bnonZero\s*>|TEST_ASSERT\s*\(\s*(?:true|1)\s*,"
)
SILENT_SKIP_RES = [
    re.compile(r"\[SKIP\]|skipped\)|unavailable,\s*skip", re.I),
    re.compile(
        r"if\s*\(\s*!?\s*(?:OptixBackend::IsAvailable|[A-Za-z_]\w*\.(?:UsingOptix|IsReady|IsAvailable))\s*\(\s*\)\s*\)\s*\{[^}]{0,220}\breturn\s+true\s*;",
        re.DOTALL,
    ),
    re.compile(r"#if\s+!defined\s*\(\s*PBRT_HAS_OPTIX\s*\)[^#]{0,200}\breturn\s+true\s*;", re.DOTALL),
]
DUMP_RE = re.compile(r"build/p\d+(?:_\d+)?_after|SavePNG\s*\(")

# (id, subsystem, file, target, replacement, suite, build_target)
MUTATIONS = [
    ("M1_eon_break_albedo", "EON diffuse BSDF", "src/materials/bsdf_eval.cuh",
     "    float fSs = af * (1.0f + r * (s / t)) * kInvPi;",
     "    float fSs = 0.5f * af * (1.0f + r * (s / t)) * kInvPi;", "host", "test_host"),
    ("M2_thinfilm_zero_phase", "Polarized thin-film Airy", "src/materials/thin_film.cuh",
     "    float phase = 2.0f * kPi * opdNm * 1e-9f;",
     "    float phase = 0.0f * opdNm;", "host", "test_host"),
    ("M3_zsobol_wrap_256", "ZSobol multi-epoch", "src/sampling/sampler.cuh",
     "    uint32_t epoch = (shift < 32u) ? (sampleIdx >> shift) : 0u;",
     "    uint32_t epoch = 0u;", "host", "test_host"),
    ("M4_watertight_edge_bias", "Watertight triangle", "src/accel/cwbvh_traversal.cuh",
     "    if ((e0 < 0.0f || e1 < 0.0f || e2 < 0.0f) && (e0 > 0.0f || e1 > 0.0f || e2 > 0.0f)) {",
     "    if (e0 <= 1e-3f || e1 <= 1e-3f || e2 <= 1e-3f) {", "host", "test_host"),
    ("M5_lightbvh_drop_weight", "Light BVH PMF", "src/lights/light_eval.cuh",
     "        if (pL >= 1.0f || (pL > 0.0f && u < pL)) {\n            u = Clamp(u / fmaxf(pL, 1e-6f), 0.0f, 0.999999f);\n            pmf *= pL;",
     "        if (pL >= 1.0f || (pL > 0.0f && u < pL)) {\n            u = Clamp(u / fmaxf(pL, 1e-6f), 0.0f, 0.999999f);\n            pmf *= 0.5f;", "host", "test_host"),
    ("M6_burley_cdf_scale", "Burley SSS sampling", "src/materials/sss.cuh",
     "    return x * dSafe;", "    return 2.0f * x * dSafe;", "host", "test_host"),
    ("M7_alpha_mask_invert", "GPU alpha-mask cutout", "src/accel/cwbvh_traversal.cuh",
     "    return alpha >= mat.alphaCutoff;", "    return alpha < mat.alphaCutoff;", "core", "test_core"),
    ("M8_layered_freeze_seed", "GPU layered RNG seed", "src/gpu/wavefront_special.cu",
     "        uint32_t layerSeed = HashCombine(seed, sampleIdx * 0x9E3779B9u + 0x517CC1B7u);",
     "        uint32_t layerSeed = HashCombine(seed, 0x517CC1B7u);", "core", "test_core"),
]


def _strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL))


def _extract_call(text: str, pos: int) -> str:
    depth = 0
    for i in range(pos, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[pos : i + 1]
    return text[pos : pos + 200]


def audit_tests(root: Path, timings: dict[str, float]) -> list[dict[str, Any]]:
    tests_dir = root / "tests"
    regs: dict[str, list[str]] = {}
    for p in sorted(tests_dir.glob("*")):
        if p.suffix.lower() in {".cpp", ".cu", ".hpp"}:
            for m in RUNNER_REG_RE.finditer(_strip_comments(p.read_text("utf-8", errors="replace"))):
                regs.setdefault(m.group(1), []).append(p.name)

    records: list[dict[str, Any]] = []
    for p in sorted(tests_dir.glob("*")):
        if p.suffix.lower() not in {".cpp", ".cu"} or p.name in {
            "test_host_main.cpp",
            "test_core_main.cpp",
            "test_kernels.cu",
            "test_kernels_special.cu",
        }:
            continue
        lines = p.read_text("utf-8", errors="replace").splitlines()
        starts = [(i, m.group(1)) for i, l in enumerate(lines) if (m := TEST_FN_RE.match(l))]
        rel = p.resolve().relative_to(root.resolve()).as_posix()
        for idx, (s, name) in enumerate(starts):
            e = starts[idx + 1][0] if idx + 1 < len(starts) else len(lines)
            raw = "\n".join(lines[s:e])
            body = _strip_comments(raw)
            quant = smoke = 0
            for m in re.finditer(r"\bTEST_ASSERT\s*\(", body):
                call = _extract_call(body, m.end() - 1)
                if QUANT_RE.search(call):
                    quant += 1
                elif SMOKE_RE.search(call):
                    smoke += 1
                else:
                    quant += 1
            for m in re.finditer(r"\breturn\s+false\s*;", body):
                ctx = body[max(0, m.start() - 320) : m.start()]
                if "TEST_ASSERT" in ctx[-60:]:
                    continue
                if QUANT_RE.search(ctx) or not SMOKE_RE.search(ctx):
                    quant += 1
                else:
                    smoke += 1

            skips = sum(len(r.findall(raw)) for r in SILENT_SKIP_RES)
            dumps = len(DUMP_RE.findall(raw))
            if dumps and "TempFileGuard" in raw and "build/p" not in raw:
                dumps = 0
            ms = timings.get(name)
            reg_in = regs.get(name, [])
            total = quant + smoke
            reasons = []
            if len(reg_in) != 1:
                reasons.append(f"registered {len(reg_in)}x ({reg_in})")
            if skips:
                reasons.append(f"{skips} silent-skip(s)")
            if dumps:
                reasons.append(f"{dumps} artifact dump(s)")
            if total == 0 or (quant == 0 and smoke > 0):
                tier = "LOW_SIGNAL_SMOKE"
                reasons.append(f"smoke-only ({smoke} weak, 0 quant)")
            elif skips:
                tier = "HAZARD_SILENT_SKIP"
            elif dumps or (ms is not None and ms >= 2000.0):
                tier = "STRONG_BUT_BLOATED"
                if ms is not None and ms >= 2000.0:
                    reasons.append(f"slow ({ms/1000.0:.2f}s)")
            else:
                tier = "STRONG"
            records.append({
                "name": name, "file": rel, "loc": e - s, "registered_in": reg_in,
                "elapsed_ms": ms, "quant_assert_count": quant, "smoke_only_assert_count": smoke,
                "silent_skip_hits": skips, "artifact_dump_hits": dumps,
                "signal_tier": tier, "reasons": reasons,
            })
    return records


def validate_mutation_anchors(root: Path) -> list[str]:
    """Ensure every MUTATIONS target still matches uniquely in the current tree."""
    errors: list[str] = []
    for mid, _subsys, rel, target, _repl, _suite, _btarget in MUTATIONS:
        fp = root / rel
        if not fp.exists():
            errors.append(f"scripts/audit_test_signal.py: mutation '{mid}' target file missing: {rel}")
            continue
        orig = fp.read_text("utf-8", errors="replace")
        nl = "\r\n" if "\r\n" in orig else "\n"
        count = orig.count(target.replace("\n", nl))
        if count != 1:
            errors.append(
                f"scripts/audit_test_signal.py: mutation '{mid}' anchor in {rel} matched {count}x "
                "(expected 1; update MUTATIONS anchor to match refactored source)"
            )
    return errors


def run_mutations(root: Path, only_suite: str | None) -> dict[str, Any]:
    specs = [m for m in MUTATIONS if only_suite is None or m[5] == only_suite]
    exe_suffix = ".exe" if os.name == "nt" else ""
    results: list[dict[str, Any]] = []
    for mid, subsys, rel, target, repl, suite, btarget in specs:
        fp = root / rel
        if not fp.exists():
            results.append({"id": mid, "status": "MISSING_FILE"})
            continue
        orig_bytes = fp.read_bytes()
        orig = orig_bytes.decode("utf-8")
        nl = "\r\n" if "\r\n" in orig else "\n"
        tn, rn = target.replace("\n", nl), repl.replace("\n", nl)
        if orig.count(tn) != 1:
            results.append({"id": mid, "status": "PATTERN_MISMATCH", "matches": orig.count(tn)})
            continue
        try:
            fp.write_bytes(orig.replace(tn, rn, 1).encode("utf-8"))
            cmd = _toolchain.msvc_shell_command(root, f"cmake --build build --target {btarget}")
            bp = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
            if bp.returncode != 0:
                results.append({"id": mid, "subsystem": subsys, "status": "BUILD_FAILED"})
                continue
            tp = subprocess.run(
                [str(root / "build" / f"{btarget}{exe_suffix}")],
                cwd=str(root),
                capture_output=True,
                text=True,
                check=False,
                timeout=180,
            )
            out = tp.stdout + "\n" + tp.stderr
            sigs = re.findall(r"FAIL(?:\s*\[[^\]]+\])?:\s*([^\n]+)", out)
            results.append({"id": mid, "subsystem": subsys, "suite": suite, "killed": tp.returncode != 0, "signals": sigs[:4]})
        finally:
            fp.write_bytes(orig_bytes)

    targets = " ".join(sorted({s[6] for s in specs}))
    if targets:
        cmd = _toolchain.msvc_shell_command(root, f"cmake --build build --target {targets}")
        subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)

    killed = sum(1 for r in results if r.get("killed"))
    failed_probes = sum(1 for r in results if "killed" not in r)
    return {"total": len(specs), "killed": killed, "failed_probes": failed_probes, "kill_rate": killed / len(specs) if specs else 0.0, "mutations": results}


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit Momonga test signal and run mutation probes.")
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--timings", type=Path, nargs="*", default=[])
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--run-mutations", action="store_true")
    ap.add_argument("--mutation-suite", choices=["host", "core"], default=None)
    ap.add_argument("--fail-on-hazards", action="store_true")
    args = ap.parse_args()

    root = args.root.resolve()
    timings: dict[str, float] = {}
    for tp in args.timings:
        if tp.exists():
            for row in json.loads(tp.read_text("utf-8")):
                timings[row["name"]] = max(timings.get(row["name"], 0.0), float(row["elapsed_ms"]))

    records = audit_tests(root, timings)
    counts: dict[str, int] = {}
    for r in records:
        counts[r["signal_tier"]] = counts.get(r["signal_tier"], 0) + 1
    print(f"Audited {len(records)} tests ({sum(r['loc'] for r in records)} fn LOC, {sum(r['elapsed_ms'] or 0.0 for r in records)/1000.0:.2f}s)")
    for t in ("LOW_SIGNAL_SMOKE", "HAZARD_SILENT_SKIP", "STRONG_BUT_BLOATED", "STRONG"):
        print(f"  {t:20s}: {counts.get(t, 0)}")

    mut_report = None
    if args.run_mutations:
        mut_report = run_mutations(root, args.mutation_suite)
        print(f"Mutation kill rate: {mut_report['killed']}/{mut_report['total']} ({100.0*mut_report['kill_rate']:.1f}%, failed_probes={mut_report['failed_probes']})")
        for m in mut_report["mutations"]:
            st = "KILLED" if m.get("killed") else m.get("status", "SURVIVED")
            print(f"  [{st:12s}] {m['id']:26s} -> {m.get('signals', [])[:2]}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"total_tests": len(records), "tier_counts": counts, "tests": records, "mutations": mut_report}, indent=2), encoding="utf-8")

    anchor_errors = validate_mutation_anchors(root)
    if anchor_errors:
        for err in anchor_errors:
            print(f"  [ANCHOR] {err}", file=sys.stderr)

    if args.fail_on_hazards:
        bad = [r for r in records if r["signal_tier"] in {"LOW_SIGNAL_SMOKE", "HAZARD_SILENT_SKIP"} or r["artifact_dump_hits"] > 0 or len(r["registered_in"]) != 1]
        if bad or anchor_errors or (mut_report and (mut_report["failed_probes"] > 0 or mut_report["killed"] < mut_report["total"])):
            print(f"FAIL: {len(bad)} test hazard(s), {len(anchor_errors)} stale mutation anchor(s), or surviving/broken mutants.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
