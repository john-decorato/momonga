#!/usr/bin/env python3
"""Ninja build-time profiler and C++/CUDA transitive #include fan-out analyzer for Momonga."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import deque
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NINJA_LOG = "build/.ninja_log"
DEFAULT_CUDA_WEIGHT = 5

HEADER_EXTS = {".cuh", ".hpp", ".h", ".hh", ".hxx"}
CUDA_TU_EXTS = {".cu"}
CPP_TU_EXTS = {".cpp", ".cc", ".cxx", ".c"}
ALL_SOURCE_EXTS = HEADER_EXTS | CUDA_TU_EXTS | CPP_TU_EXTS

_NINJA_HEADER_RE = re.compile(r"^#\s*ninja\s+log\s+v(\d+)\s*$", re.IGNORECASE)
_C_COMMENT_RE = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
_SO_VERSIONED_RE = re.compile(r"\.so\.\d+")

_CUDA_OBJ_MARKERS = (".cu.obj", ".cu.o")
_CUDA_EXTS = (".cu", ".ptx", ".cubin", ".fatbin", ".optixir")
_CPP_OBJ_MARKERS = (
    ".cpp.obj",
    ".cpp.o",
    ".cc.obj",
    ".cc.o",
    ".cxx.obj",
    ".cxx.o",
    ".c.obj",
    ".c.o",
)
_CPP_EXTS = (".cpp", ".cc", ".cxx", ".c")
_LINK_EXTS = (".exe", ".dll", ".lib", ".so", ".a", ".dylib")


# ---------------------------------------------------------------------------
# Ninja .ninja_log v5/v6 parsing & build-time profiling
# ---------------------------------------------------------------------------


def classify_ninja_target(target: str) -> str:
    """Classify a Ninja target path into 'cuda', 'cpp', 'link', or 'other'."""
    norm = target.replace("\\", "/")
    low = norm.lower()
    if (
        "cmake_device_link" in low
        or "dlink." in low
        or low.endswith(_LINK_EXTS)
        or _SO_VERSIONED_RE.search(low)
    ):
        return "link"
    if any(m in low for m in _CUDA_OBJ_MARKERS) or low.endswith(_CUDA_EXTS):
        return "cuda"
    if any(m in low for m in _CPP_OBJ_MARKERS) or low.endswith(_CPP_EXTS):
        return "cpp"
    return "other"


def parse_ninja_log_text(text: str) -> dict[str, Any]:
    """Parse Ninja v5/v6 .ninja_log content, deduplicating to latest entry per target."""
    version: int | None = None
    raw_entries = 0
    malformed_lines = 0
    latest_by_target: dict[str, dict[str, Any]] = {}

    for idx, raw_line in enumerate(text.splitlines()):
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        if idx == 0 and line.startswith("#"):
            m_hdr = _NINJA_HEADER_RE.match(line)
            if m_hdr:
                version = int(m_hdr.group(1))
            continue
        if line.startswith("#"):
            continue

        parts = line.split("\t")
        if len(parts) < 5:
            malformed_lines += 1
            continue
        try:
            start_ms = int(parts[0])
            end_ms = int(parts[1])
            mtime = int(parts[2])
        except ValueError:
            malformed_lines += 1
            continue

        target = parts[3]
        cmd_hash = parts[4]
        elapsed_ms = max(0, end_ms - start_ms)
        raw_entries += 1
        latest_by_target[target] = {
            "target": target,
            "category": classify_ninja_target(target),
            "start_ms": start_ms,
            "end_ms": end_ms,
            "elapsed_ms": elapsed_ms,
            "elapsed_s": round(elapsed_ms / 1000.0, 3),
            "mtime": mtime,
            "hash": cmd_hash,
        }

    return {
        "version": version,
        "raw_entries": raw_entries,
        "malformed_lines": malformed_lines,
        "entries_by_target": latest_by_target,
    }


def _build_ninja_log_report(
    parsed: dict[str, Any],
    *,
    log_path: str = "<memory>",
    top: int = 20,
    target_filter: str | None = None,
) -> dict[str, Any]:
    all_entries = list(parsed["entries_by_target"].values())

    if target_filter:
        rx = re.compile(target_filter)
        matched = [e for e in all_entries if rx.search(e["target"])]
    else:
        matched = all_entries

    total_ms = sum(e["elapsed_ms"] for e in matched)

    categories = ("cuda", "cpp", "link", "other")
    breakdown: dict[str, dict[str, Any]] = {}
    for cat in categories:
        cat_entries = [e for e in matched if e["category"] == cat]
        cat_ms = sum(e["elapsed_ms"] for e in cat_entries)
        cat_count = len(cat_entries)
        breakdown[cat] = {
            "count": cat_count,
            "total_ms": cat_ms,
            "total_s": round(cat_ms / 1000.0, 3),
            "pct_of_total": round(100.0 * cat_ms / total_ms, 2) if total_ms > 0 else 0.0,
            "avg_ms": round(cat_ms / cat_count, 1) if cat_count > 0 else 0.0,
            "max_ms": max((e["elapsed_ms"] for e in cat_entries), default=0),
        }

    ranked = sorted(matched, key=lambda e: (-e["elapsed_ms"], e["target"]))
    top_n = int(top)
    shown = ranked[:top_n] if top_n > 0 else ranked
    slowest_targets: list[dict[str, Any]] = []
    for e in shown:
        row = dict(e)
        row["pct_of_total"] = (
            round(100.0 * e["elapsed_ms"] / total_ms, 2) if total_ms > 0 else 0.0
        )
        slowest_targets.append(row)

    unique_count = len(all_entries)
    return {
        "available": True,
        "log_path": log_path,
        "version": parsed["version"],
        "raw_entries": parsed["raw_entries"],
        "unique_targets": unique_count,
        "duplicate_entries_collapsed": parsed["raw_entries"] - unique_count,
        "malformed_lines": parsed["malformed_lines"],
        "filter": target_filter,
        "matched_targets": len(matched),
        "total_ms": total_ms,
        "total_s": round(total_ms / 1000.0, 3),
        "breakdown": breakdown,
        "slowest_targets": slowest_targets,
    }


def analyze_ninja_log_text(
    text: str,
    *,
    log_path: str = "<memory>",
    top: int = 20,
    target_filter: str | None = None,
) -> dict[str, Any]:
    return _build_ninja_log_report(
        parse_ninja_log_text(text),
        log_path=log_path,
        top=top,
        target_filter=target_filter,
    )


def analyze_ninja_log(
    log_path: Path,
    *,
    top: int = 20,
    target_filter: str | None = None,
) -> dict[str, Any]:
    if not log_path.is_file():
        raise FileNotFoundError(f"Ninja log not found: {log_path}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return analyze_ninja_log_text(
        text,
        log_path=str(log_path),
        top=top,
        target_filter=target_filter,
    )


def format_ninja_log_report(res: dict[str, Any]) -> str:
    if not res.get("available", True):
        return f"Ninja log unavailable ({res.get('log_path')}): {res.get('note', 'not found')}"

    lines: list[str] = []
    ver = f"v{res['version']}" if res.get("version") is not None else "unknown"
    lines.append(
        f"Ninja Log ({ver}, {res['log_path']}): "
        f"{res['matched_targets']} targets "
        f"(raw={res['raw_entries']}, collapsed={res['duplicate_entries_collapsed']}), "
        f"total={res['total_s']:.3f}s ({res['total_ms']} ms)"
    )
    lines.append("Category Breakdown:")
    bd = res.get("breakdown", {})
    for cat in ("cuda", "cpp", "link", "other"):
        c = bd.get(cat, {})
        lines.append(
            f"  {cat:6s}: {c.get('count', 0):4d} targets | "
            f"{c.get('total_s', 0.0):8.3f}s ({c.get('pct_of_total', 0.0):5.1f}%) | "
            f"avg={c.get('avg_ms', 0.0):7.1f} ms | max={c.get('max_ms', 0):7d} ms"
        )

    slowest = res.get("slowest_targets", [])
    if slowest:
        lines.append("")
        lines.append(f"Slowest {len(slowest)} Targets:")
        lines.append(f"  {'Time(s)':>8s} {'%Tot':>6s} {'Cat':>5s}  Target")
        for item in slowest:
            lines.append(
                f"  {item['elapsed_s']:8.3f} {item['pct_of_total']:5.1f}% "
                f"{item['category']:>5s}  {item['target']}"
            )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Transitive local #include DAG, cycle detection & fan-out ranking
# ---------------------------------------------------------------------------


def _strip_comments(text: str) -> str:
    return _C_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _tarjan_sccs(
    nodes: list[str],
    edges: dict[str, list[str]],
) -> tuple[list[list[str]], dict[str, int]]:
    """Iterative Tarjan's strongly connected components algorithm (O(V + E))."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    sccs: list[list[str]] = []
    scc_of: dict[str, int] = {}

    for start in nodes:
        if start in indices:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, nbr_idx = call_stack[-1]
            nbrs = edges.get(v, [])
            if nbr_idx < len(nbrs):
                call_stack[-1] = (v, nbr_idx + 1)
                w = nbrs[nbr_idx]
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    cid = len(sccs)
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        scc_of[w] = cid
                        comp.append(w)
                        if w == v:
                            break
                    comp.sort()
                    sccs.append(comp)

    return sccs, scc_of


def _canonical_cycle(path: list[str]) -> tuple[str, ...]:
    if not path:
        return ()
    min_pos = min(range(len(path)), key=lambda i: path[i])
    rotated = path[min_pos:] + path[:min_pos]
    return tuple(rotated)


def _find_cycles_in_sccs(
    sccs: list[list[str]],
    edges: dict[str, list[str]],
    max_cycles: int = 64,
) -> tuple[list[list[str]], set[str]]:
    """Extract canonical cycle paths and set of all nodes participating in any cycle."""
    cycle_nodes: set[str] = set()
    seen_cycles: set[tuple[str, ...]] = set()
    cycles: list[list[str]] = []

    for comp in sccs:
        comp_set = set(comp)
        if len(comp) == 1:
            u = comp[0]
            if u in edges.get(u, []):
                cycle_nodes.add(u)
                key = (u,)
                if key not in seen_cycles:
                    seen_cycles.add(key)
                    cycles.append([u, u])
            continue

        cycle_nodes.update(comp)
        # Extract representative elementary cycles inside this SCC safely.
        for start in comp:
            if len(cycles) >= max_cycles:
                break
            # Find shortest cycle returning to `start` within this SCC via BFS.
            q: deque[tuple[str, list[str]]] = deque()
            visited_local: set[str] = set()
            for nxt in edges.get(start, []):
                if nxt not in comp_set:
                    continue
                if nxt == start:
                    canon = _canonical_cycle([start])
                    if canon not in seen_cycles:
                        seen_cycles.add(canon)
                        cycles.append([start, start])
                elif nxt not in visited_local:
                    visited_local.add(nxt)
                    q.append((nxt, [start, nxt]))

            while q and len(cycles) < max_cycles:
                cur, path = q.popleft()
                found_for_start = False
                for nxt in edges.get(cur, []):
                    if nxt not in comp_set:
                        continue
                    if nxt == start:
                        canon = _canonical_cycle(path)
                        if canon not in seen_cycles:
                            seen_cycles.add(canon)
                            cycles.append([*canon, canon[0]])
                        found_for_start = True
                        break
                    if nxt not in visited_local:
                        visited_local.add(nxt)
                        q.append((nxt, [*path, nxt]))
                if found_for_start:
                    break

    cycles.sort()
    return cycles, cycle_nodes


def _compute_include_tree_depths(
    sccs: list[list[str]],
    scc_of: dict[str, int],
    edges: dict[str, list[str]],
) -> dict[str, int]:
    """Compute cycle-safe transitive include depth for each node on the SCC condensation DAG."""
    num_sccs = len(sccs)
    dag_edges: list[set[int]] = [set() for _ in range(num_sccs)]
    for cid, comp in enumerate(sccs):
        for u in comp:
            for v in edges.get(u, []):
                vcid = scc_of.get(v)
                if vcid is not None and vcid != cid:
                    dag_edges[cid].add(vcid)

    # Tarjan produces SCCs in reverse topological order:
    # every child SCC has index < parent SCC index, so a single linear pass computes exact max depth.
    scc_depth: list[int] = [0] * num_sccs
    for cid in range(num_sccs):
        best_child = 0
        for child_cid in dag_edges[cid]:
            cand = 1 + scc_depth[child_cid]
            if cand > best_child:
                best_child = cand
        # A cyclic SCC has internal depth >= 1 even if it has no external children.
        comp = sccs[cid]
        has_internal_edge = len(comp) > 1 or (
            len(comp) == 1 and comp[0] in edges.get(comp[0], [])
        )
        scc_depth[cid] = max(best_child, 1 if has_internal_edge else 0)

    return {u: scc_depth[cid] for u, cid in scc_of.items()}


def _resolve_header_query(query: str, headers: set[str]) -> str | None:
    norm = query.strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if norm in headers:
        return norm
    for prefix in ("src/", "tests/"):
        cand = prefix + norm
        if cand in headers:
            return cand
    suffix = "/" + norm
    matches = sorted(h for h in headers if h.endswith(suffix))
    if len(matches) == 1:
        return matches[0]
    return None


def _reconstruct_chain(
    parents: dict[str, str | None],
    target: str,
) -> list[str]:
    chain: list[str] = []
    cur: str | None = target
    seen: set[str] = set()
    while cur is not None and cur not in seen:
        seen.add(cur)
        chain.append(cur)
        cur = parents.get(cur)
    chain.reverse()
    return chain


def _discover_source_graph_files(
    root_resolved: Path,
) -> tuple[dict[str, Path], set[str], list[str], list[str]]:
    scan_dirs = [d for d in (root_resolved / "src", root_resolved / "tests") if d.is_dir()]
    files_by_rel: dict[str, Path] = {}
    headers: set[str] = set()
    cuda_tus: list[str] = []
    cpp_tus: list[str] = []

    for base_dir in scan_dirs:
        for path in sorted(base_dir.rglob("*")):
            if not path.is_file():
                continue
            ext = path.suffix.lower()
            if ext not in ALL_SOURCE_EXTS:
                continue
            rel = path.relative_to(root_resolved).as_posix()
            files_by_rel[rel] = path
            if ext in HEADER_EXTS:
                headers.add(rel)
            elif ext in CUDA_TU_EXTS:
                cuda_tus.append(rel)
            elif ext in CPP_TU_EXTS:
                cpp_tus.append(rel)

    cuda_tus.sort()
    cpp_tus.sort()
    return files_by_rel, headers, cuda_tus, cpp_tus


def _build_local_include_graph(
    root_resolved: Path,
    files_by_rel: dict[str, Path],
) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]], list[dict[str, str]]]:
    all_nodes = sorted(files_by_rel.keys())
    known_rel_set = set(all_nodes)
    direct_includes: dict[str, list[str]] = {n: [] for n in all_nodes}
    direct_dependents: dict[str, list[str]] = {n: [] for n in all_nodes}
    unresolved_includes: list[dict[str, str]] = []

    src_root = root_resolved / "src"
    tests_root = root_resolved / "tests"

    for rel in all_nodes:
        path = files_by_rel[rel]
        cleaned = _strip_comments(path.read_text(encoding="utf-8", errors="replace"))
        seen_local: set[str] = set()
        for m in _LOCAL_INCLUDE_RE.finditer(cleaned):
            inc = m.group(1).strip()
            resolved_rel: str | None = None
            for cand in (path.parent / inc, src_root / inc, tests_root / inc, root_resolved / inc):
                if cand.is_file():
                    try:
                        cand_rel = cand.resolve().relative_to(root_resolved).as_posix()
                    except ValueError:
                        continue
                    if cand_rel in known_rel_set:
                        resolved_rel = cand_rel
                        break
            if resolved_rel is not None:
                if resolved_rel not in seen_local:
                    seen_local.add(resolved_rel)
                    direct_includes[rel].append(resolved_rel)
                    direct_dependents[resolved_rel].append(rel)
            else:
                unresolved_includes.append({"file": rel, "include": inc})

    for dep_list in direct_dependents.values():
        dep_list.sort()
    return all_nodes, direct_includes, direct_dependents, unresolved_includes


def _collect_reachable_nodes(start: str, adjacency: dict[str, list[str]]) -> set[str]:
    visited: set[str] = set()
    q: deque[str] = deque(adjacency[start])
    while q:
        cur = q.popleft()
        if cur in visited or cur == start:
            continue
        visited.add(cur)
        for nxt in adjacency.get(cur, []):
            if nxt not in visited and nxt != start:
                q.append(nxt)
    return visited


def _compute_tu_fanout(
    cuda_tus: list[str],
    cpp_tus: list[str],
    headers: set[str],
    direct_includes: dict[str, list[str]],
    capture_parents: bool,
) -> tuple[
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, set[str]],
    dict[str, int],
    dict[str, int],
    dict[str, dict[str, str | None]],
]:
    trans_cu_by_hdr: dict[str, set[str]] = {h: set() for h in headers}
    trans_cpp_by_hdr: dict[str, set[str]] = {h: set() for h in headers}
    direct_cu_by_hdr: dict[str, set[str]] = {h: set() for h in headers}
    direct_cpp_by_hdr: dict[str, set[str]] = {h: set() for h in headers}
    min_tu_depth: dict[str, int] = {}
    max_tu_depth: dict[str, int] = {}
    tu_bfs_parents: dict[str, dict[str, str | None]] = {}

    for tu_list, is_cuda in ((cuda_tus, True), (cpp_tus, False)):
        trans_map = trans_cu_by_hdr if is_cuda else trans_cpp_by_hdr
        direct_map = direct_cu_by_hdr if is_cuda else direct_cpp_by_hdr
        for tu in tu_list:
            dist: dict[str, int] = {tu: 0}
            parents: dict[str, str | None] = {tu: None}
            q_tu: deque[str] = deque([tu])
            while q_tu:
                cur = q_tu.popleft()
                d_next = dist[cur] + 1
                for nxt in direct_includes.get(cur, []):
                    if nxt not in dist:
                        dist[nxt] = d_next
                        parents[nxt] = cur
                        q_tu.append(nxt)
            if capture_parents:
                tu_bfs_parents[tu] = parents
            for node, depth in dist.items():
                if depth == 0 or node not in headers:
                    continue
                trans_map[node].add(tu)
                if depth == 1:
                    direct_map[node].add(tu)
                if node not in min_tu_depth or depth < min_tu_depth[node]:
                    min_tu_depth[node] = depth
                if node not in max_tu_depth or depth > max_tu_depth[node]:
                    max_tu_depth[node] = depth

    return (
        trans_cu_by_hdr,
        trans_cpp_by_hdr,
        direct_cu_by_hdr,
        direct_cpp_by_hdr,
        min_tu_depth,
        max_tu_depth,
        tu_bfs_parents,
    )


def _build_header_detail(
    header_query: str,
    headers: set[str],
    ranked_headers: list[dict[str, Any]],
    direct_includes: dict[str, list[str]],
    direct_dependents: dict[str, list[str]],
    header_trans_includes: dict[str, set[str]],
    trans_cu_by_hdr: dict[str, set[str]],
    trans_cpp_by_hdr: dict[str, set[str]],
    tu_bfs_parents: dict[str, dict[str, str | None]],
) -> dict[str, Any]:
    resolved_h = _resolve_header_query(header_query, headers)
    if resolved_h is None:
        return {
            "query": header_query,
            "found": False,
            "error": f"Header not found in src/ or tests/: {header_query}",
        }

    rev_visited = _collect_reachable_nodes(resolved_h, direct_dependents)
    rev_cu = sorted(trans_cu_by_hdr[resolved_h])
    rev_cpp = sorted(trans_cpp_by_hdr[resolved_h])
    cu_chains = {
        tu: _reconstruct_chain(tu_bfs_parents[tu], resolved_h)
        for tu in rev_cu
        if tu in tu_bfs_parents
    }
    cpp_chains = {
        tu: _reconstruct_chain(tu_bfs_parents[tu], resolved_h)
        for tu in rev_cpp[:15]
        if tu in tu_bfs_parents
    }

    metrics = next(item for item in ranked_headers if item["header"] == resolved_h)
    return {
        "query": header_query,
        "found": True,
        **metrics,
        "direct_includes": sorted(direct_includes[resolved_h]),
        "transitive_includes": sorted(header_trans_includes[resolved_h]),
        "direct_dependents": list(direct_dependents[resolved_h]),
        "reverse_dependents": {
            "cu_tus": rev_cu,
            "cpp_tus": rev_cpp,
            "headers": sorted(n for n in rev_visited if n in headers),
            "all": sorted(rev_visited),
        },
        "sample_include_chains": {
            "cu_tus": cu_chains,
            "cpp_tus": cpp_chains,
        },
    }


def analyze_include_fanout(
    root: Path,
    *,
    top: int = 25,
    header_query: str | None = None,
    cuda_weight: int = DEFAULT_CUDA_WEIGHT,
    include_tu_map: bool = False,
) -> dict[str, Any]:
    """Build local #include DAG across src/ and tests/, detect cycles, and rank header fan-out."""
    root_resolved = root.resolve()
    files_by_rel, headers, cuda_tus, cpp_tus = _discover_source_graph_files(root_resolved)
    all_nodes, direct_includes, direct_dependents, unresolved_includes = _build_local_include_graph(
        root_resolved, files_by_rel
    )

    sccs, scc_of = _tarjan_sccs(all_nodes, direct_includes)
    cycles, cycle_nodes = _find_cycles_in_sccs(sccs, direct_includes)
    include_depths = _compute_include_tree_depths(sccs, scc_of, direct_includes)
    header_trans_includes = {h: _collect_reachable_nodes(h, direct_includes) for h in sorted(headers)}

    (
        trans_cu_by_hdr,
        trans_cpp_by_hdr,
        direct_cu_by_hdr,
        direct_cpp_by_hdr,
        min_tu_depth,
        max_tu_depth,
        tu_bfs_parents,
    ) = _compute_tu_fanout(
        cuda_tus, cpp_tus, headers, direct_includes, header_query is not None
    )

    weight = max(1, int(cuda_weight))
    ranked_headers: list[dict[str, Any]] = []
    for h in sorted(headers):
        cu_cnt = len(trans_cu_by_hdr[h])
        cpp_cnt = len(trans_cpp_by_hdr[h])
        d_cu = len(direct_cu_by_hdr[h])
        d_cpp = len(direct_cpp_by_hdr[h])
        ranked_headers.append(
            {
                "header": h,
                "weighted_score": cu_cnt * weight + cpp_cnt,
                "cu_tu_count": cu_cnt,
                "cpp_tu_count": cpp_cnt,
                "total_tu_count": cu_cnt + cpp_cnt,
                "direct_cu_tu_count": d_cu,
                "direct_cpp_tu_count": d_cpp,
                "direct_tu_count": d_cu + d_cpp,
                "direct_includer_count": len(direct_dependents[h]),
                "direct_include_count": len(direct_includes[h]),
                "transitive_include_count": len(header_trans_includes[h]),
                "include_depth": include_depths.get(h, 0),
                "min_tu_depth": min_tu_depth.get(h, 0),
                "max_tu_depth": max_tu_depth.get(h, 0),
                "in_cycle": h in cycle_nodes,
            }
        )

    ranked_headers.sort(
        key=lambda item: (
            -item["weighted_score"],
            -item["cu_tu_count"],
            -item["cpp_tu_count"],
            -item["direct_includer_count"],
            item["header"],
        )
    )

    top_n = int(top)
    res: dict[str, Any] = {
        "root": str(root_resolved),
        "cuda_weight": weight,
        "cu_tu_total": len(cuda_tus),
        "cpp_tu_total": len(cpp_tus),
        "header_total": len(headers),
        "cycle_count": len(cycles),
        "cycles": cycles,
        "unresolved_local_include_count": len(unresolved_includes),
        "unresolved_local_includes": unresolved_includes[:25],
        "top_headers": ranked_headers[:top_n] if top_n > 0 else ranked_headers,
    }

    if include_tu_map:
        res["_header_tus"] = {
            h: sorted(trans_cu_by_hdr[h] | trans_cpp_by_hdr[h]) for h in headers
        }

    if header_query is not None:
        res["header_detail"] = _build_header_detail(
            header_query,
            headers,
            ranked_headers,
            direct_includes,
            direct_dependents,
            header_trans_includes,
            trans_cu_by_hdr,
            trans_cpp_by_hdr,
            tu_bfs_parents,
        )

    return res


def format_include_fanout_report(res: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"Include Fan-Out ({res['root']}): "
        f"{res['header_total']} headers, {res['cu_tu_total']} .cu TUs (weight={res['cuda_weight']}x), "
        f"{res['cpp_tu_total']} .cpp TUs, {res['cycle_count']} include cycle(s)"
    )

    if res.get("cycles"):
        lines.append("")
        lines.append("Include Cycles Detected:")
        for cyc in res["cycles"]:
            lines.append("  ! " + " -> ".join(cyc))

    top_headers = res.get("top_headers", [])
    if top_headers:
        lines.append("")
        lines.append(f"Top {len(top_headers)} Highest-Fanout Headers:")
        lines.append(
            f"  {'Score':>5s} {'CU':>3s} {'CPP':>4s} {'Dir':>4s} {'Dep':>4s} {'TDep':>4s} {'TUd':>4s} {'Cyc':>3s}  Header"
        )
        for h in top_headers:
            cyc_mark = "Y" if h["in_cycle"] else "-"
            lines.append(
                f"  {h['weighted_score']:5d} {h['cu_tu_count']:3d} {h['cpp_tu_count']:4d} "
                f"{h['direct_includer_count']:4d} {h['include_depth']:4d} "
                f"{h['transitive_include_count']:4d} {h['max_tu_depth']:4d} {cyc_mark:>3s}  {h['header']}"
            )

    detail = res.get("header_detail")
    if detail:
        lines.append("")
        if not detail.get("found"):
            lines.append(f"Header Lookup: {detail.get('error')}")
        else:
            rev = detail["reverse_dependents"]
            lines.append(
                f"Reverse Dependents for {detail['header']} "
                f"(score={detail['weighted_score']}, cu={detail['cu_tu_count']}, "
                f"cpp={detail['cpp_tu_count']}, depth={detail['include_depth']}):"
            )
            lines.append(f"  Direct dependents ({len(detail['direct_dependents'])}):")
            for d in detail["direct_dependents"]:
                lines.append(f"    - {d}")
            lines.append(f"  Transitive .cu TUs ({len(rev['cu_tus'])}):")
            for tu in rev["cu_tus"]:
                chain = detail["sample_include_chains"]["cu_tus"].get(tu)
                suffix = f"  [{' -> '.join(chain)}]" if chain else ""
                lines.append(f"    - {tu}{suffix}")
            lines.append(f"  Transitive .cpp TUs ({len(rev['cpp_tus'])}):")
            for tu in rev["cpp_tus"]:
                lines.append(f"    - {tu}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Combined summary report (`build_profiler.py summary`)
# ---------------------------------------------------------------------------


def _match_tu_times_from_ninja(
    ninja_entries: dict[str, dict[str, Any]],
    tu_rel: str,
) -> int:
    """Sum elapsed_ms of Ninja targets corresponding to a repo-relative TU path."""
    tu_low = tu_rel.replace("\\", "/").lower()
    total = 0
    for target, entry in ninja_entries.items():
        t_low = target.replace("\\", "/").lower()
        if t_low.endswith(tu_low + ".obj") or t_low.endswith(tu_low + ".o") or t_low.endswith("/" + tu_low):
            total += int(entry["elapsed_ms"])
    return total


def build_summary(
    root: Path,
    log_path: Path,
    *,
    top: int = 10,
    cuda_weight: int = DEFAULT_CUDA_WEIGHT,
) -> dict[str, Any]:
    root_resolved = root.resolve()
    if log_path.is_absolute():
        resolved_log = log_path
    else:
        cand = root_resolved / log_path
        resolved_log = cand if cand.is_file() else log_path

    ninja_raw_entries: dict[str, dict[str, Any]] = {}
    if resolved_log.is_file():
        log_text = resolved_log.read_text(encoding="utf-8", errors="replace")
        parsed_ninja = parse_ninja_log_text(log_text)
        ninja_res = _build_ninja_log_report(parsed_ninja, log_path=str(resolved_log), top=top)
        ninja_raw_entries = parsed_ninja["entries_by_target"]
    else:
        ninja_res = {
            "available": False,
            "log_path": str(resolved_log),
            "note": f"Ninja log not found at {resolved_log}",
            "slowest_targets": [],
            "breakdown": {},
        }

    fanout_res = analyze_include_fanout(
        root_resolved,
        top=top,
        cuda_weight=cuda_weight,
        include_tu_map=bool(ninja_raw_entries),
    )
    header_tus = fanout_res.pop("_header_tus", None)

    if ninja_raw_entries and header_tus:
        tu_time_cache: dict[str, int] = {}
        for h_item in fanout_res["top_headers"]:
            tus = header_tus.get(h_item["header"], [])
            est_ms = 0
            matched_tus = 0
            for tu in tus:
                if tu not in tu_time_cache:
                    tu_time_cache[tu] = _match_tu_times_from_ninja(ninja_raw_entries, tu)
                t_ms = tu_time_cache[tu]
                if t_ms > 0:
                    est_ms += t_ms
                    matched_tus += 1
            h_item["estimated_rebuild_ms"] = est_ms
            h_item["estimated_rebuild_s"] = round(est_ms / 1000.0, 3)
            h_item["matched_ninja_tus"] = matched_tus

    return {
        "root": str(root_resolved),
        "ninja_log": ninja_res,
        "include_fanout": fanout_res,
    }


def format_summary_report(res: dict[str, Any]) -> str:
    parts = [
        "=== Momonga Build & Include-Fanout Summary ===",
        "",
        format_ninja_log_report(res["ninja_log"]),
        "",
        format_include_fanout_report(res["include_fanout"]),
    ]
    top_headers = res["include_fanout"].get("top_headers", [])
    if any("estimated_rebuild_ms" in h for h in top_headers):
        parts.append("")
        parts.append("Estimated Rebuild Blast Radius (from .ninja_log):")
        for h in top_headers:
            if "estimated_rebuild_s" in h:
                parts.append(
                    f"  {h['estimated_rebuild_s']:8.3f}s ({h['matched_ninja_tus']:3d} matched TUs)  {h['header']}"
                )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ninja build-time and C++/CUDA #include fan-out profiler for Momonga."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ninja = sub.add_parser(
        "ninja-log",
        help="Parse Ninja v5/v6 .ninja_log, deduplicate to latest build, and rank slowest TUs.",
    )
    p_ninja.add_argument("--log", default=DEFAULT_NINJA_LOG, help="Path to Ninja .ninja_log file.")
    p_ninja.add_argument("--top", type=int, default=20, help="Number of slowest targets to display (0 = all).")
    p_ninja.add_argument("--filter", dest="target_filter", default=None, help="Regex filter on Ninja target paths.")
    p_ninja.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_inc = sub.add_parser(
        "include-fanout",
        help="Build transitive local #include DAG across src/ and tests/ and rank headers by CUDA/C++ TU fan-out.",
    )
    p_inc.add_argument("--root", default=".", help="Repository root containing src/ and tests/.")
    p_inc.add_argument("--top", type=int, default=25, help="Number of top headers to display (0 = all).")
    p_inc.add_argument("--header", default=None, help="Inspect reverse dependents and include chains for a specific header.")
    p_inc.add_argument(
        "--cuda-weight",
        type=int,
        default=DEFAULT_CUDA_WEIGHT,
        help="Weight multiplier for .cu TUs vs .cpp TUs (default: 5).",
    )
    p_inc.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_sum = sub.add_parser(
        "summary",
        help="Combined compact report of top slowest Ninja TUs and highest-fanout headers.",
    )
    p_sum.add_argument("--root", default=".", help="Repository root containing src/ and tests/.")
    p_sum.add_argument("--log", default=DEFAULT_NINJA_LOG, help="Path to Ninja .ninja_log file.")
    p_sum.add_argument("--top", type=int, default=10, help="Number of top items per section.")
    p_sum.add_argument("--cuda-weight", type=int, default=DEFAULT_CUDA_WEIGHT)
    p_sum.add_argument("--json", action="store_true", help="Emit JSON output.")

    args = parser.parse_args()
    try:
        if args.cmd == "ninja-log":
            res = analyze_ninja_log(
                Path(args.log),
                top=args.top,
                target_filter=args.target_filter,
            )
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(format_ninja_log_report(res))
            return 0

        if args.cmd == "include-fanout":
            res = analyze_include_fanout(
                Path(args.root),
                top=args.top,
                header_query=args.header,
                cuda_weight=args.cuda_weight,
            )
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(format_include_fanout_report(res))
            if args.header and not res.get("header_detail", {}).get("found", False):
                return 1
            return 0

        if args.cmd == "summary":
            res = build_summary(
                Path(args.root),
                Path(args.log),
                top=args.top,
                cuda_weight=args.cuda_weight,
            )
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(format_summary_report(res))
            return 0

        raise ValueError(f"Unknown subcommand: {args.cmd}")
    except Exception as exc:
        if getattr(args, "json", False):
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
