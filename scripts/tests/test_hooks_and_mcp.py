#!/usr/bin/env python3
"""Unit and integration tests for worktree-safe MCP server and cross-harness post-edit hooks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
TOOLS_DIR = SCRIPTS_DIR / "tools"

for _p in (str(SCRIPTS_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hook_post_edit  # noqa: E402
import pbrt_mcp_server  # noqa: E402


class TestHookPostEdit(unittest.TestCase):
    def test_extract_antigravity_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "src" / "sample.cu"
            p_upper = {"toolCall": {"name": "edit_file", "args": {"Path": str(target)}}}
            p_lower = {"toolCall": {"name": "write_file", "args": {"path": str(target)}}}

            self.assertEqual(hook_post_edit.detect_harness(p_upper), "antigravity")
            self.assertEqual(hook_post_edit.extract_edited_files(p_upper), [target.resolve()])
            self.assertEqual(hook_post_edit.extract_edited_files(p_lower), [target.resolve()])

            out = hook_post_edit.format_hook_output("antigravity", ["msg1", "msg2"])
            self.assertEqual(out, {"overwriteResult": "msg1\nmsg2"})
            self.assertEqual(hook_post_edit.format_hook_output("antigravity", []), {})

    def test_extract_claude_code_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "src" / "kernel.cuh"
            p_abs = {
                "hook_event_name": "PostToolUse",
                "tool_name": "Edit",
                "cwd": str(root),
                "tool_input": {"file_path": str(target)},
            }
            p_rel = {
                "hook_event_name": "PostToolUse",
                "tool_name": "Write",
                "cwd": str(root),
                "tool_input": {"path": "src/kernel.cuh"},
            }

            self.assertEqual(hook_post_edit.detect_harness(p_abs), "claude_codex")
            self.assertEqual(hook_post_edit.extract_edited_files(p_abs), [target.resolve()])
            self.assertEqual(hook_post_edit.extract_edited_files(p_rel), [target.resolve()])

            out = hook_post_edit.format_hook_output("claude_codex", ["lint failure"])
            self.assertEqual(
                out,
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PostToolUse",
                        "additionalContext": "lint failure",
                    }
                },
            )

    def test_extract_codex_payloads_including_apply_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f1 = root / "src" / "a.cpp"
            f2 = root / "tests" / "b.cpp"
            p_write = {
                "hook_event_name": "PostToolUse",
                "tool_name": "Write",
                "cwd": str(root),
                "tool_input": {"file_path": "src/a.cpp"},
            }
            p_patch = {
                "hook_event_name": "PostToolUse",
                "tool_name": "apply_patch",
                "cwd": str(root),
                "tool_input": {
                    "input": (
                        "*** Begin Patch\n"
                        "*** Update File: src/a.cpp\n"
                        "@@\n+int x = 1;\n"
                        "*** Add File: tests/b.cpp\n"
                        "+int y = 2;\n"
                        "*** End Patch\n"
                    )
                },
            }

            self.assertEqual(hook_post_edit.detect_harness(p_write), "claude_codex")
            self.assertEqual(hook_post_edit.extract_edited_files(p_write), [f1.resolve()])
            self.assertEqual(
                hook_post_edit.extract_edited_files(p_patch),
                [f1.resolve(), f2.resolve()],
            )

    def test_extract_cursor_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f1 = root / "src" / "a.cu"
            f2 = root / "src" / "b.cuh"

            p_file = {"file_path": str(f1), "edits": [{"old_string": "a", "new_string": "b"}]}
            p_path = {"path": "src/a.cu", "workspace_roots": [str(root)]}
            p_edits = {
                "workspace_roots": [str(root)],
                "edits": [{"file_path": "src/a.cu"}, {"path": "src/b.cuh"}],
            }

            self.assertEqual(hook_post_edit.detect_harness(p_file), "cursor")
            self.assertEqual(hook_post_edit.extract_edited_files(p_file), [f1.resolve()])
            self.assertEqual(hook_post_edit.extract_edited_files(p_path), [f1.resolve()])
            self.assertEqual(
                hook_post_edit.extract_edited_files(p_edits),
                [f1.resolve(), f2.resolve()],
            )

            out = hook_post_edit.format_hook_output("cursor", ["ast-grep hit"])
            self.assertEqual(
                out,
                {"additional_context": "ast-grep hit", "systemMessage": "ast-grep hit"},
            )

    def test_worktree_git_file_root_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Parent has a real .git directory, nested worktree has a .git regular file.
            (base / ".git").mkdir()
            wt = base / "worktrees" / "wt-1"
            nested_src = wt / "src" / "gpu"
            nested_src.mkdir(parents=True)
            (wt / ".git").write_text("gitdir: ../../.git/worktrees/wt-1\n", encoding="utf-8")
            edited = nested_src / "kernel.cu"
            edited.write_text("int main() { return 0; }\n", encoding="utf-8")

            discovered = hook_post_edit.find_repo_root(edited)
            self.assertEqual(discovered, wt.resolve())
            self.assertTrue(hook_post_edit.is_checked_source_file(edited, discovered))

            # File under third_party/*/src should NOT be treated as checked project source.
            tp_file = wt / "third_party" / "lib" / "src" / "vendor.cpp"
            tp_file.parent.mkdir(parents=True)
            tp_file.write_text("int vendor() { return 0; }\n", encoding="utf-8")
            self.assertFalse(hook_post_edit.is_checked_source_file(tp_file, discovered))

    def test_non_cpp_early_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            (wt / ".git").write_text("gitdir: /fake/gitdir\n", encoding="utf-8")
            py_file = wt / "src" / "helper.py"
            py_file.parent.mkdir(parents=True)
            py_file.write_text("print('hi')\n", encoding="utf-8")
            md_file = wt / "README.md"
            md_file.write_text("# doc\n", encoding="utf-8")

            with mock.patch.object(hook_post_edit, "check_edited_file") as mock_check:
                self.assertEqual(
                    hook_post_edit.process_payload(
                        {"toolCall": {"args": {"Path": str(py_file)}}}
                    ),
                    {},
                )
                self.assertEqual(
                    hook_post_edit.process_payload({"file_path": str(md_file)}),
                    {},
                )
                self.assertEqual(
                    hook_post_edit.process_payload(
                        {"tool_input": {"file_path": str(wt / "src" / "does_not_exist.cu")}}
                    ),
                    {},
                )
                mock_check.assert_not_called()

    def test_end_to_end_worktree_lint_and_ast_grep_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            (wt / ".git").write_text("gitdir: /fake/worktree\n", encoding="utf-8")
            (wt / "rules" / "ast-grep").mkdir(parents=True)
            (wt / "src" / "gpu").mkdir(parents=True)
            (wt / "sgconfig.yml").write_text(
                'ruleDirs:\n  - rules/ast-grep\nlanguageGlobs:\n  cpp:\n    - "*.cu"\n    - "*.cuh"\n',
                encoding="utf-8",
            )
            (wt / "rules" / "ast-grep" / "no-fn.yml").write_text(
                "id: src-no-std-function-in-cuh\n"
                "language: cpp\n"
                "severity: error\n"
                "files:\n"
                '  - "src/**/*.cuh"\n'
                'message: "std::function is forbidden inside CUDA headers."\n'
                "rule:\n"
                "  pattern: std::function<$T>\n",
                encoding="utf-8",
            )
            bad_cuh = wt / "src" / "gpu" / "bad.cuh"
            bad_cuh.write_text(
                "#pragma once\n"
                "void bad_fn() {\n"
                "    double x = 0.5;\n"
                "    std::function<void()> cb;\n"
                "}\n",
                encoding="utf-8",
            )

            claude_payload = {
                "hook_event_name": "PostToolUse",
                "tool_name": "Write",
                "cwd": str(wt),
                "tool_input": {"file_path": "src/gpu/bad.cuh"},
            }
            proc = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "hook_post_edit.py")],
                input=json.dumps(claude_payload),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            parsed = json.loads(proc.stdout)
            ctx = parsed.get("hookSpecificOutput", {}).get("additionalContext", "")
            self.assertIn("[GPU LINT VIOLATION]", ctx)
            if hook_post_edit.find_ast_grep():
                self.assertIn("[AST-GREP VIOLATION]", ctx)
                self.assertIn("src-no-std-function-in-cuh", ctx)

            # Clean C++ file should produce empty JSON {}.
            clean_cpp = wt / "src" / "clean.cpp"
            clean_cpp.write_text("int add_ints(int a, int b) { return a + b; }\n", encoding="utf-8")
            proc_clean = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "hook_post_edit.py")],
                input=json.dumps({"file_path": str(clean_cpp)}),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_clean.returncode, 0, msg=proc_clean.stderr)
            self.assertEqual(json.loads(proc_clean.stdout), {})


class TestPbrtMcpServer(unittest.TestCase):
    def test_dynamic_workspace_resolution_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            explicit_wt = root / "explicit_wt"
            env_wt = root / "env_wt"
            cwd_wt = root / "cwd_wt"
            cwd_sub = cwd_wt / "src" / "gpu"
            no_git = root / "no_git_dir"
            for d in (explicit_wt, env_wt, cwd_sub, no_git):
                d.mkdir(parents=True)
            # Simulate git worktree .git file in cwd_wt.
            (cwd_wt / ".git").write_text("gitdir: /fake/worktree\n", encoding="utf-8")

            # 1. Explicit workspace arg takes highest precedence.
            with mock.patch.dict(os.environ, {"PBRT_WORKSPACE_ROOT": str(env_wt)}, clear=False):
                self.assertEqual(
                    pbrt_mcp_server.resolve_workspace_root(str(explicit_wt)),
                    explicit_wt.resolve(),
                )
                # 2. PBRT_WORKSPACE_ROOT env takes precedence when explicit arg omitted.
                self.assertEqual(
                    pbrt_mcp_server.resolve_workspace_root(None),
                    env_wt.resolve(),
                )

            # 3. Path.cwd() git top-level (via worktree .git file) beats script fallback.
            env_clean = {k: v for k, v in os.environ.items() if k != "PBRT_WORKSPACE_ROOT"}
            with mock.patch.dict(os.environ, env_clean, clear=True):
                with mock.patch.object(Path, "cwd", return_value=cwd_sub):
                    self.assertEqual(
                        pbrt_mcp_server.resolve_workspace_root(None),
                        cwd_wt.resolve(),
                    )
                # 4. Fallback to script repo root when outside any git repository.
                with mock.patch.object(Path, "cwd", return_value=no_git):
                    with mock.patch.object(pbrt_mcp_server, "find_git_toplevel", return_value=None):
                        self.assertEqual(
                            pbrt_mcp_server.resolve_workspace_root(None),
                            pbrt_mcp_server.DEFAULT_REPO_ROOT,
                        )

    def test_tools_list_jsonrpc_schema_validity(self) -> None:
        init_resp = pbrt_mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init_resp)
        assert init_resp is not None
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "pbrt-dev-tools-mcp")

        list_resp = pbrt_mcp_server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        self.assertIsNotNone(list_resp)
        assert list_resp is not None
        tools = list_resp["result"]["tools"]
        names = {t["name"] for t in tools}

        expected_tools = {
            "code_search",
            "find_files",
            "symbol_lookup",
            "build_and_test",
            "git_summary",
            "inspect_render",
            "diff_renders",
            "check_pbrt_scene",
            "profile_gpu",
            "run_ast_grep",
            "check_duplication",
            "run_clang_tidy",
        }
        self.assertEqual(names, expected_tools)
        self.assertEqual(set(pbrt_mcp_server.TOOL_HANDLERS.keys()), expected_tools)

        for tool in tools:
            self.assertIsInstance(tool["description"], str)
            self.assertTrue(tool["description"].strip())
            schema = tool["inputSchema"]
            self.assertEqual(schema["type"], "object")
            props = schema["properties"]
            self.assertIsInstance(props, dict)
            self.assertIn("workspace", props, msg=f"Tool {tool['name']} missing workspace parameter")
            self.assertEqual(props["workspace"]["type"], "string")
            for req in schema.get("required", []):
                self.assertIn(req, props, msg=f"Required arg '{req}' missing in {tool['name']} properties")

        build_schema = next(t for t in tools if t["name"] == "build_and_test")["inputSchema"]["properties"]
        self.assertEqual(build_schema["target"]["enum"], ["all", "test_host", "test_core", "momonga"])
        self.assertIn("test_filter", build_schema)
        self.assertIn("skip_tests", build_schema)

    def test_code_search_and_find_files_respect_workspace_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            src_dir = wt / "src"
            src_dir.mkdir()
            (src_dir / "worktree_probe.cu").write_text("// UNIQUE_WORKTREE_MARKER_42\n", encoding="utf-8")

            found = pbrt_mcp_server.tool_find_files({"workspace": str(wt), "extension": "cu"})
            self.assertEqual(Path(found["workspace"]), wt.resolve())
            self.assertEqual(found["files"], ["src/worktree_probe.cu"])

            hits = pbrt_mcp_server.tool_code_search(
                {"workspace": str(wt), "query": "UNIQUE_WORKTREE_MARKER_42", "fixed_strings": True}
            )
            self.assertEqual(Path(hits["workspace"]), wt.resolve())
            self.assertEqual(hits["total_lines"], 1)
            self.assertIn("UNIQUE_WORKTREE_MARKER_42", hits["results"][0])

    def test_run_ast_grep_handler_clean_and_violation(self) -> None:
        if not pbrt_mcp_server.find_cli_binary("ast-grep"):
            self.skipTest("ast-grep binary not installed")

        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            (wt / "rules" / "ast-grep").mkdir(parents=True)
            (wt / "src").mkdir()
            (wt / "tests").mkdir()
            (wt / "sgconfig.yml").write_text(
                'ruleDirs:\n  - rules/ast-grep\nlanguageGlobs:\n  cpp:\n    - "*.cu"\n    - "*.cuh"\n',
                encoding="utf-8",
            )
            (wt / "rules" / "ast-grep" / "no-fn.yml").write_text(
                "id: src-no-std-function-in-cuh\n"
                "language: cpp\n"
                "severity: error\n"
                "files:\n"
                '  - "src/**/*.cuh"\n'
                'message: "std::function forbidden"\n'
                "rule:\n"
                "  pattern: std::function<$T>\n",
                encoding="utf-8",
            )
            cuh = wt / "src" / "ok.cuh"
            cuh.write_text("int ok(int x) { return x + 1; }\n", encoding="utf-8")

            res_clean = pbrt_mcp_server.tool_run_ast_grep({"workspace": str(wt)})
            self.assertTrue(res_clean["ok"])
            self.assertEqual(res_clean["exit_code"], 0)
            self.assertEqual(res_clean["match_count"], 0)
            self.assertEqual(res_clean["matches"], [])

            bad = wt / "src" / "bad.cuh"
            bad.write_text("void f() { std::function<void()> g; }\n", encoding="utf-8")
            res_bad = pbrt_mcp_server.tool_run_ast_grep({"workspace": str(wt), "path": "src"})
            self.assertFalse(res_bad["ok"])
            self.assertEqual(res_bad["exit_code"], 1)
            self.assertEqual(res_bad["match_count"], 1)
            m = res_bad["matches"][0]
            self.assertEqual(m["file"], "src/bad.cuh")
            self.assertEqual(m["line"], 1)
            self.assertEqual(m["rule_id"], "src-no-std-function-in-cuh")
            self.assertEqual(m["severity"], "error")

    def test_check_duplication_handler_parsing_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            fake_ok = subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout="check_duplication: OK (diff 'main' (1 changed, 2 scanned), 0 clone clusters >= 12 effective lines)\n",
                stderr="",
            )
            with mock.patch.object(pbrt_mcp_server.subprocess, "run", return_value=fake_ok) as m_run:
                res = pbrt_mcp_server.tool_check_duplication({"workspace": str(wt), "base_ref": "main"})
                cmd = m_run.call_args[0][0]
                self.assertIn("--root", cmd)
                self.assertIn(str(wt.resolve()), cmd)
                self.assertIn("--fail-on-clones", cmd)
                self.assertIn("--diff-base", cmd)
                self.assertIn("main", cmd)
                self.assertTrue(res["ok"])
                self.assertEqual(res["exit_code"], 0)
                self.assertEqual(res["clone_cluster_count"], 0)

            fake_fail = subprocess.CompletedProcess(
                args=[],
                returncode=1,
                stdout=(
                    "check_duplication: FOUND 1 clone cluster(s) >= 12 effective lines (diff 'HEAD' (1 changed, 2 scanned)):\n"
                    "  Clone cluster #1 (~14 effective lines):\n"
                    "    src/a.cpp:10-25 (16 lines) [modified]\n"
                    "    src/b.cpp:40-55 (16 lines)\n"
                ),
                stderr="",
            )
            with mock.patch.object(pbrt_mcp_server.subprocess, "run", return_value=fake_fail):
                res_fail = pbrt_mcp_server.tool_check_duplication({"workspace": str(wt)})
                self.assertFalse(res_fail["ok"])
                self.assertEqual(res_fail["exit_code"], 1)
                self.assertEqual(res_fail["clone_cluster_count"], 1)
                self.assertEqual(res_fail["clusters"][0]["effective_lines"], 14)
                self.assertEqual(len(res_fail["clusters"][0]["spans"]), 2)
                self.assertTrue(res_fail["clusters"][0]["spans"][0]["modified"])
                self.assertFalse(res_fail["clusters"][0]["spans"][1]["modified"])

    def test_run_clang_tidy_handler_parsing_and_files_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            fake_ok = subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout="clang-tidy: OK (2 files, 1 checked, 1 cached, 8 jobs, 0.42s)\n",
                stderr="",
            )
            with mock.patch.object(pbrt_mcp_server.subprocess, "run", return_value=fake_ok) as m_run:
                res = pbrt_mcp_server.tool_run_clang_tidy(
                    {"workspace": str(wt), "files": ["src/a.cpp", "src/b.cpp"]}
                )
                cmd = m_run.call_args[0][0]
                self.assertIn("--root", cmd)
                self.assertIn("--files", cmd)
                self.assertIn("src/a.cpp", cmd)
                self.assertTrue(res["ok"])
                self.assertEqual(res["files_total"], 2)
                self.assertEqual(res["files_checked"], 1)
                self.assertEqual(res["files_cached"], 1)

    def test_build_and_test_target_filter_and_skip_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wt = Path(tmp)
            build_dir = wt / "build"
            build_dir.mkdir()
            (build_dir / "build.log").write_text("build ok\n", encoding="utf-8")
            host_exe = build_dir / ("test_host.exe" if os.name == "nt" else "test_host")
            core_exe = build_dir / ("test_core.exe" if os.name == "nt" else "test_core")
            host_exe.write_text("", encoding="utf-8")
            core_exe.write_text("", encoding="utf-8")

            invoked_cmds: list[list[str]] = []

            def fake_subproc(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
                invoked_cmds.append(list(cmd))
                exe_name = Path(cmd[0]).name.lower()
                if exe_name.startswith("test_host"):
                    if "--filter" in cmd:
                        return subprocess.CompletedProcess(
                            cmd, 2, "Summary: passed=1, failed=0, filtered_out=9\n", ""
                        )
                    return subprocess.CompletedProcess(cmd, 0, "Summary: passed=10, failed=0, filtered_out=0\n", "")
                if exe_name.startswith("test_core"):
                    return subprocess.CompletedProcess(cmd, 0, "Summary: passed=5, failed=0, filtered_out=0\n", "")
                return subprocess.CompletedProcess(cmd, 0, "{}", "")

            with (
                mock.patch.object(
                    pbrt_mcp_server._toolchain,
                    "run_build_with_ptxas_watchdog",
                    return_value=(0, "", "", None),
                ) as m_build,
                mock.patch.object(pbrt_mcp_server.subprocess, "run", side_effect=fake_subproc),
            ):
                # target=test_host with test_filter
                res_filt = pbrt_mcp_server.tool_build_and_test(
                    {"workspace": str(wt), "target": "test_host", "test_filter": "Math"}
                )
                self.assertIn("--target test_host", m_build.call_args[0][0])
                self.assertTrue(res_filt["build_ok"])
                self.assertTrue(res_filt["host_tests_ok"])
                self.assertTrue(res_filt["tests_ok"])
                self.assertTrue(res_filt["filtered"])
                self.assertFalse(res_filt["full_suite_passed"])
                self.assertEqual(res_filt["host_exit_code"], 2)
                self.assertNotIn("gpu_tests_ok", res_filt)
                self.assertTrue(any("--filter" in c and "Math" in c for c in invoked_cmds))

                # skip_tests=True
                invoked_cmds.clear()
                res_skip = pbrt_mcp_server.tool_build_and_test(
                    {"workspace": str(wt), "target": "all", "skip_tests": True}
                )
                self.assertTrue(res_skip["tests_skipped"])
                self.assertFalse(any(Path(c[0]).name.lower().startswith("test_") for c in invoked_cmds))

            with self.assertRaises(ValueError):
                pbrt_mcp_server.tool_build_and_test({"workspace": str(wt), "target": "invalid_target"})


class TestHarnessConfigs(unittest.TestCase):
    def _load_json(self, rel_path: str) -> dict:
        p = REPO_ROOT / rel_path
        self.assertTrue(p.is_file(), msg=f"Missing config file: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)
        return data

    def test_agents_hooks_json(self) -> None:
        cfg = self._load_json(".agents/hooks.json")
        entries = cfg["gpu-lint-and-format"]["PostToolUse"]
        self.assertTrue(entries)
        cmd = entries[0]["hooks"][0]["command"]
        self.assertNotIn("..\\scripts\\hook_post_edit.py", cmd)
        self.assertIn("hook_post_edit.py", cmd)

        # Verify command executes cleanly from both repo root and .agents/
        for cwd in (REPO_ROOT, REPO_ROOT / ".agents"):
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(cwd),
                input="{}",
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"cwd={cwd} stderr={proc.stderr}")
            self.assertEqual(json.loads(proc.stdout), {})

    def test_claude_settings_json(self) -> None:
        cfg = self._load_json(".claude/settings.json")
        hooks = cfg["hooks"]
        # Preserve bd SessionStart hook
        session_cmds = [h["command"] for g in hooks["SessionStart"] for h in g["hooks"]]
        self.assertIn("bd prime --hook-json", session_cmds)
        # Wire hook_post_edit.py in PostToolUse
        post_cmds = [h["command"] for g in hooks["PostToolUse"] for h in g["hooks"]]
        self.assertTrue(any("hook_post_edit.py" in c for c in post_cmds))

    def test_codex_hooks_json(self) -> None:
        cfg = self._load_json(".codex/hooks.json")
        hooks = cfg["hooks"]
        for event, expected_cmd in (
            ("PostCompact", "bd codex-hook PostCompact"),
            ("PreCompact", "bd codex-hook PreCompact"),
            ("SessionStart", "bd codex-hook SessionStart"),
            ("UserPromptSubmit", "bd codex-hook UserPromptSubmit"),
        ):
            cmds = [h["command"] for g in hooks[event] for h in g["hooks"]]
            self.assertIn(expected_cmd, cmds)
        post_cmds = [h["command"] for g in hooks["PostToolUse"] for h in g["hooks"]]
        self.assertTrue(any("hook_post_edit.py" in c for c in post_cmds))

    def test_cursor_hooks_json(self) -> None:
        cfg = self._load_json(".cursor/hooks.json")
        self.assertEqual(cfg["version"], 1)
        hooks = cfg["hooks"]
        for event, expected_cmd in (
            ("postToolUse", "bd cursor-hook postToolUse"),
            ("preCompact", "bd cursor-hook preCompact"),
            ("sessionStart", "bd cursor-hook sessionStart"),
        ):
            cmds = [entry["command"] for entry in hooks[event]]
            self.assertIn(expected_cmd, cmds)
        after_edit_cmds = [entry["command"] for entry in hooks["afterFileEdit"]]
        self.assertTrue(any("hook_post_edit.py" in c for c in after_edit_cmds))

    def test_mcp_config_json_dynamic_and_runnable(self) -> None:
        cfg = self._load_json(".agents/plugins/pbrt-dev-tools/mcp_config.json")
        srv = cfg["mcpServers"]["pbrt-dev-tools-mcp"]
        env_map = srv.get("env", {})
        self.assertNotIn("PBRT_WORKSPACE_ROOT", env_map)
        serialized = json.dumps(cfg)
        self.assertNotIn("Projects\\\\pbrt-wavefront", serialized)
        self.assertNotIn("Projects/pbrt-wavefront", serialized)

        # Smoke-launch the configured server from both repo root and the plugin directory.
        reqs = (
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            + "\n"
        )
        plugin_dir = REPO_ROOT / ".agents" / "plugins" / "pbrt-dev-tools"
        for cwd in (REPO_ROOT, plugin_dir):
            run_env = {k: v for k, v in os.environ.items() if k != "PBRT_WORKSPACE_ROOT"}
            run_env.update(env_map)
            proc = subprocess.run(
                [srv["command"], *srv["args"]],
                cwd=str(cwd),
                env=run_env,
                input=reqs,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"cwd={cwd} stderr={proc.stderr}")
            lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["id"], 1)
            tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
            self.assertTrue({"run_ast_grep", "check_duplication", "run_clang_tidy"}.issubset(tool_names))


if __name__ == "__main__":
    unittest.main()
