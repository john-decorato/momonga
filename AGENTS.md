# `Momonga` — Architecture Invariants & Workflow

PBRT v3/v4-inspired C++20 + CUDA 13.5 wavefront GPU path tracer targeting NVIDIA Ampere (`sm_86`, RTX 3080).

## Core Invariants
1. **Right-handed PBRT math**: Use `Point3f`/`Vec3f`/`Normal3f`/`Bounds3f`/`Ray`, watertight sheared ray-triangle intersection (Woop et al. 2013), and `OffsetRayOrigin(p, pError, n, w)` via `Gamma(n)` (no magic ray-offset epsilons). Guard PDF divisions, Fresnel discriminants, and BSDF samples so no `NaN`/`Inf` reaches `FilmBuffer`.
2. **Wavefront SoA pipeline**: Keep stages separated (no mega-kernel), store wavefront queues in coalesced SoA layouts, and partition shading by `MaterialCategory`.
3. **Dual backend parity**: Keep NVIDIA OptiX and Embree-built 8-wide CWBVH8 at numerical parity across geometry, motion blur, media, and curves/spheres.
4. **Dependencies & milestone proof**:
   - Before writing a custom binary codec/container parser (WebP, BasisU, OpenUSD, Draco, OCIO, etc.), check whether a permissive pinned third-party library belongs in `scripts/fetch_deps.py`.
   - Embed verified render PNGs/diff heatmaps in a user-facing artifact when reporting a rendering milestone.

## Verification & Toolchain
- **Fast inner loop**: Use `powershell -ExecutionPolicy Bypass -File scripts/dev.ps1 <build|test|sanitize|lint|format|clean-scratch>` (wraps MSVC `vcvars64.bat`, CUDA 13.5 PATH, `ptxas` watchdog, `compute-sanitizer`, and Python 3.14).
- **Completion gate**: After any edit to `src/` or `tests/`, run `powershell -ExecutionPolicy Bypass -File scripts/verify.ps1` (or `scripts/dev.ps1 verify`).
- **Windows paths**: Python 3.14 is `C:\Users\jd537\AppData\Local\Python\bin\python.exe` (never invoke bare `python` — hits broken WindowsApps alias); MSVC is `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"`.
- **Session pickup**: Check `docs/ROADMAP.md` for the next pending milestone/exit criteria and `decisions.tsv` for prior choices; append one `decisions.tsv` row per milestone or architectural change.

## Rule Enforcement Table

| Rule | Enforced By |
|---|---|
| Zero compiler warnings (`/W4 /WX`, NVCC) | `scripts/check_gpu_rules.py --check-warnings` |
| Zero FP64 / bare float literals, zero `virtual`/`std::function`/device heap, zero `--use_fast_math`, named-namespace `__global__`, checked `CUDA_CHECK` & `CUDA_CHECK_LAST` | `scripts/check_gpu_rules.py` |
| Zero `ptxas`/`cuobjdump` register spills across `momonga.exe` and `test_core.exe` | `scripts/check_gpu_rules.py --require-ptxas --ptxas-exe ...` |
| `static_assert` size/alignment, zero unwired fields, zero new `allow-host-only`, & zero-init `pad*` on all `alignas(16)` GPU structs | `scripts/check_gpu_rules.py` |
| Pointer-partitioned `WarpAtomicInc` (`__match_any_sync`) & canonical `PBRT_HD_NOINLINE`/FP16/sRGB/IO/`DecodeTangentNormalTexel` helpers | `src/gpu/wavefront_hit_shade.cuh` + `scripts/check_gpu_rules.py` |
| Disjoint typed `QmcDim1D`/`QmcDim2D` layout (`QmcPrimaryDims`/`QmcBounce`/`QmcEquiangular`/`QmcSss`/`QmcSmsDims`/`QmcRestirDims`) & no raw QMC dims in `src/gpu/` | Types + `static_assert` in `src/sampling/sampler.cuh` + `scripts/check_gpu_rules.py` |
| Sequenced mutating RNG calls & per-sample `sampleIdx` on stochastic/layered seeds | `scripts/check_gpu_rules.py` |
| OptiX/CWBVH8 `IsExtraPrimVisible`, `numPayloadValues`, named `optixTrace` SBT/ray constants, `bvh_common.cuh` sentinels, & `optix_programs.cu` `CMakeLists.txt` `DEPENDS` | `scripts/check_gpu_rules.py` + `optix_launch_params.cuh` + `bvh_common.cuh` |
| Cross-CTA `__threadfence()` + atomics L1 bypass (`__ldcg`/`__stcg`) & shadow-ray sidecar writes | `scripts/check_gpu_rules.py` |
| Structural `CliOptions` -> `LaunchOptions` -> `RenderSettings` composition & strict CLI enum rejection | Types + `scripts/check_gpu_rules.py` |
| `SceneData` parallel material encapsulation, merge coverage, `InvalidateMeshTopologyDerivedData`, & `AppendMaterialXResult` | `src/scene/scene.hpp` + `scripts/check_gpu_rules.py` |
| No unconditional `cudaStreamSynchronize` inside `EnqueueTileBounceRange` | `scripts/check_gpu_rules.py` |
| Direct-kernel `test_core` tests registered with `RunSanitized` (`--sanitizer-suite` memcheck+initcheck), no silent skips/unresolved AOV reads/orphan tests/gate-skirting, & valid `audit_test_signal.py` mutation anchors | `tests/test_harness.hpp` + `scripts/check_gpu_rules.py` + `scripts/audit_test_signal.py --fail-on-hazards` |
| Valid `decisions.tsv` formatting, no `refs/heads/origin/*` shadow branches, & no `CLAUDE.md` template stubs | `scripts/check_gpu_rules.py` |
| Chromatic visual diff gates (`--min-rmse`, `--max-psnr`) & degenerate all-black diff rejection | `.agents/skills/verify-momonga/scripts/verify_momonga.py` |
| `ast-grep` structural lint, diff-scoped `lizard -Eduplicate` clone gate, diff-scoped function length/complexity gate, & advisory high-water file-size ratchet | `sgconfig.yml` + `rules/ast-grep/` + `scripts/check_duplication.py --fail-on-clones` + `scripts/check_size_and_complexity.py --fail-on-complexity` |
| `clang-format`, cached parallel `clang-tidy` on `src/` & `tests/` (`WarningsAsErrors: '*'`, `tests/.clang-tidy`), `ptxas` watchdog, full host+GPU suites, & `compute-sanitizer` matrix | `scripts/verify.ps1` |

## Git, Worktree & PR Workflow (Overrides Beads Conservative Default)
- **Active git policy**: Opt out of the Beads conservative no-commit/no-push default for bead implementation work. Explicit user instructions ("do not commit", "do not push", etc.) still take precedence.
- **Worktrees & branching**:
  - Never commit directly to `main`.
  - If already running in a git worktree on a non-`main` branch (e.g. a T3 Code worktree thread), stay on that branch.
  - If on `main` in the primary checkout, create a branch named `bead/<id>-<short-slug>` before editing (or move into a worktree).
  - In a fresh worktree missing `third_party/`, run `powershell -ExecutionPolicy Bypass -File scripts/worktree_setup.ps1` (junctions `third_party/` and `assets/scenes/` from the primary checkout while keeping `build/` isolated; T3 Code runs this automatically via `Worktree Setup`).
  - Before deleting a worktree, run `powershell -ExecutionPolicy Bypass -File scripts/worktree_teardown.ps1` (unlinks NTFS junctions safely and stops processes launched from that worktree; T3 Code runs this automatically on settle). Never run `Remove-Item -Recurse` on a junction.
- **Completion, PR & Beads/GitHub sync**:
  - After `scripts/verify.ps1` passes, append a `decisions.tsv` row, close the bead (`bd close <id>`), and sync Dolt with `bd dolt push`.
  - Beads ↔ GitHub Issues reconciliation (`powershell -NoProfile -ExecutionPolicy Bypass -File scripts/beads_sync.ps1`) runs automatically when T3 Code settles a thread (`runOnSettle`), pushing unlinked/closed beads, closing beads auto-closed on GitHub, pulling unlinked open GitHub issues, and pushing Dolt (`refs/dolt/data`). Run it manually if working outside T3 settle.
  - Commit the bead's scoped changes on the feature branch, push the branch to `origin`, and open a pull request against `main` (or the parent branch when stacking) using `pull_request_create` when available or `gh pr create --body-file` (avoid inline PowerShell `--body "..."` quoting that can truncate footers) with the verification summary and `Closes #<issue>` (not `refs #<issue>`) for every resolved GitHub issue so merging bottom-up into `main` auto-closes them.
  - Leave the PR open for review unless explicitly asked to merge.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:6ffdf896 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for durable project facts — not per-tool memory files, which fragment across accounts; keep per-operator preferences in your harness's own memory

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   bd dolt push
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->
