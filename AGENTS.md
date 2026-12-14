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
- After any edit to `src/` or `tests/`, run `powershell -ExecutionPolicy Bypass -File scripts/verify.ps1`.
- **Windows paths**: Python 3.14 is `C:\Users\jd537\AppData\Local\Python\bin\python.exe` (never invoke bare `python` — hits broken WindowsApps alias); MSVC is `"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"`.
- **Session pickup**: Check `docs/ROADMAP.md` for the next pending milestone/exit criteria and `decisions.tsv` for prior choices; append one `decisions.tsv` row per milestone or architectural change.

## Git, Worktree & PR Workflow (Overrides Beads Conservative Default)
- **Active git policy**: Opt out of the Beads conservative no-commit/no-push default for bead implementation work. Explicit user instructions ("do not commit", "do not push", etc.) still take precedence.
- **Worktrees & branching**:
  - Never commit directly to `main`.
  - If already running in a git worktree on a non-`main` branch (e.g. a T3 Code worktree thread), stay on that branch.
  - If on `main` in the primary checkout, create a branch named `bead/<id>-<short-slug>` before editing (or move into a worktree).
  - In a fresh worktree missing `third_party/`, run `powershell -ExecutionPolicy Bypass -File scripts/worktree_setup.ps1` (junctions `third_party/` and `assets/scenes/` from the primary checkout while keeping `build/` isolated; T3 Code runs this automatically via `Worktree Setup`).
  - Before deleting a worktree, run `powershell -ExecutionPolicy Bypass -File scripts/worktree_teardown.ps1` (unlinks NTFS junctions safely and stops processes launched from that worktree; T3 Code runs this automatically on settle). Never run `Remove-Item -Recurse` on a junction.
- **Completion, PR & Dolt sync**:
  - After `scripts/verify.ps1` passes, append a `decisions.tsv` row, close the bead (`bd close <id>`), and sync Beads with `bd dolt push`.
  - Commit the bead's scoped changes on the feature branch, push the branch to `origin`, and open a pull request against `main` (or the parent branch when stacking) using `pull_request_create` when available or `gh pr create` with the verification summary and `Closes #<issue>` (not `refs #<issue>`) for every resolved GitHub issue so merging bottom-up into `main` auto-closes them.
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

<!-- BEGIN BEADS CODEX SETUP: generated by bd setup codex -->
## Beads Issue Tracker

Use Beads (`bd`) for durable task tracking in repositories that include it. Use the `beads` skill at `.agents/skills/beads/SKILL.md` (project install) or `~/.agents/skills/beads/SKILL.md` (global install) for Beads workflow guidance, then use the `bd` CLI for issue operations.

### Quick Reference

```bash
bd ready                # Find available work
bd show <id>            # View issue details
bd update <id> --claim  # Claim work
bd close <id>           # Complete work
bd prime                # Refresh Beads context
```

### Rules

- Use `bd` for all task tracking; do not create markdown TODO lists.
- Run `bd prime` when Beads context is missing or stale. Codex 0.129.0+ can load Beads context automatically through native hooks; use `/hooks` to inspect or toggle them.
- Keep durable project facts in Beads via `bd remember` rather than in per-tool memory files, which fragment across accounts; per-operator preferences belong in your harness's own memory.

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.
<!-- END BEADS CODEX SETUP -->
