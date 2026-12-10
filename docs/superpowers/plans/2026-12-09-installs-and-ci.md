# Installs and CI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** every repo installs one way and checks itself the same way, before a commit and on GitHub.

**Architecture:** one set of checks (ruff, ruff format, pyright over everything it should see, pytest) run by the same hooks before a commit and by the same CI job on GitHub in sigpipe, PAC, PACo and silex (synthlines ported into PAC's Modeling page, the user, 2026-12-09); one dev group; each README's install as a person runs it. Releasing sigpipe-core 0.3.0, the merges and the locks wait for the user's go after Fable's review.

**Tech Stack:** uv 0.10.9, GitHub Actions (actions/checkout v7, astral-sh/setup-uv v10.2.0, actions/setup-node v4 on Node 22), pre-commit (pre-commit-hooks v6.0.0, ruff-pre-commit v0.16.5), pyright, Rust for sigpipe's core.

**Spec:** `docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md`: "Order" (the 2026-12-07 order's fourth plan, "the installs and CI"), "SPECFEM2D's programs" (sigpipe's tests skip without SPECFEM2D), "Checks" (every repo's suite green, pyright 0, ruff clean).

## Global Constraints

- The same names, versions and commands in every repo; a repo's own job only where it has its own code (sigpipe's core and its Windows job, PAC's web pages, PACo's fast suite as a hook).
- No `uv sync`, `uv lock`, `uv add` or `uv pip install` before the user's OK: the local venvs hold the editable sigpipe and the unreleased sigpipe-core 0.3.0. A pyproject change that needs a new lock waits in the tree for Task 3.
- Commits local; nothing pushed, tagged or released before Fable's review and the user's go.
- CI builds no SPECFEM2D: sigpipe's tests skip without it (the spec); its validation stays the local check of `docs/specfem2d.md`.
- silex has no venv: its checks run on sigpipe's (`PYTHONPATH=src ../sigpipe/.venv/bin/python -m pytest tests`, `../sigpipe/.venv/bin/ruff`, `uvx pyright --pythonpath ../sigpipe/.venv/bin/python`); never `uv run` in it before Task 3.

## Review Focus

1. A fresh clone after Task 3: `uv sync --locked` must succeed, the lock matching the pyproject in every repo.
2. sigpipe's petro tests need keras and torch: CI installs its extras (torch from PyTorch's CPU index on Linux, as PAC takes it), or they fail there while passing locally.
3. silex's checks never ran: its `experiments/grand_est` scripts hold 48 ruff findings and 153 pyright errors (src, tests and scripts are clean), left out by a ruling.
4. PAC's pyright today checks `src` alone: tests and scripts named in its include may show errors nobody saw.
5. PACo's CI skips the tests that read the user's real lines (kept in no repository): still so.

---

### Task 1: One set of checks, before a commit and on GitHub (local)

**Files** (in each of sigpipe, PAC, PACo, silex):
- `.pre-commit-config.yaml` (silex's new);
- `.github/workflows/ci.yml` (silex's new);
- `pyproject.toml`: `[dependency-groups] dev`, `[tool.pyright] include`; sigpipe's `[tool.uv.sources]` torch;
- silex's `readme.md` renamed `README.md`, as every other repo's.

**Decisions:**
- Hooks, the same four repos over: pre-commit-hooks v6.0.0 (trailing-whitespace, end-of-file-fixer, check-yaml, check-toml, check-added-large-files, check-merge-conflict, mixed-line-ending), ruff-pre-commit v0.16.5 (ruff-check, ruff-format), and a local `pyright` hook, `entry: uv run pyright`, `language: system`, `pass_filenames: false`. PAC keeps its front end's hooks, PACo its fast suite.
- pyright's `include` names all a repo's Python a person runs (src, tests, scripts, experiments, sigpipe's `run.py` and `core/scripts`), so `uv run pyright` is the whole check, locally, in the hook and in CI.
- The dev group, the same four repos over: `pytest>=8`, `ruff==0.16.5` (the hooks' ruff, so that a commit, CI and a person's run format alike), `pyright>=1.1`, `pre-commit>=4`, plus what a repo's own suite needs (pytest-xdist where it runs in parallel, sigpipe's pytest-cov).
- CI, one job shape: `on: [push, pull_request]`; ubuntu-latest; checkout v7; setup-uv v10.2.0, `version: "0.10.9"`, `enable-cache: true`; then the steps Install `uv sync --locked` (sigpipe: `--all-extras`), Lint `uv run ruff check`, Format `uv run ruff format --check`, Types `uv run pyright`, Tests `uv run pytest`. sigpipe builds its core first (`uv pip install ./core`, its cargo fmt and clippy) and runs the steps with `--no-sync`, keeping its Windows job; PAC's web job (Node 22: `npm ci`, `npm run lint`, `npm run build`, `npm test`) stays its own.
- sigpipe takes torch from PyTorch's CPU index on Linux (`[tool.uv.sources]`, PAC's lines), so that its CI installs its extras without CUDA's 4 GB.

- [ ] **Step 1:** write the files above. silex's `experiments/grand_est` (the paper's scripts as they ran, never checked) is left out of its pyright include and its ruff, a comment saying so: a ruling the user may reverse (then they are fixed).
- [ ] **Step 2:** lint the workflows: `uvx --from actionlint-py actionlint` in each repo. Expected: no output.
- [ ] **Step 3:** run each repo's checks as its CI runs them, `--no-sync` (silex on sigpipe's venv; pyright by `--with pyright` or `uvx` until Task 3 installs the dev group), and `pre-commit run --all-files` with `UV_NO_SYNC=1`. Expected: ruff clean, pyright 0, the suites green, the hooks passing.
- [ ] **Step 4:** commit in each repo (`UV_NO_SYNC=1`, PAC and PACo with `SKIP=fast-tests`).

### Task 2: Each README's install, as a person runs it (local)

**Files:** the install section of each README (sigpipe, PAC, PACo, silex).

**Decisions:** one way, uv: clone, `uv sync` with the extras the repo needs, sigpipe from GitHub with it; SPECFEM2D by sigpipe's command where full waves are modeled (PAC, PACo), linking sigpipe's `docs/specfem2d.md`; PAC's torch on the CPU said once; a developer's hooks (`uv run pre-commit install`). Every command checked against the repo's pyproject.

- [ ] **Step 1:** write the sections.
- [ ] **Step 2:** check each command's flags and extras against its pyproject, and each link. Expected: every extra named exists, every path exists.
- [ ] **Step 3:** commit with Task 1's.

### Task 3: At the user's go, after Fable's review, in the order the locks depend on

Each lock is made on what is already merged: sigpipe's on sigpipe-core 0.3.0's published wheels, PACo's and silex's on sigpipe's merged `main`, PAC's on sigpipe's and PACo's merged `main`s (its `main` publishes `pac-backend:latest` from its lock). A git dependency's commit stays as locked until it is upgraded, hence `--upgrade-package`.

- [ ] **Step 1: sigpipe-core 0.3.0.** Push sigpipe's `agent/workflow`, tag its commit `core-v0.3.0` and push the tag; wait until `core-wheels.yml` has finished and sigpipe's index serves 0.3.0 (https://josecunhateixeira.github.io/sigpipe/simple/sigpipe-core/). Expected: the workflow green, 0.3.0's wheels and sdist listed; CI red on this push at `uv sync --locked` (the lock still on 0.2.0) until Step 2's lock, `main` untouched until then.
- [ ] **Step 2: sigpipe.** Copy the bundled Silex model in from a silex checkout (`uv run --no-sync python -m sigpipe.silex bundle ../silex`: sigpipe's git holds no copy, and its tests read it); `uv lock` (sigpipe-core 0.3.0 from the index); its checks as CI runs them; commit the lock, push, merge `agent/workflow` into `main`. Expected: CI green on `main`.
- [ ] **Step 3: PACo and silex,** each on sigpipe's merged `main`: `uv lock --upgrade-package sigpipe`, its checks, commit, push, merge. Expected: each lock's sigpipe source is `…/sigpipe#<sigpipe's main>`; CI green on each `main`.
- [ ] **Step 4: PAC, last,** on sigpipe's and PACo's merged `main`s: `uv lock --upgrade-package sigpipe --upgrade-package paco`, its checks, commit, push, merge. Expected: its lock's sigpipe and PACo sources are the two merged `main`s; CI green; the image published from that pair.
- [ ] **Step 5: the check.** In each repo's `uv.lock`, the commit after `#` in sigpipe's source (`grep -A2 '^name = "sigpipe"$' uv.lock`), and in PAC's in PACo's (`^name = "paco"$`), is the merged `main`'s (`git ls-remote https://github.com/JoseCunhaTeixeira/<repo> refs/heads/main`). Then restore the local venvs' editable installs where a sync replaced them.
- [ ] **Open, the user's word first:** a git install of sigpipe holds no bundled Silex model (its folder is untracked): PAC's image and the venvs of PAC, PACo and silex would need the same copy after installing sigpipe.
