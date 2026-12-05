# Step 0: the old workflow and agent out Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** PACo and PAC without the old workflow and agent (QC gates, autonomous mode, their evaluation, records and views), the new workflow, the synthetic library, PAC's pages and the chat working as before.

**Architecture:**
- The work is done in place on each repo's `agent/workflow` branch, executed from sigpipe's tree (the plans' home).
- What the new workflow and the synthetic library use of `paco.qc` moves into `paco.workflow` first (Task 1).
- Then PACo's old packages go, with their tests, scripts, docs and entry points (Task 2). The MCP server stays as the chat's frame, without tools; the new workflow's tools come in step 5.
- Then PAC: its chat without the old tools (Task 3), and its views without the old agent's records (Task 4).

**Tech Stack:** Python 3.14, pydantic, FastAPI, the mcp SDK, pytest (xdist in PACo), React + Vite + vitest (PAC's frontend), pyright, ruff.

**Spec:** `sigpipe/docs/superpowers/specs/2026-12-05-sigpipe-sdk-design.md` (Order, step 0; "Around sigpipe").

## Global Constraints

- sigpipe, synthlines and silex are unchanged.
- Commits are local, run with `UV_NO_SYNC=1` (`SKIP=fast-tests` in PACo), with no co-author line.
- pyright 0 and ruff clean in PACo and PAC.
- These keep working:
  - PAC's pages for processing, hand picking, the seismic and petrophysical inversions and visualization (gathers, spectra, chains, figures, sigpipe's measures);
  - the chat page (a conversation with the model);
  - PACo's workflow (`paco.workflow`) and synthetic library, scoring and yardstick.
- Nothing is spent on keeping a deleted part's behaviour: what only it used goes with it.

## Review Focus

1. A run the old agent made (its QC log, journal, studies) opened in Visualization. Expected: it opens, its cards without what the deleted readers gave, no error. Test: Task 4.
2. The origin of a window's picks the old agent made. Expected: sigpipe's rule (automatic, or by hand where PAC's pages changed it), with no QC log. Test: Task 4.
3. The chat with a server that has no tools. Expected: a message gets the model's answer, with no tool card, no scope offer and no error. Test: Task 3.
4. The workflow and yardstick numbers. Expected: lines 0 and 5 score as the baseline (`~/tmp/p3/before/paco/summary.json`). Test: Task 5.
5. The frontend after the endpoints go. Expected: no call to a removed path, the build and vitest green. Test: Task 4.

---

### Task 1: The new workflow's readers into `paco.workflow`

**Files:**
- Move: `PACo/src/paco/qc/images.py` → `src/paco/workflow/images.py`; `qc/reading.py` → `workflow/reading.py`; `qc/windows.py`'s functions into `workflow/windows.py`
- Move from `qc/segments.py`: `sized_slicing` into `workflow/windows.py`, its rules reduced to `SEGMENT_CROSSINGS = 10.0`
- Modify: `src/paco/synthetic/{scoring,yardstick}.py`, `scripts/*.py` importing them
- Test: `tests/test_qc_images.py`, `test_qc_reading.py`, `test_qc_windows.py` and `test_qc_segments.py`'s `sized_slicing` tests → `tests/workflow/test_workflow_images.py`, `test_workflow_reading.py`, `test_workflow_windows.py`

**Interfaces:**
- Produces:
  - `paco.workflow.images`: `WindowImage`, `window_image`, `from_dispersion_image`, `Stacking`, `ACTIVE_STACKINGS`, `PASSIVE_STACKINGS`;
  - `paco.workflow.reading`: `RidgeReading`, `read_ridge`, `choose_line_length`, `farthest_shot`, `nearest_shot`;
  - `paco.workflow.windows`: `ladder`, `with_shot_range`, `window_range`, `passive_active_range`, `sized_slicing(length, profile, vmin)`, `SEGMENT_CROSSINGS`.

- [ ] **Step 1:** Move the tests to their new names and import paths. Run `uv run --no-sync pytest tests/workflow -q -p no:cacheprovider -n 6`. Expected: FAIL (no module `paco.workflow.images`).
- [ ] **Step 2:** Move the code (`git mv` where a file moves whole). `sized_slicing` takes `vmin` and uses `SEGMENT_CROSSINGS`. Its docstrings name their new homes.
- [ ] **Step 3:** `uv run --no-sync pytest tests/workflow tests/synthetic -q -p no:cacheprovider -n 6`; pyright and ruff on PACo. Expected: pass; 0 errors.
- [ ] **Step 4: Commit:** "The new workflow's readers into paco.workflow: images, ridges, shot ranges, segment sizes".

Test: `uv run --no-sync pytest tests/workflow tests/synthetic -q -p no:cacheprovider -n 6`

---

### Task 2: PACo's old workflow and agent out

**Files:**
- Delete:
  - `src/paco/{qc,autonomous,evaluation,inversion,jobs,adaptive}/`, `choices.py`, `examples.py`, `call.py`, `inspection.py`, `quality.py`, `agent/terminal.py`, and each module only these use (pyright and the import graph find them);
  - their tests (`tests/test_qc*.py`, `tests/autonomous/`, the others importing them) and snapshots;
  - `docs/{agent,autonomous,qc_workflow}.md`, `docs/gates/`;
  - the scripts only they use.
- Modify:
  - `src/paco/server.py`: the frame only (settings, transport security, instructions, `main`), no tools;
  - `pyproject.toml`: `paco-agent`, `paco-evaluate`, `paco-replay`, `paco-call`, `paco-grid` gone;
  - `src/paco/prompts/`: the server's instructions without the old workflow;
  - `README.md`.
- Test: `tests/test_old_workflow_gone.py` (new)

**Interfaces:**
- Consumes: Task 1's modules.
- Produces: `paco.server.server`, a FastMCP with no tools, for PAC's chat; `paco.agent`, `paco.llm`, `paco.settings`, `paco.modes`, `paco.stopping` as today.

- [ ] **Step 1: The failing test:**

```python
OLD = ["paco.qc", "paco.autonomous", "paco.evaluation", "paco.inversion", "paco.jobs",
       "paco.choices", "paco.examples", "paco.call", "paco.inspection", "paco.quality"]

@pytest.mark.parametrize("name", OLD)
def test_the_old_workflow_is_gone(name):
    assert importlib.util.find_spec(name) is None

def test_the_chat_s_server_has_no_tools():
    assert asyncio.run(server.server.list_tools()) == []
```

Run it. Expected: FAIL (the modules are found).
- [ ] **Step 2:** Delete them, and trim the server, prompts, entry points and README.
- [ ] **Step 3:** `uv run --no-sync pytest -q -p no:cacheprovider -n 6`; pyright and ruff. Expected: pass; 0 errors.
- [ ] **Step 4: Commit:** "The old workflow and agent out: QC gates, autonomous mode, their evaluation; the server a frame for the chat".

Test: `uv run --no-sync pytest -q -p no:cacheprovider -n 6`

---

### Task 3: PAC's chat without the old tools

**Files:**
- Modify:
  - `PAC/src/masw/agent.py`: one mode, the agent on PACo's server (the autonomous mode's studies, tidying and image cache go);
  - `src/masw/assistant.py` and `src/masw/api/routers/agent.py`: no mode setting;
  - `frontend/src/AssistantSettings.tsx`, `components/assistantSettings.ts`: no mode choice.
- Test: PAC's chat tests (`tests/test_agent*.py`, `tests/test_assistant*.py`)

- [ ] **Step 1: The failing test:** `test_a_message_gets_the_model_s_answer_without_tools`: a session on a scripted model (the tests' fake) answers "hello" with the model's text; its transcript holds no tool step. Run. Expected: FAIL (the import of `paco.autonomous`).
- [ ] **Step 2:** Implement: `agent.py` on `paco.agent.Agent` and `paco.server.server` alone. The settings lose `mode`, and an old settings file holding it still reads (pydantic's extra ignored there, as today's `AssistantSettings` does for unknown keys, or the key dropped by the file's one reader).
- [ ] **Step 3:** `uv run --no-sync pytest -q -p no:cacheprovider`; pyright and ruff; `npm run build` and `npx vitest run` in `frontend`. Expected: pass; 0 errors.
- [ ] **Step 4: Commit:** "The chat on PACo's agent alone: one mode, no old tools".

Test: `uv run --no-sync pytest -q -p no:cacheprovider`

---

### Task 4: The old agent's records out of PAC's views

**Files:**
- Delete: `PAC/src/masw/io/quality/{history,journal,log,makers,options,tried,done}.py`
- Modify:
  - `io/history.py`, `io/pick_origin.py`: without the QC log;
  - `io/quality/{dispersion,inversion,petro,records,runs,sources,view}.py` and `api/routers/quality.py`: without what the deleted modules gave (who made a unit, what was tried, the gates' settings and verdicts), the `option_images` endpoint gone;
  - the frontend parts showing them (`components/viz/OptionImages.tsx` gone; the run card's and stages' made-by, tried and history parts).
- Test: PAC's quality and history tests, `tests/test_no_old_workflow.py` (new)

- [ ] **Step 1: The failing tests:**
  - `test_pac_imports_only_the_chat_from_paco`: every `paco` import in `src/masw` is one of `paco.agent`, `paco.llm`, `paco.settings`, `paco.modes`, `paco.stopping`, `paco.server`.
  - `test_a_run_the_old_agent_made_opens`: the run card and each stage's overview of a run folder holding a `qc_log.jsonl` and `studies/` answer without error.

  Run. Expected: FAIL (`paco.qc.log` imported).
- [ ] **Step 2:** Delete and trim. The pick origin is sigpipe's rule alone (automatic, or by hand where PAC's pages changed it).
- [ ] **Step 3:** `uv run --no-sync pytest -q -p no:cacheprovider`; pyright and ruff; `npm run build`, `npx vitest run`, and `grep -rn "option_images" frontend/src` empty. Expected: pass; 0 errors; no match.
- [ ] **Step 4: Commit:** "PAC's views without the old agent's records: its log, journal, trials, makers and verdicts".

Test: `uv run --no-sync pytest -q -p no:cacheprovider`

---

### Task 5: The same results

- [ ] **Step 1:** In PACo, `scripts/workflow_scores.py ~/tmp/p3/step0/paco --lines 0,5 --workers 6`. Expected: `summary.json` equal to `~/tmp/p3/before/paco/summary.json` but its times.
- [ ] **Step 2:** PAC's API answers on `~/tmp/p3/before/output`, every endpoint `pac.py` dumps but the quality cards and overviews, compared with `same_api.py`. Expected: no difference.
- [ ] **Step 3:** The old runs listed and opened through PAC's API (`load_runs.py`, moved to PAC's scripts if it used PACo's old modules). Expected: every run opens.

Test: `diff <(jq -S 'del(..|.seconds?)' ~/tmp/p3/before/paco/summary.json) <(jq -S 'del(..|.seconds?)' ~/tmp/p3/step0/paco/summary.json)`

---

### Task 6: The record

- [ ] **Step 1:** Bring `PAC/TASKS.md`, `REPOS.md` and `GATES.md` up to date (the gates gone with the old workflow; the measures' limits come back with the agent in step 5).
- [ ] **Step 2:** The final self-review of PACo's and PAC's ranges (code-reviewer.md, no subagents); its fixes RED then GREEN.
- [ ] **Step 3:** Clean the suites' temp files; check `df`.

Test: `cd /home/josty/Documents/Work/code/PACo && UV_NO_SYNC=1 uv run --no-sync pytest -q -p no:cacheprovider -n 6 && cd ../PAC && UV_NO_SYNC=1 uv run --no-sync pytest -q -p no:cacheprovider`
