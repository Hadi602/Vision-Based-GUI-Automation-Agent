# Vision-Based GUI Automation Agent

A narrow, **honestly-measured** agent that drives a small set of desktop
applications on a fixed task suite using a **perceive → plan → act → verify**
loop. It looks at the screen (no accessibility tree, no DOM), decides one
action at a time with a vision-language model, executes it, and — the part
that actually matters — **verifies the result before moving on.**

The headline is not "it automates the desktop." Plenty of demos do that. The
headline is that the reliability layer is **measured against a baseline**, and
the measurement is the deliverable:

| configuration | ground-truth success | false-success† | avg steps |
|---|---:|---:|---:|
| **full agent** (verify + replan) | **85%** | **0%** | 3.9 |
| no-verification baseline | 57% | 43% | 3.9 |

<sub>†*false-success* = runs the agent **claimed** it finished but that
ground-truth state says it did not. Reproduce: `python -m eval.run_eval --trials 25`.</sub>

Without verification, **43% of "successful" runs are lying.** That single
number is the reason this project exists.

---

## Why this is built the way it is

A vision GUI agent is only as trustworthy as its ability to notice it just
misclicked. So every design decision here serves one goal — **know whether
the last action actually worked** — and everything is structured so that claim
is *testable*, not asserted in a README.

1. **Everything is behind an interface.** The loop depends on four
   abstractions, nothing concrete. That is what lets the *identical*
   orchestrator drive a real Windows desktop or a deterministic in-memory
   simulator — and it is why the whole project runs and tests headless, with
   no GPU, no display, and no API key.

   | Stage | Interface | Real implementation | Headless implementation |
   |---|---|---|---|
   | Perceive | `PerceptionBackend` | `OmniParserPerception` (OmniParser V2) | `SimDesktop` |
   | Plan | `Planner` | `VLMPlanner` + `VLMClient` | `HeuristicSimPlanner` |
   | Act | `ActionExecutor` | `PyAutoGuiActor` | `SimDesktop` |
   | Verify | `Verifier` | `HeuristicVerifier` | *(same)* |

2. **The simulator exposes state only through element captions** — exactly the
   shape OmniParser returns — so a planner and verifier written against the sim
   transfer to the real backend unchanged. The sim is not a toy mock; it is a
   faithful stand-in for the perception contract.

3. **The reliability layer lives in one place** (`agent/orchestrator.py`) and is
   the only thing that owns step budgets, timeouts, replanning, the kill
   switch, and logging. Swappable parts stay dumb; the guarantees stay central.

---

## The loop

```
        ┌─────────────────────────────────────────────────────┐
        │                                                     ▼
   ┌──────────┐   ┌────────┐   ┌───────┐   ┌──────────┐   ┌─────────┐
   │ perceive │─▶│  plan   │─▶│  act   │─▶│  verify  │─▶│  log    │
   │ (screen  │   │ (VLM →  │   │(pyauto │   │(check the│   │(JSONL + │
   │ → elems) │   │ 1 action)│  │ gui)   │   │ expect)  │   │ frames) │
   └──────────┘   └────────┘   └───────┘   └──────────┘   └─────────┘
                                                 │  fail → replan (≤ R)
                                                 └────────────┘
```

Every action the planner emits carries an **`expect`** — a concrete
postcondition ("the 'Save As' dialog is shown", "document body contains
'hello world'"). After acting, the orchestrator **re-perceives** and the
verifier checks that postcondition against the new screen. If it does not
hold, the step is **replanned** (up to `R` times) instead of blindly
continuing. A claimed **`done`** is verified the same way, so the agent cannot
declare victory it hasn't earned.

**Reliability guarantees, all in the orchestrator:**

- **Step budget** (`max_steps`) and **per-task wall-clock budget** (`max_duration_s`).
- **Per-step timeout** (`step_timeout_s`) — a hung perception/plan call is
  abandoned, not waited on.
- **Replan-on-verify-fail** — the core recovery mechanism (`max_replans`).
- **Kill switch** — a `stop_event` checked every step; the control panel and
  CLI both wire it up.
- **Structured logging** — `runs/<id>/run.json` + `steps.jsonl` (+ frames),
  written live so a crashed run is still fully inspectable.

**Safety guards** (in `GuardedExecutor`): a `dry_run` mode that logs intended
actions without touching the machine, a **destructive-action gate** (delete /
overwrite / send require confirmation), and pyautogui's corner **FAILSAFE**.

---

## Quickstart (headless — works on any box)

```bash
pip install -r requirements.txt

# 1. Run the test suite (37 tests, ~2s, no GPU/display/key)
python -m pytest -q

# 2. Reproduce the headline evaluation
python -m eval.run_eval --trials 25

# 3. Drive one task from the CLI (simulated desktop)
python -m agent.cli "Open the text editor, type 'hello world' and save the file as notes.txt"

# 4. Launch the human-in-the-loop control panel
uvicorn server.app:app --reload      # → http://localhost:8000
```

The **control panel** starts a run in the background, streams every step over
Server-Sent Events (colour-coded by verification outcome), lets you toggle
verify / dry-run, and gives you a live **Stop** button backed by the kill
switch. It defaults to the simulator so it runs here as-is.

---

## Real desktop setup (Windows target)

The real backend uses **OmniParser V2** (Microsoft) for perception — a
YOLOv8 icon detector plus a Florence-2 captioner, running locally on a GPU,
with **no LLM in the parse loop** — and a **vision-language planner** behind a
vendor-neutral `VLMClient`. The default adapter speaks the OpenAI-compatible
chat schema, so it works with Alibaba **DashScope (Qwen2.5-VL)** or Zhipu
**(GLM-4V)** by changing one line.

```bash
pip install -r requirements-real.txt
# install OmniParser V2 + weights per upstream instructions (./weights)

export AGENT_BACKEND=real
export DASHSCOPE_API_KEY=sk-...        # Qwen2.5-VL via DashScope
python -m agent.cli "Open Notepad and type a shopping list" --backend real
```

> **Licensing:** OmniParser V2's icon-detection weights are YOLO-based and
> distributed under **AGPL-3.0**. Review that license before any deployment.

---

## Repository layout

```
agent/
  schema.py         Pydantic contracts (Element, Action, StepLog, RunResult)
  config.py         AgentConfig — every reliability knob in one typed object
  perception.py     PerceptionBackend + OmniParser V2 adapter
  planner.py        Planner + VLMPlanner (prompt / JSON-extract / validate)
  vlm_client.py     VLMClient boundary + OpenAI-compatible adapter (Qwen/GLM)
  actor.py          ActionExecutor + PyAutoGuiActor + GuardedExecutor (safety)
  verifier.py       HeuristicVerifier (postcondition checking)
  orchestrator.py   the loop + all reliability guarantees
  factory.py        wires a backend (sim | real) into an Orchestrator
  cli.py            terminal runner
  sim/              deterministic simulated desktop (perception + actor)
server/             FastAPI control panel + SSE + static UI
eval/               tasks.yaml + run_eval.py (the honest measurement)
tests/              37 headless tests
```

---

## How the measurement is made honest

- **Ground truth ≠ self-report.** The eval checks the simulator's *actual*
  state against a declarative success spec, never the agent's own status.
- **The baseline is real, not a strawman.** Same planner, same tasks, same
  seeds — only verification + replanning are switched off. The delta is
  attributable to exactly one thing.
- **False-success is reported as a first-class metric.** An agent that
  succeeds less often but never lies about it is, for automation you leave
  running, often the one you want. Both numbers are on the table.
- **It is reproducible.** The simulator and the injected planner errors are
  seeded; the same command yields the same table, in CI on every push.

If you change the planner, the verifier, or the loop: re-run the eval and
confirm the delta still holds. A change that lifts success while lifting
false-success is not an improvement.
