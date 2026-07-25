# CLAUDE.md — project guide for agentic sessions

Vision-based GUI automation agent. A narrow, **honestly-measured** agent that
drives a small set of desktop apps on a fixed task suite via a
**perceive → plan → act → verify** loop.

## The one idea that matters

The value of this project is the **reliability layer**, and it is *measured*,
not asserted. `eval/run_eval.py` runs every task twice — full agent vs. a
no-verification baseline — and reports ground-truth success plus a
**false-success** rate (runs the agent *claimed* it finished but did not).
Headline on the sim suite: **85% vs 57% success, 0% vs 43% false-success.**

If you change planning, verification, or the loop, re-run the eval and make
sure the delta is still real. A change that raises success but also raises
false-success is not an improvement.

## Architecture (everything is behind an interface)

| Stage | Interface | Real impl | Headless impl |
|---|---|---|---|
| Perceive | `PerceptionBackend` | `OmniParserPerception` | `SimDesktop` |
| Plan | `Planner` | `VLMPlanner` (+`VLMClient`) | `HeuristicSimPlanner` |
| Act | `ActionExecutor` | `PyAutoGuiActor` | `SimDesktop` |
| Verify | `Verifier` | `HeuristicVerifier` | same |

`agent/orchestrator.py` owns every reliability guarantee (step budget,
per-step + per-task timeouts, replan-on-verify-fail, kill switch, JSONL
logging) and knows only the four interfaces. `agent/factory.py` is the one
place that wires a backend together.

The **simulator** (`agent/sim/`) implements the real interfaces as a
deterministic state machine and exposes screen state *only through element
captions*, so behaviour transfers to the real OmniParser backend. It is what
makes the whole system runnable and testable with no GPU/display/model key.

## Working here

- Run tests: `python -m pytest -q` (37 tests, ~2s, all headless).
- Run the eval: `python -m eval.run_eval --trials 25`.
- Run one task: `python -m agent.cli "Open the text editor and type 'hi'"`.
- Control panel: `uvicorn server.app:app --reload` → http://localhost:8000.
- Real desktop: `pip install -r requirements-real.txt`, set
  `AGENT_BACKEND=real` and `DASHSCOPE_API_KEY`, then use CLI/server.

## Conventions

- Typed data crossing a boundary is a pydantic model in `agent/schema.py`.
- Heavy deps (torch/OmniParser, pyautogui, openai) are imported **lazily**
  inside methods so the sim path and tests need none of them.
- Actions reference elements by **id only** — never raw coordinates. The
  orchestrator is the single place that maps id → bbox → screen point.
- Every action carries an `expect` postcondition; the verifier checks it.
