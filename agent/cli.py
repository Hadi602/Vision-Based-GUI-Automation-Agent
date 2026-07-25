"""Command-line runner: drive one task from the terminal.

    python -m agent.cli "Open the text editor and type 'hello world'"
    python -m agent.cli "..." --no-verify --dry-run
    python -m agent.cli "..." --backend real

Defaults to the simulated backend so it runs anywhere; ``--backend real``
constructs the OmniParser + pyautogui + VLM stack (needs GPU/display/key).
"""

from __future__ import annotations

import argparse
import sys

from .config import AgentConfig
from .factory import build_real_orchestrator, build_sim_orchestrator
from .schema import RunStatus


def _confirm(desc: str) -> bool:
    reply = input(f"[confirm] allow destructive action: {desc} ? [y/N] ").strip().lower()
    return reply in ("y", "yes")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run one GUI automation task.")
    ap.add_argument("goal", help="Natural-language goal for the agent.")
    ap.add_argument("--backend", choices=["sim", "real"], default="sim")
    ap.add_argument("--no-verify", action="store_true", help="Disable verification (baseline).")
    ap.add_argument("--dry-run", action="store_true", help="Log actions without executing them.")
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--error-rate", type=float, default=0.35, help="sim only: planner flakiness.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = AgentConfig(
        verify_enabled=not args.no_verify,
        max_replans=0 if args.no_verify else 2,
        dry_run=args.dry_run,
        max_steps=args.max_steps,
    )

    def on_step(step):
        act = step.action.get("action", "?")
        el = step.action.get("element_id")
        mark = "ok" if step.verify_ok else ("--" if step.verify_ok is None else "XX")
        txt = step.action.get("text")
        detail = f' "{txt}"' if txt else ""
        print(f"  [{mark}] step {step.step_index}: {act}"
              f"{f' #{el}' if el is not None else ''}{detail}  (expect: {step.expect})")
        if step.error:
            print(f"        ! {step.error}")

    if args.backend == "real":
        orch = build_real_orchestrator(config=cfg, on_step=on_step, confirm=_confirm)
    else:
        orch = build_sim_orchestrator(
            config=cfg, error_rate=args.error_rate, seed=args.seed,
            on_step=on_step, confirm=_confirm,
        )

    print(f"goal: {args.goal}\nbackend: {args.backend}  verify: {cfg.verify_enabled}  "
          f"dry_run: {cfg.dry_run}\n")
    result = orch.run(args.goal, app=args.backend)
    print(f"\n=> {result.status.value.upper()} in {len(result.steps)} steps, "
          f"{result.duration_s()}s  ({result.detail})")
    return 0 if result.status == RunStatus.SUCCESS else 1


if __name__ == "__main__":
    sys.exit(main())
