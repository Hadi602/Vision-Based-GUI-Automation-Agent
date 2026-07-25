#!/usr/bin/env python3
"""Reproducible evaluation harness.

Runs every simulated task under two configurations -- the full agent
(verification + replanning on) and the no-verification baseline -- across a
fixed set of seeds, then reports the numbers that actually matter:

  * ground-truth success rate (checked against the sim's real state, NOT the
    agent's self-report),
  * the "false success" rate: runs the agent *claimed* it finished but that
    ground truth says it did not -- the single most important honesty metric,
  * average steps and average latency.

Because the simulator and the injected planner errors are seeded, the whole
table is reproducible: same command, same numbers.

Usage:
    python -m eval.run_eval --trials 25 --error-rate 0.35
    python -m eval.run_eval --report eval/reports/latest   # write json+md
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import dataclass, field
from typing import List

# Allow "python eval/run_eval.py" as well as "-m eval.run_eval".
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from agent.actor import GuardedExecutor  # noqa: E402
from agent.config import AgentConfig  # noqa: E402
from agent.orchestrator import Orchestrator  # noqa: E402
from agent.schema import RunStatus  # noqa: E402
from agent.sim import HeuristicSimPlanner, SimDesktop  # noqa: E402
from agent.sim.desktop import check_success  # noqa: E402
from agent.verifier import HeuristicVerifier  # noqa: E402


@dataclass
class Cell:
    """Aggregated metrics for one (task, config) pair across all trials."""

    trials: int = 0
    successes: int = 0            # ground-truth successes
    claimed_success: int = 0      # runs the agent reported as SUCCESS
    false_success: int = 0        # claimed success but ground truth failed
    timeouts: int = 0
    steps: List[int] = field(default_factory=list)
    latency_ms: List[int] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return self.successes / self.trials if self.trials else 0.0

    @property
    def false_success_rate(self) -> float:
        return self.false_success / self.trials if self.trials else 0.0

    @property
    def avg_steps(self) -> float:
        return round(statistics.mean(self.steps), 2) if self.steps else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return round(statistics.mean(self.latency_ms), 1) if self.latency_ms else 0.0

    def as_dict(self) -> dict:
        return {
            "trials": self.trials,
            "success_rate": round(self.success_rate, 4),
            "successes": self.successes,
            "false_success": self.false_success,
            "false_success_rate": round(self.false_success_rate, 4),
            "timeouts": self.timeouts,
            "avg_steps": self.avg_steps,
            "avg_latency_ms": self.avg_latency_ms,
        }


def run_one(task: dict, seed: int, verify: bool, error_rate: float, runs_dir: str):
    desk = SimDesktop()
    planner = HeuristicSimPlanner(error_rate=error_rate, seed=seed)
    cfg = AgentConfig(
        verify_enabled=verify,
        max_replans=2 if verify else 0,
        action_settle_s=0.0,
        max_steps=25,
        runs_dir=runs_dir,
    )
    orch = Orchestrator(desk, planner, GuardedExecutor(desk, cfg), HeuristicVerifier(), cfg)
    run_id = f"{task['id']}_{'v' if verify else 'b'}_{seed}"
    result = orch.run(task["goal"], app=task.get("app", ""), run_id=run_id)
    ok, _ = check_success(desk.snapshot(), task["success"])
    return result, ok


def evaluate(tasks: List[dict], trials: int, error_rate: float, runs_dir: str):
    per_task = {}          # task_id -> {"verify": Cell, "baseline": Cell}
    for task in tasks:
        cells = {"verify": Cell(), "baseline": Cell()}
        for label, verify in (("verify", True), ("baseline", False)):
            cell = cells[label]
            for seed in range(trials):
                result, ok = run_one(task, seed, verify, error_rate, runs_dir)
                cell.trials += 1
                cell.successes += int(ok)
                claimed = result.status == RunStatus.SUCCESS
                cell.claimed_success += int(claimed)
                cell.false_success += int(claimed and not ok)
                cell.timeouts += int(result.status == RunStatus.TIMEOUT)
                cell.steps.append(len(result.steps))
                cell.latency_ms.append(int(result.duration_s() * 1000))
        per_task[task["id"]] = cells
    return per_task


def overall(per_task, label) -> Cell:
    agg = Cell()
    for cells in per_task.values():
        c = cells[label]
        agg.trials += c.trials
        agg.successes += c.successes
        agg.claimed_success += c.claimed_success
        agg.false_success += c.false_success
        agg.timeouts += c.timeouts
        agg.steps.extend(c.steps)
        agg.latency_ms.extend(c.latency_ms)
    return agg


def render_markdown(per_task, trials, error_rate) -> str:
    v, b = overall(per_task, "verify"), overall(per_task, "baseline")
    lines = [
        "# Evaluation report (simulated desktop)",
        "",
        f"- trials per (task, config): **{trials}**",
        f"- injected planner error rate: **{error_rate}**",
        f"- generated: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
        "",
        "## Headline",
        "",
        f"| config | success rate | false-success rate | avg steps |",
        f"|---|---|---|---|",
        f"| **full agent (verify+replan)** | {v.success_rate:.0%} | {v.false_success_rate:.0%} | {v.avg_steps} |",
        f"| no-verification baseline | {b.success_rate:.0%} | {b.false_success_rate:.0%} | {b.avg_steps} |",
        "",
        f"Verification changes ground-truth success from **{b.success_rate:.0%}** to "
        f"**{v.success_rate:.0%}**, and cuts silent false-successes from "
        f"**{b.false_success_rate:.0%}** to **{v.false_success_rate:.0%}**.",
        "",
        "## Per task",
        "",
        "| task | verify success | baseline success | verify false-success | baseline false-success |",
        "|---|---|---|---|---|",
    ]
    for tid, cells in per_task.items():
        cv, cb = cells["verify"], cells["baseline"]
        lines.append(
            f"| {tid} | {cv.success_rate:.0%} | {cb.success_rate:.0%} "
            f"| {cv.false_success_rate:.0%} | {cb.false_success_rate:.0%} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the simulated-desktop eval.")
    ap.add_argument("--tasks", default=os.path.join(os.path.dirname(__file__), "tasks.yaml"))
    ap.add_argument("--trials", type=int, default=25, help="Seeds per (task, config).")
    ap.add_argument("--error-rate", type=float, default=0.35, help="Injected planner error rate.")
    ap.add_argument("--runs-dir", default=os.environ.get("AGENT_RUNS_DIR", "runs"))
    ap.add_argument("--report", default="", help="Path stem for json+md report output.")
    args = ap.parse_args(argv)

    with open(args.tasks, encoding="utf-8") as fh:
        suite = yaml.safe_load(fh)
    tasks = suite.get("sim_tasks", [])
    if not tasks:
        print("no sim_tasks found in", args.tasks, file=sys.stderr)
        return 2

    per_task = evaluate(tasks, args.trials, args.error_rate, args.runs_dir)
    md = render_markdown(per_task, args.trials, args.error_rate)
    print(md)

    if args.report:
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        payload = {
            "trials": args.trials,
            "error_rate": args.error_rate,
            "generated_at": time.time(),
            "overall": {
                "verify": overall(per_task, "verify").as_dict(),
                "baseline": overall(per_task, "baseline").as_dict(),
            },
            "per_task": {
                tid: {k: c.as_dict() for k, c in cells.items()}
                for tid, cells in per_task.items()
            },
        }
        with open(args.report + ".json", "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        with open(args.report + ".md", "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"\nWrote {args.report}.json and {args.report}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
