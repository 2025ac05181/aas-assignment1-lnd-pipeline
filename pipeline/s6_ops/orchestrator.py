"""Lightweight DAG orchestrator: dependency ordering, per-stage retries, structured stage logs,
fail-fast with downstream SKIPPED, and a run summary. Same DAG semantics as an Airflow/Prefect deployment
(each stage maps 1:1 to a task); kept dependency-free so the prototype runs anywhere.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Callable

from pipeline.common import LOGGER, OUTPUTS, RUN_ID, TransientError, now_iso, write_json


@dataclass
class Task:
    name: str
    fn: Callable
    deps: list = field(default_factory=list)
    retries: int = 1
    critical: bool = True


class DAG:
    def __init__(self, name: str, tasks: list[Task]):
        self.name, self.tasks = name, {t.name: t for t in tasks}

    def order(self) -> list[str]:
        seen, out = set(), []

        def visit(n, path=()):
            if n in path:
                raise ValueError(f"cycle in DAG at {n}")
            if n in seen:
                return
            for d in self.tasks[n].deps:
                visit(d, path + (n,))
            seen.add(n); out.append(n)
        for n in self.tasks:
            visit(n)
        return out

    def run(self, ctx: dict | None = None) -> dict:
        ctx = ctx or {}
        status, results = {}, {}
        LOGGER.log("orchestrator", "run_started", dag=self.name, tasks=len(self.tasks))
        t_run = time.perf_counter()
        for name in self.order():
            t = self.tasks[name]
            if any(status.get(d) != "SUCCESS" for d in t.deps):
                status[name] = "SKIPPED"
                LOGGER.log(name, "stage_skipped", "WARN", reason="upstream not successful")
                continue
            for attempt in range(1, t.retries + 1):
                t0 = time.perf_counter()
                LOGGER.log(name, "stage_started", attempt=attempt)
                try:
                    res = t.fn(ctx)
                    ctx[name] = res
                    results[name] = res
                    status[name] = "SUCCESS"
                    LOGGER.log(name, "stage_succeeded", duration_ms=round((time.perf_counter() - t0) * 1000, 1))
                    break
                except TransientError as e:
                    LOGGER.log(name, "stage_transient_error", "WARN", attempt=attempt, error=str(e))
                    status[name] = "FAILED"
                except Exception as e:  # noqa: BLE001
                    LOGGER.log(name, "stage_failed", "ERROR", error=f"{type(e).__name__}: {e}",
                               detail=traceback.format_exc()[-1500:])
                    status[name] = "FAILED"
                    break
            if status[name] == "FAILED" and t.critical:
                LOGGER.log("orchestrator", "fail_fast", "ERROR", failed=name)
        overall = "SUCCESS" if all(s == "SUCCESS" for s in status.values()) else "FAILED"
        summary = {"run_id": RUN_ID, "dag": self.name, "status": overall, "finished_at": now_iso(),
                   "duration_s": round(time.perf_counter() - t_run, 2), "stages": status}
        write_json(OUTPUTS / "runs" / f"{RUN_ID}_{self.name}.json", summary)
        LOGGER.log("orchestrator", "run_finished", dag=self.name, status=overall, duration_s=summary["duration_s"])
        return {"summary": summary, "results": results}
