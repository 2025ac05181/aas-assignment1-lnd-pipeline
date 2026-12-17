#!/usr/bin/env python3
"""CLI entry point for the L&D Competency, Onboarding & Career Progression pipeline.

  python run_pipeline.py generate-data                      # write the synthetic dataset to data/landing
  python run_pipeline.py simulate-arrival                   # E1005's Week-1 check-in lands after the batch
  python run_pipeline.py run --mode batch                   # full DAG for every employee
  python run_pipeline.py run --mode on-demand --employee E1001
  python run_pipeline.py approve --plan PLN-E1001 --actor M2001 --role Manager
  python run_pipeline.py listen                             # event-driven schedule recalculation
  python run_pipeline.py rollback --plan PLN-E1001 --to 1
  python run_pipeline.py lineage --plan PLN-E1001 --version 2
  python run_pipeline.py access-demo                        # RBAC allow/deny scenarios
  python run_pipeline.py reset                              # wipe lakehouse/outputs/logs/versions
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys

from pipeline.common import LAKE, LOGS, OUTPUTS, ROOT, VERSIONS


def batch_dag(employee: str | None = None):
    from pipeline.s1_ingestion.ingest import ingest_all
    from pipeline.s3_storage.silver import build_silver
    from pipeline.s3_storage.warehouse import load_warehouse
    from pipeline.s4_feature_store.store import feature_def_version, materialize
    from pipeline.s4_feature_store.offline_training import train_and_backtest
    from pipeline.s5_plan_engine import planner
    from pipeline.s6_ops import drift, metrics, versioning
    from pipeline.s6_ops.orchestrator import DAG, Task

    def plans(ctx):
        lineage = {"data_manifest_id": ctx["data_manifest"]["manifest_id"]}
        if employee:
            p = planner.generate_plan(employee, "ON_DEMAND", lineage)
            return {employee: planner.persist_plan(p, "ON_DEMAND")}
        return planner.generate_all(lineage)

    def snapshot(ctx):
        return versioning.snapshot_run({"data_manifest_id": ctx["data_manifest"]["manifest_id"],
                                        "feature_def_version": feature_def_version(),
                                        "rules_version": planner.rules_version(),
                                        "model_version": json.loads((LAKE / "models" / "ramp_risk_model.json").read_text())["model_version"],
                                        "plan_versions": ctx["generate_plans"]})

    tasks = [
        Task("ingest_bronze", lambda c: ingest_all(), retries=2),
        Task("quality_gates_silver", lambda c: build_silver(), ["ingest_bronze"]),
        Task("load_warehouse", lambda c: load_warehouse(), ["quality_gates_silver"]),
        Task("feature_store", lambda c: materialize([employee] if employee else None), ["load_warehouse"]),
        Task("train_ramp_model", lambda c: train_and_backtest(), ["load_warehouse"]),
        Task("data_manifest", lambda c: versioning.data_manifest(), ["quality_gates_silver"]),
        Task("generate_plans", plans, ["feature_store", "train_ramp_model", "data_manifest"]),
        Task("version_snapshot", snapshot, ["generate_plans"]),
        Task("drift_monitor", lambda c: drift.run_drift_checks(), ["generate_plans"], critical=False),
        Task("metrics", lambda c: metrics.compute_metrics(), ["generate_plans"], critical=False),
    ]
    return DAG("on_demand" if employee else "batch", tasks)


def event_dag():
    from pipeline.s5_plan_engine.event_listener import run_listener
    from pipeline.s6_ops import drift, metrics
    from pipeline.s6_ops.orchestrator import DAG, Task
    return DAG("event_listener", [
        Task("schedule_event_listener", lambda c: run_listener()),
        Task("drift_monitor", lambda c: drift.run_drift_checks(), ["schedule_event_listener"], critical=False),
        Task("metrics", lambda c: metrics.compute_metrics(), ["schedule_event_listener"], critical=False),
    ])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generate-data")
    sub.add_parser("simulate-arrival", help="land a second new hire's records (E1005) after the batch, for the on-demand demo")
    r = sub.add_parser("run"); r.add_argument("--mode", choices=["batch", "on-demand"], default="batch"); r.add_argument("--employee")
    a = sub.add_parser("approve"); a.add_argument("--plan", required=True); a.add_argument("--actor", required=True); a.add_argument("--role", required=True); a.add_argument("--comment", default="")
    sub.add_parser("listen")
    rb = sub.add_parser("rollback"); rb.add_argument("--plan", required=True); rb.add_argument("--to", type=int, required=True)
    li = sub.add_parser("lineage"); li.add_argument("--plan", required=True); li.add_argument("--version", type=int, required=True)
    sub.add_parser("access-demo")
    sub.add_parser("reset")
    args = ap.parse_args(argv)

    if args.cmd == "reset":
        for p in (LAKE, OUTPUTS, LOGS, VERSIONS):
            shutil.rmtree(p, ignore_errors=True)
        print("reset done"); return 0
    if args.cmd == "generate-data":
        from pipeline.s0_synthetic_data.generate import main as gen
        print(gen()); return 0
    if args.cmd == "simulate-arrival":
        from pipeline.s0_synthetic_data.generate import arrive_e1005
        print(arrive_e1005()); return 0
    if args.cmd == "run":
        if args.mode == "on-demand" and not args.employee:
            ap.error("--employee is required for on-demand mode")
        out = batch_dag(args.employee if args.mode == "on-demand" else None).run()
        print(json.dumps(out["summary"], indent=2))
        return 0 if out["summary"]["status"] == "SUCCESS" else 1
    if args.cmd == "approve":
        from pipeline.s5_plan_engine.planner import approve
        try:
            version = approve(args.plan, args.actor, args.role, args.comment)
        except ValueError as error:
            print(f"Approval refused: {error}", file=sys.stderr)
            return 1
        print(f"{args.plan} v{version} APPROVED by {args.actor} ({args.role})")
        return 0
    if args.cmd == "listen":
        out = event_dag().run()
        print(json.dumps(out["summary"], indent=2))
        return 0 if out["summary"]["status"] == "SUCCESS" else 1
    if args.cmd == "rollback":
        from pipeline.s6_ops.versioning import rollback
        print(f"{args.plan}: new version v{rollback(args.plan, args.to)} restores v{args.to}"); return 0
    if args.cmd == "lineage":
        from pipeline.s6_ops.versioning import reproduce_check
        print(json.dumps(reproduce_check(args.plan, args.version), indent=2)); return 0
    if args.cmd == "access-demo":
        from pipeline.s2_quality_gates.access_control import access_demo
        for r in access_demo():
            print(f"{r['decision']:<5} {r['role']:<20} {r['data_class']:<18} {r['employee']}  {r['scenario']}")
        return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
