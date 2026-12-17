"""Business, ML/AI and non-functional metrics computed from the run's artefacts (targets from CONOPS)."""
from __future__ import annotations

import json
import re
import re

import pandas as pd

from pipeline.common import LOGGER, LOGS, OUTPUTS, RUN_ID, SILVER, write_json
from pipeline.s2_quality_gates import pii
from pipeline.s3_storage import oltp
from pipeline.s3_storage.warehouse import query

STAGE = "s6_metrics"


def _latest_plans(con, version: int | None = None):
    rows = con.execute("SELECT plan_id, version, plan_json FROM plan_versions ORDER BY plan_id, version").fetchall()
    out = {}
    for r in rows:
        if version is None or r["version"] == version:
            out[r["plan_id"]] = json.loads(r["plan_json"])
    return out


def rubric_clarity(item: dict) -> float:
    e = item["evaluation"]
    checks = [bool(e.get("task")) and len(e["task"]) > 25,
              len(e.get("criteria", [])) >= 2 and abs(sum(c["weight"] for c in e["criteria"]) - 1) < 1e-6,
              isinstance(e.get("pass_threshold"), (int, float)),
              bool(e.get("reviewer")) and "pool" not in e["reviewer"].lower(),
              bool(e.get("checkpoint_date")),
              bool(e.get("evidence"))]
    return sum(checks) / len(checks)


def compute_metrics() -> dict:
    con = oltp.connect()
    v1 = _latest_plans(con, 1)
    latest = _latest_plans(con)
    labels = pd.read_parquet(SILVER / "sme_labels.parquet")
    biz = {}
    for pid, p in v1.items():
        emp = p["employee_id"]
        got = {i["module_id"] for i in p["items"]}
        exp = set(labels[labels.employee_id == emp]["module_id"])
        tp = len(got & exp)
        biz[emp] = {"track": p["track"], "plan_precision_vs_SME": round(tp / len(got), 3) if got else None,
                    "plan_recall_vs_SME": round(tp / len(exp), 3) if exp else None,
                    "modules": len(got), "hours": p["summary"]["learning_hours"],
                    "rubric_clarity": round(sum(rubric_clarity(i) for i in p["items"]) / len(p["items"]), 3),
                    "prereq_integrity_all_versions": all(json.loads(r["plan_json"])["prereq_integrity"]
                                                         for r in con.execute("SELECT plan_json FROM plan_versions WHERE plan_id=?", (pid,)))}
    lat = [r["latency_ms"] for r in con.execute("SELECT latency_ms FROM processed_events")]
    lat.sort()
    nfr = {"schedule_update_latency_ms_p50": lat[len(lat) // 2] if lat else None,
           "schedule_update_latency_ms_max": lat[-1] if lat else None, "target_latency_ms": 2000}
    # auditability: share of plan versions with complete lineage + items with rationale/rubric/prompt hash
    pv = con.execute("SELECT * FROM plan_versions").fetchall()
    lineage_ok = sum(1 for r in pv if all(r[k] for k in ("data_manifest_id", "feature_def_version", "rules_version", "model_version")))
    items_ok = items_n = 0
    for p in latest.values():
        for i in p["items"]:
            items_n += 1
            items_ok += bool(i.get("rationale") and i["evaluation"].get("rubric_version") and i["evaluation"].get("prompt_render_hash"))
    nfr["auditability_plan_versions_with_full_lineage"] = round(lineage_ok / len(pv), 3) if pv else None
    nfr["auditability_items_traceable"] = round(items_ok / items_n, 3) if items_n else None
    nfr["access_decisions_logged"] = sum(1 for l in (LOGS / "audit_trail.jsonl").read_text().splitlines() if '"READ:' in l) \
        if (LOGS / "audit_trail.jsonl").exists() else 0
    con.close()
    # PII leakage scan across Silver (excluding the restricted identity table)
    leaks = 0
    for p in SILVER.glob("*.parquet"):
        if p.stem in ("identity", "org_directory"):
            continue
        df = pd.read_parquet(p)
        for c in df.select_dtypes(include=["object", "string"]).columns:
            for v in df[c].dropna().astype(str).head(5000):
                if c == "doc_id":
                    # A numeric substring in the structural SHA-256 component is not a phone number.
                    v = re.sub(r"/[0-9a-f]{64}/", "/", v)
                leaks += sum(1 for f in pii.scan(v) if f["type"] in ("AADHAAR", "PAN", "EMAIL", "PHONE_IN"))
    nfr["pii_findings_in_silver"] = leaks
    dq = query("SELECT verdict, count(*) n FROM quality_results GROUP BY 1").set_index("verdict")["n"].to_dict()
    try:
        bt = json.loads((OUTPUTS / "leakage_fairness_backtest.json").read_text())["variants"]
        c = bt["C_guarded_deployed"]
        ml = {"ramp_model_auc_temporal": c["auc_vs_true_outcome"], "ramp_model_brier": c["brier"],
              "leaky_variant_auc_inflated": bt["A_leaky_random_split"]["auc"],
              "fairness_DIR_shift": c["dir_shift"], "fairness_DIR_leave": c["dir_leave"],
              "fairness_DIR_shift_biased_variant": bt["B_biased_label_and_proxies"]["dir_shift"],
              "fairness_DIR_leave_biased_variant": bt["B_biased_label_and_proxies"]["dir_leave"]}
    except FileNotFoundError:
        ml = {}
    lift = query("SELECT * FROM v_skill_lift").to_dict("records")
    ml["historical_skill_lift_by_track"] = lift
    # per-stage durations from the structured log
    stage_ms = {}
    for lp in sorted(LOGS.glob("run_*.jsonl")):
        for l in lp.read_text().splitlines():
            r = json.loads(l)
            if r["event"] == "stage_succeeded":
                stage_ms[r["stage"]] = r.get("duration_ms")
    nfr["stage_duration_ms"] = stage_ms
    out = {"run_id": RUN_ID, "business": biz, "ml_ai": ml, "data_quality": dq, "nfr": nfr,
           "targets": {"plan_precision_vs_SME": ">= 0.8", "plan_recall_vs_SME": ">= 0.8", "rubric_clarity": ">= 0.9",
                       "schedule_update_latency_ms": "< 2000 (p95)", "fairness_DIR": "<= 1.25",
                       "auditability": "100% lineage", "pii_findings_in_silver": "0",
                       "skill_lift": "+1.0 level on completed plans"}}
    write_json(OUTPUTS / "metrics_report.json", out)
    LOGGER.log(STAGE, "metrics_computed", pii_in_silver=leaks, lineage=nfr["auditability_plan_versions_with_full_lineage"])
    return out
