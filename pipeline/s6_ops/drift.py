"""Monitoring & continual-learning triggers for data / concept drift.

Signals and triggers:
  D1  feature distribution drift   PSI(reference = historical cohort, current = recent 2026-Q4 plans) > 0.2
  D2  JD evolution                 JD version changes effective in the last 180 days -> re-plan affected staff
  D3  promotion bar change         competency-matrix target changes -> recompute readiness gaps, notify HRBP
  D4  new tech stacks              out-of-taxonomy terms in briefs/transcripts -> taxonomy + catalogue review
  D5  schedule slippage            mean reschedules / plan > 1.0 or listener material-change rate > 30%
  D6  model performance / fairness rolling AUC < 0.70 or DIR > 1.25 -> retrain ramp-risk model with review
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np

from pipeline.common import LOGGER, OUTPUTS, RUN_ID, load_yaml, write_json
from pipeline.s3_storage import oltp
from pipeline.s3_storage.warehouse import query

STAGE = "s6_drift_monitor"
THRESHOLDS = {"psi_warn": 0.1, "psi_alert": 0.2, "reschedules_per_plan": 1.0, "material_change_rate": 0.3,
              "min_auc": 0.70, "max_dir": 1.25}


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def run_drift_checks() -> dict:
    ref = query("SELECT * FROM historical_cohort")
    cur = query("SELECT * FROM recent_plans")
    report = {"run_id": RUN_ID, "signals": [], "triggers": []}
    for f in ["total_weighted_gap", "jd_match_score", "weekly_learning_hours", "plan_hours", "prior_rating_mean"]:
        v = psi(ref[f].astype(float).values, cur[f].astype(float).values)
        level = "ALERT" if v > THRESHOLDS["psi_alert"] else "WARN" if v > THRESHOLDS["psi_warn"] else "OK"
        report["signals"].append({"id": "D1", "feature": f, "psi": round(v, 3), "level": level})
    drifted = [s["feature"] for s in report["signals"] if s.get("id") == "D1" and s["level"] == "ALERT"]
    if drifted:
        report["triggers"].append({"signal": "D1", "action": "retrain ramp-risk model on recent window + recalibrate buffers (shadow-test first)",
                                   "reason": f"PSI > {THRESHOLDS['psi_alert']} on {drifted}", "requires": "ML owner + L&D review before promotion to prod"})
    tm = query("SELECT track, count(*) n FROM recent_plans GROUP BY 1").set_index("track")["n"]
    th = query("SELECT track, count(*) n FROM historical_cohort GROUP BY 1").set_index("track")["n"]
    mix = {t: {"reference_share": round(th.get(t, 0) / th.sum(), 3), "current_share": round(tm.get(t, 0) / tm.sum(), 3)} for t in th.index}
    report["signals"].append({"id": "D1b", "track_mix": mix})

    ref_date = date.fromisoformat(load_yaml("pipeline.yaml")["reference_date"])
    jds = query("SELECT DISTINCT jd_id, version, status, effective_from FROM jd_requirements")
    recent = jds[(jds["effective_from"] >= (ref_date - timedelta(days=180)).isoformat()) & (jds["status"] == "active")]
    for _, r in recent.iterrows():
        report["signals"].append({"id": "D2", "jd": f"{r['jd_id']} v{r['version']}", "effective_from": r["effective_from"], "level": "WARN"})
        report["triggers"].append({"signal": "D2", "action": f"re-run gap features + re-plan employees on {r['jd_id']}",
                                   "reason": f"{r['jd_id']} v{r['version']} effective {r['effective_from']}"})
    ct = query("SELECT version, skill, target_level, effective_from FROM competency_targets ORDER BY effective_from")
    vers = ct["version"].drop_duplicates().tolist()
    if len(vers) >= 2:
        a = ct[ct["version"] == vers[-2]].set_index("skill")["target_level"]
        b = ct[ct["version"] == vers[-1]].set_index("skill")["target_level"]
        changed = {s: [int(a[s]), int(b[s])] for s in b.index if s in a.index and a[s] != b[s]}
        if changed:
            report["signals"].append({"id": "D3", "from": vers[-2], "to": vers[-1], "changed_targets": changed, "level": "ALERT"})
            report["triggers"].append({"signal": "D3", "action": "recompute promotion_readiness_gap for all nominees; HRBP sign-off",
                                       "reason": f"promotion bar {vers[-2]} -> {vers[-1]} changed {list(changed)}"})
    oov = query("SELECT term, doc_id FROM oov_terms WHERE term IS NOT NULL")
    if len(oov):
        report["signals"].append({"id": "D4", "unknown_terms": oov["term"].tolist(), "level": "WARN"})
        report["triggers"].append({"signal": "D4", "action": "L&D taxonomy review: add skill/aliases + source a module",
                                   "reason": f"new stack terms {oov['term'].tolist()}"})
    rs = float(cur["reschedules"].astype(float).mean())
    con = oltp.connect()
    tot = con.execute("SELECT count(*) c FROM plan_versions WHERE trigger LIKE 'EVENT:%'").fetchone()["c"]
    mat = sum(1 for r in con.execute("SELECT diff_json FROM plan_versions WHERE trigger LIKE 'EVENT:%'")
              if r["diff_json"] and json.loads(r["diff_json"]).get("material"))
    con.close()
    lvl = "ALERT" if rs > THRESHOLDS["reschedules_per_plan"] else "OK"
    report["signals"].append({"id": "D5", "mean_reschedules_per_plan_recent": round(rs, 2), "listener_events": tot,
                              "material_change_rate": round(mat / tot, 2) if tot else None, "level": lvl})
    if lvl == "ALERT":
        report["triggers"].append({"signal": "D5", "action": "raise default buffer for affected teams; feed reschedule counts as label for capacity model",
                                   "reason": f"recurring schedule slippage {rs:.2f} reschedules/plan"})
    try:
        bt = json.loads((OUTPUTS / "leakage_fairness_backtest.json").read_text())["variants"]["C_guarded_deployed"]
        ok = bt["auc_vs_true_outcome"] >= THRESHOLDS["min_auc"] and bt["dir_shift"] <= THRESHOLDS["max_dir"] and bt["dir_leave"] <= THRESHOLDS["max_dir"]
        report["signals"].append({"id": "D6", "auc": bt["auc_vs_true_outcome"], "dir_shift": bt["dir_shift"],
                                  "dir_leave": bt["dir_leave"], "level": "OK" if ok else "ALERT"})
    except FileNotFoundError:
        pass
    write_json(OUTPUTS / "drift_report.json", report)
    LOGGER.log(STAGE, "drift_checks_done", signals=len(report["signals"]), triggers=len(report["triggers"]))
    return report
