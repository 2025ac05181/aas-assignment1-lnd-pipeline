#!/usr/bin/env python3
"""Scripted end-to-end demo (≈5 min walkthrough). Each section is printed and also saved to
outputs/demo/NN_<section>.txt so it can be screen-recorded or rendered into the demo video.

  python run_demo.py            # full walkthrough
  python run_demo.py --pause    # wait for Enter between sections (live demonstration)
"""
from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
DEMO = ROOT / "outputs" / "demo"
PAUSE = "--pause" in sys.argv


def cli(*args, expected_status=0):
    r = subprocess.run([sys.executable, "run_pipeline.py", *args], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != expected_status:
        raise subprocess.CalledProcessError(r.returncode or 1, r.args, r.stdout, r.stderr)
    return r.stdout + r.stderr


def section(n, title):
    def deco(fn):
        def run():
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                print(f"=== {n}. {title} " + "=" * max(0, 70 - len(title)))
                fn()
            text = buf.getvalue()
            sys.stdout.write(text)
            DEMO.mkdir(parents=True, exist_ok=True)
            (DEMO / f"{n:02d}_{fn.__name__}.txt").write_text(text)
            if PAUSE:
                input("\n[Enter] next section ...")
        return run
    return deco


@section(1, "Reset + synthetic dataset (4 cases)")
def data():
    cli("reset")
    print(cli("generate-data").strip())
    import pandas as pd
    e = pd.read_csv(ROOT / "data/landing/hrms/employees.csv")
    print(e[["employee_id", "track", "current_role", "current_jd_id", "current_jd_version", "join_date", "manager_id"]]
          .astype(object).fillna("<missing>").to_string(index=False))
    print("\nCase 4 (E1004) is deliberately broken: no JD version, join date after plan date, intern on promotion track,"
          "\nunknown manager, personal e-mail, Aadhaar/PAN + sensitive attributes in resume, rating 7/5, 'HIRE and NO HIRE'.")


@section(2, "Batch run: Ingestion -> Quality Gates -> Feature Store -> Plans")
def batch():
    out = cli("run", "--mode", "batch")
    keep = ("stage_succeeded", "transient_failure", "schema_", "record_quarantined", "plan_generated", "model_trained", "run_finished", "ingestion_complete")
    for line in out.splitlines():
        if any(k in line for k in keep):
            print(line[:150])


@section(3, "Quality gates: PASS vs WARN vs QUARANTINE")
def gates():
    r = json.loads((ROOT / "lakehouse/quality_report.json").read_text())
    (ROOT / "outputs/quality_report_batch.json").write_text(json.dumps(r, indent=1))   # snapshots before the on-demand run
    (ROOT / "outputs/feature_skew_report_batch.json").write_text((ROOT / "outputs/feature_skew_report.json").read_text())
    print("summary:", r["summary"])
    for x in r["results"]:
        if x["verdict"] != "PASS":
            print(f"  {x['verdict']:<10} {x['record_type']:<21} {x['record_id']:<16} "
                  + "; ".join(f"{f['rule']}" for f in x["findings"]))
    q = json.loads((ROOT / "lakehouse/quarantine/records/employee/E1004.json").read_text())
    print("\nE1004 quarantine reasons:")
    for f in q["findings"]:
        print(f"  - {f['rule']}: {f['message']}")
    print("  fallback:", q["fallback"])
    import pandas as pd
    d = pd.read_parquet(ROOT / "lakehouse/silver/documents.parquet")
    print("\nE1001 resume as stored in Silver (contact PII tokenised):")
    for line in d.iloc[0]["masked_text"].splitlines()[:2]:
        print("  " + line[:110])


@section(4, "Feature store: gaps, unsaid deltas, skew & leakage guards")
def features():
    from pipeline.s4_feature_store.store import get_online_features
    import pandas as pd
    for e in ("E1001", "E1002", "E1003"):
        f = get_online_features(e)
        gaps = {k: v for k, v in f["skill_gap_vector"].items() if v > 0}
        print(f"{e} [{f['track']}] gap={f['total_weighted_gap']} match={f['jd_match_score']} "
              f"unsaid={f['unsaid_responsibility_delta']} avg_hrs/wk={f['avg_weekly_learning_hours']}")
        print(f"   gaps: {gaps}")
        if f.get("stack_delta"):
            print(f"   stack_delta: jaccard={f['stack_delta']['jaccard_distance']} new={f['stack_delta']['new_skills'][:5]}.. urgency={f['ramp_up_urgency']}")
        if f.get("feedback_conflict_skills"):
            print(f"   feedback conflict (conservative value used, human review): {f['feedback_conflict_skills']}")
    ex = pd.read_parquet(ROOT / "lakehouse/silver/expectations.parquet")
    print("\nWeek-1 / kickoff items reconciled against JD / PoC brief (with provenance):")
    for _, r in ex.iterrows():
        print(f"  {r['status']:<15} sim={r['similarity']:.2f} {r['employee_id']} {r['doc_id'].split('/')[-1]}#L{r['line_no']}: {r['item'][:70]}")
    sk = json.loads((ROOT / "outputs/feature_skew_report.json").read_text())
    print("\nOffline (DuckDB) vs online (operational) feature values:",
          [(e["employee_id"], e["status"]) for e in sk["entities"]], "fdv:", sk["feature_def_version"])
    bt = json.loads((ROOT / "outputs/leakage_fairness_backtest.json").read_text())["variants"]
    a, b, c = bt["A_leaky_random_split"], bt["B_biased_label_and_proxies"], bt["C_guarded_deployed"]
    print(f"Leakage: variant A (uses post_training_score) AUC={a['auc']}  vs guarded C AUC={c['auc_vs_true_outcome']} (temporal split)")
    print(f"Excluded {c['excluded_unavailable_training_labels']} training rows with labels unavailable at the cutoff")
    print(f"Fairness at planner threshold {c['risk_flag_threshold']:.2f}: biased B={b['dir_shift']}/{b['dir_leave']} "
          f"deployed C={c['dir_shift']}/{c['dir_leave']} ({'PASS' if c['fairness_pass'] else 'FAIL'} <=1.25)")


def _print_plan(p):
    print(f"{p['plan_id']} v{p['version']} [{p['track']}] status={p['status']} hours={p['summary']['learning_hours']} "
          f"end={p['summary']['last_end']} P(complete)={p['risk']['p_complete_within_capacity']} buffer={p['risk']['buffer_pct_applied']}")
    for i in p["items"]:
        e = i["evaluation"]
        print(f"  {i['seq']:>2}. {i['module_id']:<10} {i['start']}→{i['end']}  check {e['checkpoint_date']}  "
              f"pass≥{e['pass_threshold']:<4} {e['reviewer'].split(' (')[0][:22]}")
    print(f"  capstone: {p['capstone']['name']} on {p['capstone']['date']} — {p['capstone']['decision']}")
    if p.get("deadline"):
        print(f"  deadline: {p['deadline']['deadline']} -> {p['deadline']['status']}")
    for fl in p["human_review_flags"]:
        print("  FLAG:", fl)


@section(5, "Generated plans + evaluation criteria (all three cases)")
def plans():
    for pid in ("PLN-E1001", "PLN-E1002", "PLN-E1003"):
        _print_plan(json.loads((ROOT / f"outputs/plans/{pid}_v1.json").read_text()))
    p = json.loads((ROOT / "outputs/plans/PLN-E1001_v1.json").read_text())
    k = next(i for i in p["items"] if i["module_id"] == "M-KF-201")
    print("\nExample evaluation (E1001 / M-KF-201):")
    print("  task:", k["evaluation"]["task"])
    print("  criteria:", ", ".join(f"{c['name']} {int(c['weight']*100)}%" for c in k["evaluation"]["criteria"]))
    print("  rationale:", k["rationale"])


@section(6, "Human-in-the-loop approval (AI drafts, managers approve)")
def approvals():
    print(cli("approve", "--plan", "PLN-E1001", "--actor", "E1001", "--role", "Employee", expected_status=1).strip())
    print(cli("approve", "--plan", "PLN-E1001", "--actor", "M2001", "--role", "Manager").strip().splitlines()[-1])
    print(cli("approve", "--plan", "PLN-E1002", "--actor", "M2002", "--role", "Manager").strip().splitlines()[-1])
    print(cli("approve", "--plan", "PLN-E1003", "--actor", "M2004", "--role", "PoC manager").strip().splitlines()[-1])


@section(7, "Live work-schedule changes -> event-driven recalculation")
def events():
    for l in (ROOT / "data/landing/events/schedule_change_events.jsonl").read_text().splitlines():
        e = json.loads(l)
        print(f"  event {e['event_id']} {e['type']:<16} {e.get('employee_id', '<none>'):<7} {e.get('note', '')[:70]}")
    out = cli("listen")
    for line in out.splitlines():
        if any(k in line for k in ("timeline_recalculated", "event_quarantined", "duplicate_event")):
            print(line[:160])


@section(8, "Before vs after disruption (versioned timeline diffs)")
def diffs():
    for f in sorted((ROOT / "outputs/timeline_diffs").glob("*.json")):
        d = json.loads(f.read_text())
        print(f"{f.stem}  event={d['event_id']} end {d['old_last_end']} -> {d['new_last_end']}  "
              f"max shift {d['max_shift_days']}d  material={d['material']}  prereqs_ok={d['prereq_integrity']}  deadline={d['deadline_status']}")
        for r in d["changed_items"][:6]:
            end_shift = f"{r['end_shift_days']:+d}d" if r["end_shift_days"] is not None else "date unavailable"
            print(f"    {r['module_id']:<10} {r['status']:<11} end {r['old_end']} -> {r['new_end']} ({end_shift})  "
                  f"checkpoint {r['old_checkpoint']} -> {r['new_checkpoint']}")
    p = json.loads(sorted((ROOT / "outputs/plans").glob("PLN-E1003_v*.json"))[-1].read_text())
    print("\nPLN-E1003 latest:", p["deadline"]["status"], "late:", p["deadline"]["late_modules"])
    for o in p["deadline"]["options_for_human_decision"]:
        print("   option ->", o)


@section(9, "On-demand: a new Week-1 check-in arrives after the batch")
def on_demand():
    print(cli("simulate-arrival").strip().splitlines()[-1])
    out = cli("run", "--mode", "on-demand", "--employee", "E1005")
    keep = ("ingestion_complete", "schema_", "plan_generated", "run_finished", "features_materialized")
    for line in out.splitlines():
        if any(k in line for k in keep):
            print(line[:160])
    p = json.loads((ROOT / "outputs/plans/PLN-E1005_v1.json").read_text())
    _print_plan(p)


@section(10, "Versioning, lineage, rollback, RBAC")
def ops():
    print(cli("lineage", "--plan", "PLN-E1001", "--version", "2"))
    print(cli("rollback", "--plan", "PLN-E1001", "--to", "1").strip().splitlines()[-1],
          "(PMO cancelled the crunch; history kept append-only)")
    print(cli("access-demo"))


@section(11, "Monitoring, drift triggers and metrics")
def monitor():
    from pipeline.s6_ops.drift import run_drift_checks
    from pipeline.s6_ops.metrics import compute_metrics
    with contextlib.redirect_stdout(io.StringIO()):
        d = run_drift_checks()
        m = compute_metrics()
    for t in d["triggers"]:
        print(f"  TRIGGER {t['signal']}: {t['action'][:70]}  <- {t['reason'][:60]}")
    for e, b in m["business"].items():
        print(f"  {e}: precision {b['plan_precision_vs_SME']} recall {b['plan_recall_vs_SME']} rubric clarity {b['rubric_clarity']}")
    n = m["nfr"]
    print(f"  latency p50 {n['schedule_update_latency_ms_p50']} ms (target <2000) | lineage {n['auditability_plan_versions_with_full_lineage']:.0%} "
          f"| PII in Silver {n['pii_findings_in_silver']} | access decisions logged {n['access_decisions_logged']}")
    print(f"  DQ: {m['data_quality']}  | fairness DIR shift {m['ml_ai']['fairness_DIR_shift']} leave {m['ml_ai']['fairness_DIR_leave']}")


if __name__ == "__main__":
    for step in (data, batch, gates, features, plans, approvals, events, diffs, on_demand, ops, monitor):
        try:
            step()
        except subprocess.CalledProcessError as error:
            sys.stderr.write(error.stdout or "")
            sys.stderr.write(error.stderr or "")
            raise SystemExit(error.returncode) from error
