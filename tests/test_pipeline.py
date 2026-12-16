"""Acceptance tests mapped to the assignment requirements (run: python -m pytest -q)."""
import json
from datetime import date

import pandas as pd
import pytest

from pipeline.common import OUTPUTS, QUARANTINE, SILVER, load_yaml
from pipeline.s2_quality_gates import gates, pii
from pipeline.s3_storage import oltp


# ----------------------------------------------------------------------------- quality gates
def test_case4_malformed_employee_is_quarantined_with_reasons():
    q = json.loads((QUARANTINE / "records" / "employee" / "E1004.json").read_text())
    rules = {f["rule"] for f in q["findings"]}
    assert q["verdict"] == "QUARANTINE"
    assert {"SCH-001", "LOG-001", "REF-003"} <= rules          # missing JD version, contradictions, unknown manager
    assert "E1004" not in set(pd.read_parquet(SILVER / "employees.parquet")["employee_id"])


def test_exposed_government_id_blocks_document_and_never_reaches_silver():
    q = json.loads((QUARANTINE / "records" / "resume" / "E1004.json").read_text())
    assert any(f["rule"] == "PII-002" for f in q["findings"])
    assert "4821 7730 1956" not in json.dumps(q)                  # quarantine copy is masked too


def test_valid_cases_pass_and_contact_pii_is_masked():
    qr = pd.read_parquet(SILVER / "quality_results.parquet")
    emp = qr[qr.record_type == "employee"].set_index("record_id")["verdict"]
    assert emp["E1001"] == "PASS" and emp["E1002"] == "PASS" and emp["E1003"] == "WARN"   # E1003: deprecated JD remapped
    docs = pd.read_parquet(SILVER / "documents.parquet")
    txt = docs[docs.employee_id == "E1001"]["masked_text"].iloc[0]
    assert "aarav.mehta@" not in txt and "98200" not in txt and "<EMAIL:" in txt


def test_no_pii_in_silver_analytics_tables():
    m = json.loads((OUTPUTS / "metrics_report.json").read_text())
    assert m["nfr"]["pii_findings_in_silver"] == 0


def test_feedback_conflict_is_flagged_not_silently_resolved():
    fc = pd.read_parquet(SILVER / "feedback_conflicts.parquet")
    assert "stakeholder_management" in set(fc[fc.employee_id == "E1002"]["skill"])


def test_malformed_event_quarantined_and_duplicate_ignored():
    stats = json.loads((OUTPUTS / "event_listener_stats.json").read_text())
    assert stats["quarantined"] == 1 and stats["duplicates"] == 1 and stats["applied"] == 4
    assert (QUARANTINE / "events" / "EV-9005.json").exists()


def test_pii_masker_unit():
    masked, f = pii.mask("Call +91 98200 11223 or mail a.b@x.com, Aadhaar 4821 7730 1956")
    assert pii.max_severity(f) == "HIGH" and "98200" not in masked and "4821" not in masked


# ------------------------------------------------------------------- feature store / leakage
def test_no_training_serving_skew():
    rep = json.loads((OUTPUTS / "feature_skew_report.json").read_text())
    assert all(e["status"] == "OK" and not e["mismatches"] for e in rep["entities"])


def test_point_in_time_excludes_future_appraisal():
    from pipeline.s4_feature_store import store
    now = store.compute_online("E1002", "2026-12-11")
    later = store.compute_online("E1002", "2027-04-15")
    assert now["appraisal_cycles_used"] == 3 and later["appraisal_cycles_used"] == 4


def test_registry_lint_blocks_leaky_feature(tmp_path, monkeypatch):
    from pipeline.s4_feature_store import store
    reg = load_yaml("feature_registry.yaml")
    reg["features"].append({"name": "bad", "entity": "employee", "sources": ["post_training_score"], "pit": True})
    monkeypatch.setattr(store, "load_yaml", lambda n: reg if n == "feature_registry.yaml" else load_yaml(n))
    assert any("post_training_score" in p for p in store.lint_registry())


def test_guarded_model_is_fair_and_leaky_variant_is_inflated():
    bt = json.loads((OUTPUTS / "leakage_fairness_backtest.json").read_text())["variants"]
    c, a, b = bt["C_guarded_deployed"], bt["A_leaky_random_split"], bt["B_biased_label_and_proxies"]
    assert c["fairness_pass"] and not b["fairness_pass"]
    assert a["auc"] > c["auc_vs_true_outcome"] + 0.1
    protected = set(load_yaml("feature_registry.yaml")["policy"]["protected_or_proxy_attributes"])
    assert not protected & set(c["features"])


# ---------------------------------------------------------------------- plans & schedule
def _versions(pid):
    con = oltp.connect()
    rows = con.execute("SELECT version, plan_json FROM plan_versions WHERE plan_id=? ORDER BY version", (pid,)).fetchall()
    con.close()
    return [json.loads(r["plan_json"]) for r in rows]


@pytest.mark.parametrize("pid", ["PLN-E1001", "PLN-E1002", "PLN-E1003"])
def test_prerequisites_respected_in_every_version(pid):
    for p in _versions(pid):
        pos = {i["module_id"]: i for i in p["items"]}
        for i in p["items"]:
            for pre in i["prereqs"]:
                assert pos[pre]["end"] <= i["start"], (p["version"], pre, i["module_id"])


@pytest.mark.parametrize("pid", ["PLN-E1001", "PLN-E1002", "PLN-E1003"])
def test_every_module_has_complete_evaluation(pid):
    for i in _versions(pid)[0]["items"]:
        e = i["evaluation"]
        assert e["task"] and e["criteria"] and e["pass_threshold"] is not None and e["reviewer"] and e["checkpoint_date"]


def test_checkpoints_never_on_leave_or_holiday():
    p = _versions("PLN-E1002")[-1]
    leave = {f"2027-01-{d:02d}" for d in range(18, 30)}
    hol = {"2026-12-25", "2027-01-01", "2027-01-26"}
    for i in p["items"]:
        assert i["evaluation"]["checkpoint_date"] not in leave | hol


def test_release_crunch_pushes_timeline_and_records_diff():
    v1, v2 = _versions("PLN-E1001")[:2]
    assert v2["summary"]["last_end"] > v1["summary"]["last_end"]
    d = json.loads((OUTPUTS / "timeline_diffs" / "PLN-E1001_v1_to_v2.json").read_text())
    assert d["material"] and d["prereq_integrity"] and d["max_shift_days"] > 0
    assert any(i["status"] == "COMPLETED" for i in v2["items"])     # work done before the event is frozen


def test_poc_deadline_pull_in_flags_risk_for_human_decision():
    last = _versions("PLN-E1003")[-1]
    assert last["deadline"]["status"] == "AT_RISK" and last["status"] == "PENDING_ACK"
    assert last["deadline"]["options_for_human_decision"]


def test_ai_never_auto_approves():
    con = oltp.connect()
    approvals = con.execute("SELECT actor, role FROM approvals").fetchall()
    con.close()
    assert all(a["actor"].startswith("M") for a in approvals)         # only humans (managers) approve
    for pid in ("PLN-E1001", "PLN-E1002", "PLN-E1003"):
        assert _versions(pid)[0]["status"] in ("PENDING_APPROVAL", "APPROVED")
    assert "never approves" in _versions("PLN-E1002")[0]["capstone"]["decision"]


def test_full_lineage_on_every_plan_version():
    m = json.loads((OUTPUTS / "metrics_report.json").read_text())
    assert m["nfr"]["auditability_plan_versions_with_full_lineage"] == 1.0


def test_schedule_update_latency_under_target():
    con = oltp.connect()
    lat = [r["latency_ms"] for r in con.execute("SELECT latency_ms FROM processed_events")]
    con.close()
    assert lat and max(lat) < 2000


# ------------------------------------------------------------------ ingestion contracts, options, on-demand
def test_schema_contract_violation_is_quarantined_at_ingestion():
    r = json.loads((QUARANTINE / "files" / "calendar_availability_teamB.csv.reason.json").read_text())
    assert r["rule"] == "ING-001" and "learning_hours_committed" in r["reason"]


def test_schema_drift_is_logged_but_file_ingested():
    qr = pd.read_parquet(SILVER / "quality_results.parquet")
    drift = qr[(qr.rules == "ING-002") & (qr.record_id == "calendar_availability.csv")]
    assert len(drift) == 1 and drift.iloc[0]["verdict"] == "WARN"
    cal = pd.read_parquet(SILVER / "calendar.parquet")
    assert {"E1001", "E1002", "E1003"} <= set(cal.employee_id)


def test_at_risk_poc_options_are_costed():
    opts = _versions("PLN-E1003")[-1]["deadline"]["options_for_human_decision"]
    assert "h/week" in opts[0] and " h)" in opts[1] and "move the demo to 2027-" in opts[2]


def test_on_demand_run_plans_only_the_new_hire():
    p = _versions("PLN-E1005")[0]
    ids = [i["module_id"] for i in p["items"]]
    assert p["trigger"] == "ON_DEMAND" and "M-AF-201" in ids and "M-DBT-201" in ids
    assert ids.index("M-DM-201") < ids.index("M-DBT-201")          # dbt needs dimensional modelling first
    assert len(_versions("PLN-E1001")) == 2                          # existing plans untouched by the on-demand run
