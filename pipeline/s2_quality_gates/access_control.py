"""Role- and relationship-based access control with an append-only audit trail (DPDP 'reasonable security
safeguards' + HR confidentiality). Every read through `fetch()` is authorised and logged, allowed or not.
"""
from __future__ import annotations

import json

import pandas as pd

from pipeline.common import LOGS, SILVER, audit, load_yaml
from pipeline.s3_storage import oltp

POLICY = load_yaml("rbac_policy.yaml")


def _relationship_ok(qual: str, actor: str, emp: str | None) -> bool:
    if qual == "any":
        return True
    if emp is None:
        return False
    e = pd.read_parquet(SILVER / "employees.parquet").set_index("employee_id")
    if emp not in e.index:
        return False
    row = e.loc[emp]
    if qual == "self":
        return actor == emp
    if qual == "manager_of":
        return actor == row["manager_id"]
    if qual == "lnd_partner_of":
        return actor == row["lnd_partner_id"]
    if qual == "any_promotion_nominee":
        return row["track"] == "promotion"
    if qual == "reviewer_of":
        con = oltp.connect()
        hit = con.execute("SELECT 1 FROM plan_items WHERE plan_id=? AND reviewer LIKE ?", (f"PLN-{emp}", f"%{actor}%")).fetchone()
        con.close()
        return bool(hit)
    return False


def authorize(actor: str, role: str, data_class: str, employee_id: str | None = None) -> tuple[bool, str]:
    quals = POLICY["grants"].get(role, {}).get(data_class)
    if not quals:
        reason = POLICY["field_masks"].get(role, {}).get(data_class) or f"role '{role}' has no grant on '{data_class}'"
        ok = False
    else:
        ok = any(_relationship_ok(q, actor, employee_id) for q in quals)
        reason = f"granted via {quals}" if ok else f"relationship check failed {quals}"
    audit(actor, f"READ:{data_class}", f"employee/{employee_id}", decision="ALLOW" if ok else "DENY", role=role, reason=reason)
    return ok, reason


def fetch(actor: str, role: str, data_class: str, employee_id: str):
    ok, reason = authorize(actor, role, data_class, employee_id)
    if not ok:
        return {"decision": "DENY", "reason": reason}
    if data_class == "learning_plan":
        con = oltp.connect()
        plan = oltp.latest_plan(con, f"PLN-{employee_id}")
        con.close()
        if role == "sme_assessor":
            plan = {"plan_id": plan["plan_id"], "items": [i for i in plan["items"] if actor in i["evaluation"]["reviewer"]]}
        return {"decision": "ALLOW", "reason": reason, "data": plan}
    if data_class == "interview_notes":
        fi = pd.read_parquet(SILVER / "feedback_items.parquet")
        return {"decision": "ALLOW", "reason": reason, "data": fi[(fi.employee_id == employee_id) & (fi.source == "interview")].to_dict("records")}
    if data_class == "capacity_summary":
        from pipeline.s4_feature_store.store import get_online_features
        f = get_online_features(employee_id, ["weekly_available_learning_hours", "high_load_windows"])
        return {"decision": "ALLOW", "reason": reason, "data": f}
    return {"decision": "ALLOW", "reason": reason, "data": f"<{data_class} for {employee_id}>"}


def access_demo() -> list[dict]:
    cases = [
        ("M2001", "manager", "interview_notes", "E1001", "Hiring manager reads own new hire's interview notes"),
        ("LD01", "lnd_partner", "interview_notes", "E1001", "L&D partner tries to read raw interview notes"),
        ("LD01", "lnd_partner", "learning_plan", "E1001", "L&D partner reads plan of assigned employee"),
        ("M2001", "manager", "promotion_inputs", "E1002", "Another team's manager tries to read promotion inputs"),
        ("PC01", "promotion_committee", "promotion_inputs", "E1002", "Promotion committee reads nominee inputs"),
        ("M2003", "manager", "calendar_details", "E1003", "Manager tries to read calendar details"),
        ("M2003", "manager", "capacity_summary", "E1003", "Manager reads capacity summary (hours only)"),
        ("S3001", "sme_assessor", "learning_plan", "E1001", "SME reads only the modules they assess"),
        ("E1001", "employee", "learning_plan", "E1001", "Employee reads own plan (DPDP right to access)"),
        ("E1001", "employee", "learning_plan", "E1002", "Employee tries to read a colleague's plan"),
    ]
    out = []
    for actor, role, dc, emp, desc in cases:
        r = fetch(actor, role, dc, emp)
        n = len(r["data"]["items"]) if r["decision"] == "ALLOW" and isinstance(r.get("data"), dict) and "items" in r["data"] else None
        out.append({"scenario": desc, "actor": actor, "role": role, "data_class": dc, "employee": emp,
                    "decision": r["decision"], "reason": r.get("reason", "granted"), **({"items_visible": n} if n is not None else {})})
    (LOGS.parent / "outputs" / "access_control_demo.json").write_text(json.dumps(out, indent=2))
    return out
