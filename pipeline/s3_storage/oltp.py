"""Low-latency operational store (OLTP, SQLite in the prototype; PostgreSQL in production).

Holds the *live* state the apps read/write with millisecond latency: active plans and their immutable
version history, plan items, processed events (idempotency), approvals, online feature values and the
access-audit log. Every plan version stores its lineage (data manifest, feature-def, rules, model versions).
"""
from __future__ import annotations

import json
import sqlite3

from pipeline.common import OLTP_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS plans (
  plan_id TEXT PRIMARY KEY, employee_id TEXT NOT NULL, track TEXT NOT NULL, status TEXT NOT NULL,
  current_version INTEGER NOT NULL, approver_role TEXT, approved_by TEXT, approved_at TEXT,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS plan_versions (
  plan_id TEXT NOT NULL, version INTEGER NOT NULL, created_at TEXT NOT NULL, trigger TEXT NOT NULL,
  trigger_ref TEXT, status TEXT NOT NULL, plan_json TEXT NOT NULL, diff_json TEXT,
  data_manifest_id TEXT, feature_def_version TEXT, rules_version TEXT, model_version TEXT, run_id TEXT,
  PRIMARY KEY (plan_id, version));
CREATE TABLE IF NOT EXISTS plan_items (
  plan_id TEXT, version INTEGER, seq INTEGER, module_id TEXT, title TEXT, skill TEXT, hours REAL,
  start_date TEXT, end_date TEXT, checkpoint_date TEXT, reviewer TEXT, rubric TEXT, pass_threshold REAL,
  status TEXT, must_have INTEGER, rationale TEXT, PRIMARY KEY (plan_id, version, seq));
CREATE TABLE IF NOT EXISTS processed_events (
  event_id TEXT PRIMARY KEY, employee_id TEXT, received_at TEXT, result TEXT, plan_version INTEGER, latency_ms REAL);
CREATE TABLE IF NOT EXISTS approvals (
  plan_id TEXT, version INTEGER, actor TEXT, role TEXT, decision TEXT, comment TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS online_features (
  entity_id TEXT, feature_name TEXT, value_json TEXT, as_of TEXT, feature_def_version TEXT, updated_at TEXT,
  PRIMARY KEY (entity_id, feature_name));
CREATE TABLE IF NOT EXISTS notifications (
  ts TEXT, recipient_role TEXT, employee_id TEXT, plan_id TEXT, message TEXT);
"""


def connect():
    con = sqlite3.connect(OLTP_DB)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    return con


def latest_plan(con, plan_id: str) -> dict | None:
    row = con.execute("SELECT plan_json FROM plan_versions WHERE plan_id=? ORDER BY version DESC LIMIT 1", (plan_id,)).fetchone()
    return json.loads(row["plan_json"]) if row else None


def plan_version(con, plan_id: str, version: int) -> dict | None:
    row = con.execute("SELECT plan_json FROM plan_versions WHERE plan_id=? AND version=?", (plan_id, version)).fetchone()
    return json.loads(row["plan_json"]) if row else None


def save_plan_version(con, plan: dict, trigger: str, trigger_ref: str | None, diff: dict | None, lineage: dict, run_id: str):
    pid = plan["plan_id"]
    cur = con.execute("SELECT current_version FROM plans WHERE plan_id=?", (pid,)).fetchone()
    version = (cur["current_version"] + 1) if cur else 1
    plan["version"] = version
    status = plan["status"]
    if cur:
        con.execute("UPDATE plans SET current_version=?, status=?, updated_at=? WHERE plan_id=?",
                    (version, status, plan["generated_at"], pid))
    else:
        con.execute("INSERT INTO plans VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (pid, plan["employee_id"], plan["track"], status, version, plan.get("approver_role"),
                     None, None, plan["generated_at"], plan["generated_at"]))
    con.execute("INSERT INTO plan_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (pid, version, plan["generated_at"], trigger, trigger_ref, status, json.dumps(plan, default=str),
                 json.dumps(diff, default=str) if diff else None, lineage.get("data_manifest_id"),
                 lineage.get("feature_def_version"), lineage.get("rules_version"), lineage.get("model_version"), run_id))
    for it in plan["items"]:
        con.execute("INSERT INTO plan_items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (pid, version, it["seq"], it["module_id"], it["title"], it["skill"], it["hours"], it["start"], it["end"],
                     it["evaluation"]["checkpoint_date"], it["evaluation"]["reviewer"],
                     f"{it['evaluation']['rubric_id']} v{it['evaluation']['rubric_version']}",
                     it["evaluation"]["pass_threshold"], it["status"], int(it.get("must_have", True)), it["rationale"]))
    con.commit()
    return version
