"""Unified feature store: registry + offline store (DuckDB) + online store (SQLite) + skew check.

  offline  get_historical_features(entity, as_of)  -> snapshot built from the DuckDB warehouse with a
                                                      point-in-time filter pushed into SQL
  online   get_online_features(entity)             -> low-latency read of the latest materialised values
  online   compute_online(entity, as_of)           -> on-demand compute from the operational (Silver) copy
Both compute paths call the same transforms.compute_entity_features().
"""
from __future__ import annotations

import inspect
import json
import time

import duckdb
import pandas as pd

from pipeline.common import CONFIG, FEATURE_DIR, LOGGER, OUTPUTS, RUN_ID, SILVER, WAREHOUSE_DB, load_yaml, now_iso, sha256_bytes, write_json
from pipeline.s3_storage import oltp
from pipeline.s4_feature_store import transforms as T

STAGE = "s4_feature_store"


def feature_def_version() -> str:
    blob = (CONFIG / "feature_registry.yaml").read_bytes() + inspect.getsource(T).encode()
    return "fdv-" + sha256_bytes(blob)[:12]


def lint_registry() -> list[str]:
    """Static leakage / fairness lint of the registry. Fails the pipeline on violation."""
    reg = load_yaml("feature_registry.yaml")
    forbidden = set(reg["policy"]["forbidden_source_columns"])
    protected = set(reg["policy"]["protected_or_proxy_attributes"])
    problems = []
    for f in reg["features"]:
        for s in f.get("sources", []):
            if s in forbidden:
                problems.append(f"{f['name']}: source '{s}' is an outcome/label column")
        if f.get("pit") is None:
            problems.append(f"{f['name']}: point-in-time flag missing")
    for x in reg["model_inputs"]["ramp_risk_model"]:
        if x in forbidden or x in protected:
            problems.append(f"model input '{x}' is forbidden/protected")
    if reg["model_inputs"]["label"] == "completed_calendar_on_time":
        problems.append("label is the biased calendar on-time flag")
    if forbidden - T.LEAKY_COLUMNS:
        problems.append("transforms.LEAKY_COLUMNS out of sync with registry")
    return problems


# --------------------------------------------------------------------------------- snapshots
def offline_snapshot(as_of: str) -> T.Snapshot:
    con = duckdb.connect(str(WAREHOUSE_DB), read_only=True)
    tables = {}
    try:
        existing = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        for t in T.PIT_TABLES + T.REF_TABLES:
            if t not in existing:
                continue
            cols = [r[0] for r in con.execute(f"DESCRIBE {t}").fetchall()]
            if "event_ts" in cols and t in T.PIT_TABLES:
                df = con.execute(f"SELECT * FROM {t} WHERE substr(CAST(event_ts AS VARCHAR),1,10) <= ?", [as_of[:10]]).df()
            else:
                df = con.execute(f"SELECT * FROM {t}").df()
            tables[t] = T.pit_filter(df, as_of) if t in T.PIT_TABLES or "effective_from" in df.columns else df
    finally:
        con.close()
    return T.Snapshot(as_of, tables)


def online_snapshot(as_of: str) -> T.Snapshot:
    tables = {}
    for t in T.PIT_TABLES + T.REF_TABLES:
        p = SILVER / f"{t}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            tables[t] = T.pit_filter(df, as_of) if t in T.PIT_TABLES or "effective_from" in df.columns else df
    return T.Snapshot(as_of, tables)


def get_historical_features(emp: str, as_of: str) -> dict:
    return T.compute_entity_features(offline_snapshot(as_of), emp)


def compute_online(emp: str, as_of: str) -> dict:
    return T.compute_entity_features(online_snapshot(as_of), emp)


def write_online(emp: str, feats: dict, as_of: str, fdv: str):
    con = oltp.connect()
    for k, v in feats.items():
        con.execute("INSERT OR REPLACE INTO online_features VALUES (?,?,?,?,?,?)",
                    (emp, k, json.dumps(v, default=str), as_of, fdv, now_iso()))
    con.commit(); con.close()


def get_online_features(emp: str, names: list[str] | None = None) -> dict:
    con = oltp.connect()
    rows = con.execute("SELECT feature_name, value_json FROM online_features WHERE entity_id=?", (emp,)).fetchall()
    con.close()
    return {r["feature_name"]: json.loads(r["value_json"]) for r in rows if not names or r["feature_name"] in names}


def _write_offline(rows: list[dict]):
    con = duckdb.connect(str(WAREHOUSE_DB))
    con.execute("""CREATE TABLE IF NOT EXISTS offline_features (entity_id VARCHAR, as_of VARCHAR, feature_name VARCHAR,
                   value_json VARCHAR, feature_def_version VARCHAR, run_id VARCHAR, materialized_at VARCHAR)""")
    for r in rows:
        con.execute("DELETE FROM offline_features WHERE entity_id=? AND as_of=? AND feature_name=? AND feature_def_version=?",
                    [r["entity_id"], r["as_of"], r["feature_name"], r["feature_def_version"]])
        con.execute("INSERT INTO offline_features VALUES (?,?,?,?,?,?,?)",
                    [r["entity_id"], r["as_of"], r["feature_name"], r["value_json"], r["feature_def_version"], RUN_ID, now_iso()])
    con.close()


def materialize(employees: list[str] | None = None) -> dict:
    problems = lint_registry()
    if problems:
        LOGGER.log(STAGE, "registry_lint_failed", "ERROR", problems=problems)
        raise ValueError(f"feature registry lint failed: {problems}")
    fdv = feature_def_version()
    emps = pd.read_parquet(SILVER / "employees.parquet")
    if employees:
        emps = emps[emps["employee_id"].isin(employees)]
    skew_report, offline_rows = [], []
    for _, e in emps.iterrows():
        as_of = e["plan_as_of"]
        t0 = time.perf_counter()
        off = get_historical_features(e["employee_id"], as_of)
        t1 = time.perf_counter()
        on = compute_online(e["employee_id"], as_of)
        t2 = time.perf_counter()
        mism = [k for k in off if json.dumps(off[k], sort_keys=True, default=str) != json.dumps(on.get(k), sort_keys=True, default=str)]
        skew_report.append({"employee_id": e["employee_id"], "as_of": as_of, "features_compared": len(off),
                            "mismatches": mism, "status": "OK" if not mism else "SKEW",
                            "offline_ms": round((t1 - t0) * 1000, 1), "online_ms": round((t2 - t1) * 1000, 1)})
        for k, v in off.items():
            offline_rows.append({"entity_id": e["employee_id"], "as_of": as_of, "feature_name": k,
                                 "value_json": json.dumps(v, default=str), "feature_def_version": fdv})
        write_online(e["employee_id"], on, as_of, fdv)
        LOGGER.log(STAGE, "features_materialized", employee=e["employee_id"], as_of=as_of, n=len(on),
                   skew="OK" if not mism else f"SKEW:{mism}")
    _write_offline(offline_rows)
    mods = pd.read_parquet(SILVER / "modules.parquet")
    depth = T.module_prereq_depth(mods)
    write_json(FEATURE_DIR / "module_features.json", {"feature_def_version": fdv, "module_prereq_depth": depth})
    write_json(OUTPUTS / "feature_skew_report.json", {"run_id": RUN_ID, "feature_def_version": fdv, "entities": skew_report})
    # human-readable feature metadata snapshot (for the report)
    reg = load_yaml("feature_registry.yaml")
    write_json(FEATURE_DIR / "registry_snapshot.json", {"feature_def_version": fdv, **reg})
    if any(r["status"] != "OK" for r in skew_report):
        raise RuntimeError("training-serving skew detected")
    return {"feature_def_version": fdv, "entities": len(skew_report), "skew": "none"}


if __name__ == "__main__":
    print(materialize())
