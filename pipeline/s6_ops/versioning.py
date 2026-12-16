"""Versioning & lineage: content-addressed manifests (DVC-style) for datasets, plus hashes of feature
definitions, scoring rules/prompts and the model. Plans are versioned append-only in the OLTP store, so
any plan version can be reproduced (same manifest + same code versions) or rolled back.
"""
from __future__ import annotations

import json
import subprocess

from pipeline.common import BRONZE, LOGGER, OUTPUTS, ROOT, RUN_ID, SILVER, VERSIONS, now_iso, read_json, sha256_file, sha256_obj, write_json
from pipeline.s3_storage import oltp

STAGE = "s6_versioning"


def data_manifest() -> dict:
    files = []
    for layer, base in (("bronze", BRONZE), ("silver", SILVER)):
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.name.endswith(".meta.json") and p.name != "_manifest.jsonl":
                files.append({"layer": layer, "path": str(p.relative_to(base.parent)), "sha256": sha256_file(p),
                              "bytes": p.stat().st_size})
    mid = "dm-" + sha256_obj([f["sha256"] for f in files])[:12]
    m = {"manifest_id": mid, "created_at": now_iso(), "run_id": RUN_ID, "files": files}
    write_json(VERSIONS / "data_manifests" / f"{mid}.json", m)
    return m


def code_version() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        from pipeline.common import sha256_bytes
        blob = b"".join(p.read_bytes() for p in sorted((ROOT / "pipeline").rglob("*.py")))
        return "src-" + sha256_bytes(blob)[:10]


def snapshot_run(extra: dict) -> dict:
    """Record of one pipeline run: which data, code, features, rules, model produced which plan versions."""
    rec = {"run_id": RUN_ID, "finished_at": now_iso(), "code_version": code_version(), **extra}
    write_json(VERSIONS / "runs" / f"{RUN_ID}.json", rec)
    with open(VERSIONS / "lineage_index.jsonl", "a") as f:
        f.write(json.dumps({k: rec.get(k) for k in ("run_id", "finished_at", "code_version", "data_manifest_id",
                                                    "feature_def_version", "rules_version", "model_version")}) + "\n")
    LOGGER.log(STAGE, "run_snapshot_written", **{k: rec.get(k) for k in ("data_manifest_id", "feature_def_version", "rules_version", "model_version", "code_version")})
    return rec


def rollback(plan_id: str, to_version: int, actor: str = "lnd-admin") -> int:
    """Rollback = append a NEW version whose content equals an older version (history is never rewritten)."""
    from pipeline.s5_plan_engine.planner import persist_plan
    con = oltp.connect()
    old = oltp.plan_version(con, plan_id, to_version)
    cur = con.execute("SELECT current_version FROM plans WHERE plan_id=?", (plan_id,)).fetchone()["current_version"]
    con.close()
    if old is None:
        raise ValueError(f"{plan_id} v{to_version} not found")
    old["status"] = "PENDING_ACK"
    old["generated_at"] = now_iso()
    old["trigger"] = f"ROLLBACK to v{to_version} by {actor}"
    v = persist_plan(old, "ROLLBACK", f"v{cur}->v{to_version}", {"rolled_back_from": cur, "restored_version": to_version})
    LOGGER.log(STAGE, "plan_rolled_back", plan=plan_id, from_version=cur, restored=to_version, new_version=v)
    return v


def reproduce_check(plan_id: str, version: int) -> dict:
    """Show the lineage needed to reproduce a plan version."""
    con = oltp.connect()
    r = con.execute("SELECT * FROM plan_versions WHERE plan_id=? AND version=?", (plan_id, version)).fetchone()
    con.close()
    out = {k: r[k] for k in ("plan_id", "version", "trigger", "trigger_ref", "data_manifest_id", "feature_def_version",
                             "rules_version", "model_version", "run_id")}
    mf = VERSIONS / "data_manifests" / f"{out['data_manifest_id']}.json"
    out["data_manifest_present"] = mf.exists()
    out["n_files_in_manifest"] = len(read_json(mf)["files"]) if mf.exists() else 0
    write_json(OUTPUTS / "lineage" / f"{plan_id}_v{version}.json", out)
    return out
