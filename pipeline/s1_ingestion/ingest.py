"""Stage 1: ingestion into the immutable Raw (Bronze) layer.

For every configured source the connector:
  1. reads the file (with retry + exponential backoff on TransientError),
  2. fingerprints it (SHA-256) and skips it if the source file is unchanged (idempotent),
  3. checks the container format parses (csv/json/text); unparsable files go to quarantine,
     and checks CSV headers against config/schema_contracts.yaml (missing required column -> quarantine,
     unexpected new column -> schema-drift warning, file still ingested),
  4. copies it into bronze/<category>/<source>/<ingest_date>/<sha256>/ with a sidecar envelope (.meta.json)
     holding provenance: source system, owner, original path, hash, size, ingested_at, run_id,
  5. appends to the bronze manifest and writes a structured audit record.
Bronze is append-only and readable only by the platform service account (see config/rbac_policy.yaml).
"""
from __future__ import annotations

import csv
import io
import json
import shutil
from datetime import date

from pipeline.common import (BRONZE, LANDING, LOGGER, QUARANTINE, RUN_ID, TransientError, audit, load_yaml,
                             now_iso, retry, sha256_bytes, write_json)

STAGE = "s1_ingestion"
MANIFEST = BRONZE / "_manifest.jsonl"
_failure_budget: dict[str, int] = {}


def _latest_by_source() -> dict:
    latest = {}
    if MANIFEST.exists():
        for line in MANIFEST.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                latest[(entry["source"], entry["original_path"])] = entry
    return latest


def _read_with_faults(path, source: dict) -> bytes:
    """Connector read. `simulate_transient_failures: N` makes the first N reads fail (e.g. HRMS API timeout)."""
    remaining = _failure_budget.setdefault(source["name"], int(source.get("simulate_transient_failures", 0)))
    if remaining > 0:
        _failure_budget[source["name"]] = remaining - 1
        raise TransientError(f"{source['name']}: upstream timeout (simulated HTTP 504)")
    return path.read_bytes()


def _format_ok(raw: bytes, fmt: str) -> tuple[bool, str]:
    try:
        text = raw.decode("utf-8")
        if fmt == "json":
            json.loads(text)
        elif fmt == "csv":
            rows = list(csv.reader(io.StringIO(text)))
            if len(rows) < 2:
                return False, "csv has no data rows"
            width = len(rows[0])
            bad = [i for i, r in enumerate(rows[1:], 2) if r and len(r) != width]
            if bad:
                return False, f"ragged csv rows {bad[:5]}"
        elif not text.strip():
            return False, "empty document"
        return True, ""
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def _schema_check(raw: bytes, source: str, contracts: dict) -> tuple[list[str], list[str]]:
    c = contracts.get(source)
    if not c:
        return [], []
    header = next(csv.reader(io.StringIO(raw.decode("utf-8"))))
    missing = [x for x in c["required"] if x not in header]
    extra = [x for x in header if x not in c["known"]]
    return missing, extra


def _quarantine_file(f, env: dict, reason: str, rule: str):
    qdir = QUARANTINE / "files"
    qdir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, qdir / f.name)
    write_json(qdir / f"{f.name}.reason.json", {**env, "rule": rule, "reason": reason, "stage": STAGE})


def ingest_all() -> dict:
    cfg = load_yaml("pipeline.yaml")["ingestion"]
    contracts = load_yaml("schema_contracts.yaml")["contracts"]
    rcfg = cfg["retry"]
    reader = retry(rcfg["max_attempts"], rcfg["base_delay_s"], STAGE)(_read_with_faults)
    latest = _latest_by_source()
    stats = {"ingested": 0, "skipped_duplicate": 0, "format_rejected": 0, "schema_rejected": 0, "schema_drift": 0,
             "retries_used": 0, "by_category": {}}
    today = date.today().isoformat()
    for src in cfg["sources"]:
        files = sorted((LANDING / src["path"]).glob(src["pattern"]))
        if not files:
            LOGGER.log(STAGE, "source_empty", "WARN", source=src["name"])
            continue
        for f in files:
            if not f.is_file():
                continue
            before = _failure_budget.get(src["name"], int(src.get("simulate_transient_failures", 0)))
            raw = reader(f, src)
            stats["retries_used"] += max(0, before - _failure_budget.get(src["name"], 0))
            h = sha256_bytes(raw)
            original_path = str(f.relative_to(LANDING))
            key = (src["name"], original_path)
            if latest.get(key, {}).get("content_hash") == h:
                stats["skipped_duplicate"] += 1
                LOGGER.log(STAGE, "duplicate_skipped", source=src["name"], file=f.name)
                continue
            ok, why = _format_ok(raw, src["format"])
            env = {"source": src["name"], "category": src["category"], "owner": src["owner"], "format": src["format"],
                   "original_path": original_path, "file_name": f.name, "content_hash": h,
                   "size_bytes": len(raw), "ingested_at": now_iso(), "run_id": RUN_ID, "ingest_date": today}
            if not ok:
                _quarantine_file(f, env, why, "ING-000")
                stats["format_rejected"] += 1
                LOGGER.log(STAGE, "format_rejected_quarantined", "WARN", source=src["name"], file=f.name, reason=why)
                continue
            if src["format"] == "csv":
                missing, extra = _schema_check(raw, src["name"], contracts)
                if missing:
                    _quarantine_file(f, env, f"schema contract: missing required column(s) {missing}", "ING-001")
                    stats["schema_rejected"] += 1
                    LOGGER.log(STAGE, "schema_contract_violation_quarantined", "WARN", source=src["name"], file=f.name, missing=missing)
                    audit("svc-ingestion", "QUARANTINE_FILE", f.name, decision="BLOCK", rule="ING-001")
                    continue
                if extra:
                    env["schema_drift"] = extra
                    stats["schema_drift"] += 1
                    LOGGER.log(STAGE, "schema_drift_new_columns", "WARN", source=src["name"], file=f.name, new_columns=extra)
            dest_dir = BRONZE / src["category"] / src["name"] / today / h
            dest_dir.mkdir(parents=True, exist_ok=True)
            blob = dest_dir / f.name
            env["bronze_path"] = str(blob.relative_to(BRONZE))
            try:
                with blob.open("xb") as stream:
                    stream.write(raw)
            except FileExistsError:
                if sha256_bytes(blob.read_bytes()) != h:
                    raise ValueError(f"Bronze content hash mismatch: {env['bronze_path']}")
            sidecar = dest_dir / f"{f.name}.meta.json"
            if not sidecar.exists():
                write_json(sidecar, env)
            with open(MANIFEST, "a", encoding="utf-8") as m:
                m.write(json.dumps(env) + "\n")
            latest[key] = env
            stats["ingested"] += 1
            stats["by_category"][src["category"]] = stats["by_category"].get(src["category"], 0) + 1
            audit("svc-ingestion", "WRITE_BRONZE", env["bronze_path"], source=src["name"], content_hash=h[:16])
        LOGGER.log(STAGE, "source_done", source=src["name"], files=len(files))
    LOGGER.log(STAGE, "ingestion_complete", **{k: v for k, v in stats.items() if k != "by_category"})
    return stats


def latest_bronze(source: str) -> list[dict]:
    """Envelopes of the latest version of each file for a source (Bronze keeps every version)."""
    return [entry for (source_name, _), entry in _latest_by_source().items() if source_name == source]


def read_bronze(env: dict) -> str:
    content = (BRONZE / env["bronze_path"]).read_bytes()
    if sha256_bytes(content) != env["content_hash"]:
        raise ValueError(f"Bronze content hash mismatch: {env['bronze_path']}")
    return content.decode("utf-8")


if __name__ == "__main__":
    ingest_all()
