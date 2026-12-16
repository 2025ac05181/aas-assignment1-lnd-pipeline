"""Shared utilities: paths, structured JSON logging, audit log, hashing, retries, atomic writes."""
from __future__ import annotations

import functools
import hashlib
import json
import os
import random
import sys
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
LANDING = ROOT / "data" / "landing"
LAKE = ROOT / "lakehouse"
BRONZE = LAKE / "bronze"
SILVER = LAKE / "silver"
QUARANTINE = LAKE / "quarantine"
WAREHOUSE_DB = LAKE / "warehouse.duckdb"
OLTP_DB = LAKE / "oltp.sqlite"
VECTOR_DIR = LAKE / "vector_store"
FEATURE_DIR = LAKE / "feature_store"
MODEL_DIR = LAKE / "models"
VERSIONS = ROOT / "versions"
OUTPUTS = ROOT / "outputs"
LOGS = ROOT / "logs"

for _p in (BRONZE, SILVER, QUARANTINE, VECTOR_DIR, FEATURE_DIR, MODEL_DIR, VERSIONS, OUTPUTS, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

RUN_ID = os.environ.get("L2D_RUN_ID") or datetime.now().strftime("run_%Y%m%dT%H%M%S_") + uuid.uuid4().hex[:4]


def load_yaml(name: str) -> dict:
    with open(CONFIG / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def sha256_obj(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, default=str).encode())


def json_default(o):
    if isinstance(o, (date, datetime)):
        return o.isoformat()
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def write_json(path: Path, obj, indent=2):
    """Atomic JSON write (tmp + rename) so a crash never leaves a half-written artefact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent, default=json_default), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class JsonLogger:
    """Structured logger: one JSON object per line in logs/<run_id>.jsonl, plus a readable console line."""

    def __init__(self, run_id: str = RUN_ID, quiet: bool = False):
        self.run_id = run_id
        self.path = LOGS / f"{run_id}.jsonl"
        self.quiet = quiet

    def log(self, stage: str, event: str, level: str = "INFO", **fields):
        rec = {"ts": now_iso(), "run_id": self.run_id, "stage": stage, "event": event, "level": level, **fields}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=json_default) + "\n")
        if not self.quiet:
            extra = " ".join(f"{k}={v}" for k, v in fields.items() if k not in ("detail",))
            print(f"[{level:<5}] {stage:<18} {event:<28} {extra}"[:220], file=sys.stdout, flush=True)
        return rec


LOGGER = JsonLogger()


def audit(actor: str, action: str, resource: str, decision: str = "ALLOW", **fields):
    """Append-only audit trail (who did what to which resource, when)."""
    rec = {"ts": now_iso(), "run_id": RUN_ID, "actor": actor, "action": action,
           "resource": resource, "decision": decision, **fields}
    with open(LOGS / "audit_trail.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=json_default) + "\n")
    return rec


class TransientError(Exception):
    """Raised by connectors for retryable failures (timeouts, 5xx, locked files)."""


def retry(max_attempts: int = 3, base_delay: float = 0.05, stage: str = "retry"):
    """Exponential backoff with jitter; only TransientError is retried, anything else fails fast."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **kw):
            for attempt in range(1, max_attempts + 1):
                try:
                    return fn(*a, **kw)
                except TransientError as e:
                    if attempt == max_attempts:
                        LOGGER.log(stage, "retry_exhausted", "ERROR", fn=fn.__name__, attempts=attempt, error=str(e))
                        raise
                    delay = base_delay * (2 ** (attempt - 1)) * (1 + random.random() * 0.2)
                    LOGGER.log(stage, "transient_failure_retrying", "WARN", fn=fn.__name__,
                               attempt=attempt, next_delay_s=round(delay, 3), error=str(e))
                    time.sleep(delay)
        return wrapper
    return deco


def parse_date(s) -> date | None:
    if s is None or (isinstance(s, float) and s != s) or s == "":
        return None
    if isinstance(s, date) and not isinstance(s, datetime):
        return s
    if isinstance(s, datetime):
        return s.date()
    return datetime.fromisoformat(str(s)[:10]).date()
