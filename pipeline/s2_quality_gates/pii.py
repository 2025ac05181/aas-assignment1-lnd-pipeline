"""PII / sensitive-data detection and masking (DPDP Act 2023 data-minimisation + reasonable safeguards).

Severity policy (config/quality_rules.yaml -> pii):
  HIGH   government identifiers (Aadhaar, PAN, passport) and sensitive attributes (religion, caste, health,
         marital status, sexual orientation, disability). Not needed for the L&D purpose -> record QUARANTINED,
         raw copy restricted to the Data Protection Officer, steward ticket raised.
  MEDIUM contact details and date of birth -> MASKED with a keyed token, record continues.
"""
from __future__ import annotations

import hashlib
import re

PATTERNS = {
    "AADHAAR": (r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b", "HIGH"),
    "PAN": (r"\b[A-Z]{5}\d{4}[A-Z]\b", "HIGH"),
    "PASSPORT": (r"\b[A-PR-WY][1-9]\d{6}\b", "HIGH"),
    "EMAIL": (r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "MEDIUM"),
    "PHONE_IN": (r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)", "MEDIUM"),
    "DOB": (r"\b(?:DOB|date of birth)[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", "MEDIUM"),
}
SENSITIVE_ATTRS = ["religion", "caste", "marital status", "pregnan", "disability", "medical condition",
                   "sexual orientation", "health condition", "political"]
_SALT = "l2d-demo-salt"  # in production: a KMS-held secret, rotated


def token(kind: str, value: str) -> str:
    return f"<{kind}:{hashlib.sha256((_SALT + value).encode()).hexdigest()[:8]}>"


def scan(text: str) -> list[dict]:
    findings = []
    for kind, (pat, sev) in PATTERNS.items():
        for m in re.finditer(pat, text, flags=re.IGNORECASE if kind == "DOB" else 0):
            findings.append({"type": kind, "severity": sev, "start": m.start(), "end": m.end(), "value": m.group(0)})
    low = text.lower()
    for attr in SENSITIVE_ATTRS:
        i = low.find(attr)
        if i >= 0:
            findings.append({"type": "SENSITIVE_ATTRIBUTE", "severity": "HIGH", "start": i, "end": i + len(attr), "value": attr})
    # de-duplicate overlapping matches (e.g. PHONE inside AADHAAR) keeping the higher severity
    findings.sort(key=lambda f: (f["start"], f["severity"] != "HIGH"))
    out, last_end = [], -1
    for f in findings:
        if f["start"] >= last_end:
            out.append(f)
            last_end = f["end"]
    return out


def mask(text: str, names: list[str] | None = None) -> tuple[str, list[dict]]:
    """Return masked text and findings (values are never logged, only type/severity/position)."""
    findings = scan(text)
    masked = text
    for f in sorted(findings, key=lambda x: -x["start"]):
        rep = token(f["type"], f["value"]) if f["type"] != "SENSITIVE_ATTRIBUTE" else "<SENSITIVE_ATTRIBUTE_REDACTED>"
        masked = masked[: f["start"]] + rep + masked[f["end"]:]
    for n in names or []:
        if n:
            masked = re.sub(re.escape(n), "<NAME>", masked, flags=re.IGNORECASE)
            masked = re.sub(re.escape(n.upper()), "<NAME>", masked)
    safe = [{k: v for k, v in f.items() if k != "value"} for f in findings]
    return masked, safe


def max_severity(findings: list[dict]) -> str:
    sev = {f["severity"] for f in findings}
    return "HIGH" if "HIGH" in sev else "MEDIUM" if "MEDIUM" in sev else "NONE"
