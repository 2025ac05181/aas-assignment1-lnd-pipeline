"""Parsers that turn unstructured / semi-structured Bronze documents into structured candidate records.

Every extracted item carries provenance: doc_id (bronze file), content hash, line number, author role
and the event timestamp used later for point-in-time-correct feature retrieval.
"""
from __future__ import annotations

import re
from functools import lru_cache

from pipeline.common import load_yaml

STEM_ALIASES = {"negotiat", "influenc"}
DATE_RE = re.compile(r"(20\d{2}-\d{2}-\d{2})")


@lru_cache(maxsize=1)
def taxonomy():
    return load_yaml("skill_taxonomy.yaml")


@lru_cache(maxsize=1)
def _alias_patterns():
    pats = []
    for skill, spec in taxonomy()["skills"].items():
        for a in spec["aliases"]:
            a_l = a.lower()
            right = "" if a_l in STEM_ALIASES or not a_l[-1].isalnum() else r"(?![a-z0-9])"
            pats.append((skill, re.compile(r"(?<![a-z0-9])" + re.escape(a_l) + right)))
    return pats


def find_skills(text: str) -> list[tuple[str, int]]:
    """Return [(skill, first_position)] ordered by position of first mention."""
    low = text.lower()
    pos = {}
    for skill, pat in _alias_patterns():
        m = pat.search(low)
        if m and (skill not in pos or m.start() < pos[skill]):
            pos[skill] = m.start()
    return sorted(pos.items(), key=lambda kv: kv[1])


def _cue_level(text: str, table: dict) -> int | None:
    low = text.lower()
    hits = [int(lvl) for lvl, cues in table.items() for c in cues if c in low]
    return min(hits) if hits else None   # conservative: lowest matched cue wins


def proficiency(text: str) -> int | None:
    return _cue_level(text, taxonomy()["proficiency_cues"])


def severity(text: str) -> int:
    lvl = _cue_level(text, taxonomy()["severity_cues"])
    # for severities the *highest* matched cue matters
    low = text.lower()
    hits = [int(l) for l, cues in taxonomy()["severity_cues"].items() for c in cues if c in low]
    return max(hits) if hits else (lvl or 2)


def doc_date(text: str, default: str | None = None) -> str | None:
    m = DATE_RE.search(text)
    return m.group(1) if m else default


# ------------------------------------------------------------------------------------------ resume
def parse_resume(text: str, employee_id: str, doc_id: str) -> list[dict]:
    ts = doc_date(text)
    ev = []
    for i, line in enumerate(text.splitlines(), 1):
        skills = find_skills(line)
        if not skills:
            continue
        lvl = proficiency(line)
        for j, (s, _) in enumerate(skills):
            primary = j == 0
            ev.append({"employee_id": employee_id, "skill": s,
                       "level": float(lvl if (primary and lvl) else 2), "source": "resume",
                       "confidence": 0.8 if (primary and lvl) else 0.5, "doc_id": doc_id, "line_no": i,
                       "snippet": line.strip()[:160], "event_ts": ts})
    return ev


# ---------------------------------------------------------------------------- interview feedback
def parse_interview(text: str, doc_id: str) -> dict:
    head = text.strip().splitlines()[0] if text.strip() else ""
    rec_m = re.search(r"Recommendation:\s*(.+)", text)
    role_m = re.search(r"Role:\s*([^|\n]+)", text)
    jd_m = re.search(r"\((JD-[A-Z0-9]+)\s+v([\d.]+)\)", text)
    emp_m = re.search(r"Candidate:\s*(E\d+)", text)
    out = {"employee_id": emp_m.group(1) if emp_m else None, "doc_id": doc_id, "event_ts": doc_date(text),
           "role": role_m.group(1).strip() if role_m else None,
           "jd_id": jd_m.group(1) if jd_m else None, "jd_version": jd_m.group(2) if jd_m else None,
           "recommendation": rec_m.group(1).strip() if rec_m else None, "items": [], "header": head}
    section = None
    for i, line in enumerate(text.splitlines(), 1):
        l = line.strip()
        if l.lower().startswith("positives"):
            section = "positive"; continue
        if l.lower().startswith("areas of improvement"):
            section = "gap"; continue
        if section and l.startswith("-"):
            skills = find_skills(l)
            sev = severity(l) if section == "gap" else 0
            lvl = (proficiency(l) or 3) if section == "positive" else {3: 1, 2: 1, 1: 2}[sev]
            for j, (s, _) in enumerate(skills[:2]):
                out["items"].append({"employee_id": out["employee_id"], "skill": s, "polarity": section,
                                     "severity": sev, "implied_level": float(lvl), "source": "interview",
                                     "doc_id": doc_id, "line_no": i, "text": l[1:].strip()[:200],
                                     "event_ts": out["event_ts"]})
    return out


# ------------------------------------------------------------------------------- week-1 / transcript
def parse_week1(text: str, doc_id: str) -> dict:
    meta = {}
    for k in ("author_role", "date", "jd_ref", "buddy"):
        m = re.search(rf"{k}:\s*([^|\n]+)", text)
        meta[k] = m.group(1).strip() if m else None
    emp = re.search(r"(E\d{4})", text)
    items = []
    for i, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("- "):
            t = line.strip()[2:]
            items.append({"line_no": i, "text": t, "skills": [s for s, _ in find_skills(t)]})
    return {"employee_id": emp.group(1) if emp else None, "doc_id": doc_id, "event_ts": meta["date"], **meta,
            "items": items}


def parse_transcript(text: str, doc_id: str) -> dict:
    items = []
    for i, line in enumerate(text.splitlines(), 1):
        m = re.match(r"\s*([A-Za-z ]+):\s*(.+)", line)
        if m and not line.startswith("["):
            items.append({"line_no": i, "speaker_role": m.group(1).strip(), "text": m.group(2).strip(),
                          "skills": [s for s, _ in find_skills(m.group(2))]})
    poc = re.search(r"(POC-\d+)", text)
    return {"doc_id": doc_id, "poc_id": poc.group(1) if poc else None, "event_ts": doc_date(text), "items": items}


OOV_TECH_RE = re.compile(r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)+)\b")


def unknown_tech_terms(text: str) -> list[str]:
    """Capitalised multi-word terms that look like products but are not in the taxonomy (drift signal)."""
    known = {a.lower() for s in taxonomy()["skills"].values() for a in s["aliases"]}
    stop = {"Finance Reporting", "Finance Controller", "Client Architect", "Responsible Ai", "General Ledger",
            "Claims Assistant", "Target Platform"}
    out = []
    for m in OOV_TECH_RE.finditer(text):
        t = m.group(1)
        if t.lower() not in known and t not in stop and not any(t.lower() in k for k in known):
            out.append(t)
    return sorted(set(out))


# ----------------------------------------------------------------------------- appraisal text
def appraisal_items(row: dict, doc_id: str) -> list[dict]:
    items = []
    for col, pol in (("strengths", "positive"), ("development", "gap")):
        txt = str(row.get(col) or "")
        if not txt or txt.startswith("("):
            continue
        for s, _ in find_skills(txt)[:2]:
            exceeds = "exceed" in txt.lower()
            items.append({"employee_id": row["employee_id"], "skill": s, "polarity": pol,
                          "severity": 2 if pol == "gap" else 0,
                          "implied_level": 4.5 if (pol == "positive" and exceeds) else (4.0 if pol == "positive" else 2.0),
                          "source": "appraisal", "doc_id": doc_id, "line_no": None,
                          "text": f"{row['cycle']}: {txt}"[:200], "event_ts": row["cycle_end"]})
    return items
