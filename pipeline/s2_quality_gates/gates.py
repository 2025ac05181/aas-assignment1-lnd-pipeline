"""Stage 2: automated quality gates applied to every candidate record before it may enter Silver
(and therefore the feature pipeline). Verdicts: PASS | WARN (continue with flag / fallback) | QUARANTINE.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from pipeline.common import load_yaml, parse_date
from pipeline.s2_quality_gates import pii

RULES = load_yaml("quality_rules.yaml")
TODAY = date.fromisoformat(load_yaml("pipeline.yaml")["reference_date"])


@dataclass
class GateResult:
    record_type: str
    record_id: str
    source_doc: str
    findings: list = field(default_factory=list)
    remaps: dict = field(default_factory=dict)

    def add(self, rule: str, message: str, **extra):
        self.findings.append({"rule": rule, "action": RULES["rules"][rule]["action"], "message": message, **extra})

    @property
    def verdict(self) -> str:
        acts = {f["action"] for f in self.findings}
        return "QUARANTINE" if "QUARANTINE" in acts else "WARN" if "WARN" in acts else "PASS"

    def as_dict(self):
        return {"record_type": self.record_type, "record_id": self.record_id, "source_doc": self.source_doc,
                "verdict": self.verdict, "findings": self.findings, "remaps": self.remaps}


# ------------------------------------------------------------------------------- helpers
def _missing(rec: dict, fields: list[str]) -> list[str]:
    return [f for f in fields if rec.get(f) in (None, "", "nan") or (isinstance(rec.get(f), float) and rec[f] != rec[f])]


def resolve_version(registry: dict, doc_id: str, version: str | None, g: GateResult, what: str) -> str | None:
    """registry: {doc_id: {version: {"status":..., "superseded_by":...}}}"""
    if not doc_id or doc_id not in registry:
        g.add("REF-001", f"{what} '{doc_id}' not found in repository")
        return None
    if not version:
        g.add("SCH-001", f"{what} version missing for {doc_id} — cannot know which requirements applied")
        return None
    v = registry[doc_id].get(str(version))
    if v is None:
        g.add("REF-001", f"{what} {doc_id} v{version} does not exist")
        return None
    if v["status"] != "active":
        active = [k for k, x in registry[doc_id].items() if x["status"] == "active"]
        new = v.get("superseded_by") or (active[0] if active else None)
        g.add("REF-002", f"{what} {doc_id} v{version} is {v['status']} -> remapped to v{new}", from_version=version, to_version=new)
        g.remaps[f"{what}:{doc_id}"] = {"from": version, "to": new}
        return new
    return str(version)


# ------------------------------------------------------------------------- record validators
def check_employee(r: dict, jd_registry: dict, directory: dict, doc: str) -> GateResult:
    g = GateResult("employee", r.get("employee_id") or "?", doc)
    th, allowed = RULES["thresholds"], RULES["allowed"]
    for f in _missing(r, ["employee_id", "track", "current_jd_id", "current_jd_version", "join_date", "manager_id", "plan_as_of"]):
        g.add("SCH-001", f"mandatory field '{f}' is empty")
    for k in ("track", "shift_pattern", "employment_type"):
        if r.get(k) and r[k] not in allowed[k]:
            g.add("SCH-003", f"{k}='{r[k]}' not in {allowed[k]}")
    if r.get("current_jd_version"):
        resolve_version(jd_registry, r.get("current_jd_id"), r.get("current_jd_version"), g, "JD")
    if r.get("track") == "promotion":
        resolve_version(jd_registry, r.get("target_jd_id"), r.get("target_jd_version"), g, "TargetJD")
    jd, asof = parse_date(r.get("join_date")), parse_date(r.get("plan_as_of"))
    if jd and asof and jd > asof:
        g.add("LOG-001", f"join_date {jd} is after plan_as_of {asof}")
    if r.get("track") == "promotion" and int(float(r.get("tenure_months") or 0)) < th["min_tenure_months_for_promotion"]:
        g.add("LOG-001", f"promotion track but tenure_months={r.get('tenure_months')} (< {th['min_tenure_months_for_promotion']})")
    if r.get("track") == "promotion" and str(r.get("current_role", "")).lower() == "intern":
        g.add("LOG-001", "role 'Intern' cannot be nominated for Engineering Lead promotion")
    if r.get("manager_id") and r["manager_id"] not in directory:
        g.add("REF-003", f"manager_id {r['manager_id']} not found in org directory")
    email = str(r.get("email") or "")
    if email and not email.endswith("@northwind-fin.example"):
        g.add("LOG-001", "corporate email field contains a personal address")
    return g


def check_document_pii(text: str, record_type: str, record_id: str, doc: str) -> tuple[GateResult, str]:
    g = GateResult(record_type, record_id, doc)
    masked, findings = pii.mask(text)
    sev = pii.max_severity(findings)
    if sev == "HIGH":
        kinds = sorted({f["type"] for f in findings if f["severity"] == "HIGH"})
        g.add("PII-002", f"high-risk personal data found: {kinds}", pii_types=kinds)
    if any(f["severity"] == "MEDIUM" for f in findings):
        g.add("PII-001", f"masked {sum(f['severity'] == 'MEDIUM' for f in findings)} contact/DOB value(s)")
    return g, masked


def check_interview(p: dict, jd_registry: dict, g: GateResult) -> GateResult:
    for f in _missing(p, ["employee_id", "recommendation", "event_ts"]):
        g.add("SCH-001", f"interview field '{f}' missing")
    rec = (p.get("recommendation") or "").upper()
    if "HIRE" in rec and "NO HIRE" in rec and rec.count("HIRE") > 1:
        g.add("LOG-002", f"contradictory recommendation '{p['recommendation']}'")
    if not p.get("jd_id"):
        g.add("SCH-001", "interview not linked to a JD id/version")
    else:
        resolve_version(jd_registry, p["jd_id"], p.get("jd_version"), g, "JD")
    if not p["items"]:
        g.add("SCH-001", "no positives / areas of improvement recorded")
    return g


def check_appraisal(r: dict, doc: str) -> GateResult:
    g = GateResult("appraisal", f"{r.get('employee_id')}:{r.get('cycle')}", doc)
    for f in _missing(r, ["employee_id", "cycle", "cycle_end", "rating", "scale_max"]):
        g.add("SCH-001", f"appraisal field '{f}' missing")
    try:
        if not (1 <= float(r["rating"]) <= float(r["scale_max"])):
            g.add("SCH-002", f"rating {r['rating']} outside 1..{r['scale_max']}")
    except (TypeError, ValueError, KeyError):
        g.add("SCH-002", "rating not numeric")
    ce = parse_date(r.get("cycle_end"))
    if ce and ce > TODAY:
        g.add("LOG-003", f"cycle_end {ce} is in the future relative to {TODAY}; usable only by point-in-time joins at/after that date")
    return g


def check_feedback_conflict(emp: str, appraisal_items: list[dict], ratings_360: dict, doc: str) -> GateResult:
    g = GateResult("feedback_consistency", emp, doc)
    thr = RULES["thresholds"]["feedback_conflict_points"]
    latest = {}
    for it in sorted(appraisal_items, key=lambda x: x["event_ts"]):
        latest[it["skill"]] = it
    for skill, it in latest.items():
        if skill in ratings_360 and abs(it["implied_level"] - ratings_360[skill]) >= thr:
            g.add("CON-001", f"{skill}: manager appraisal implies {it['implied_level']} but 360 average is "
                             f"{ratings_360[skill]} -> conservative value used, routed to L&D partner for review",
                  skill=skill, manager=it["implied_level"], peer_360=ratings_360[skill])
    return g


def check_jd(j: dict, doc: str) -> GateResult:
    g = GateResult("jd", f"{j.get('jd_id')}:v{j.get('version')}", doc)
    for f in _missing(j, ["jd_id", "version", "status", "effective_from", "required_skills"]):
        g.add("SCH-001", f"JD field '{f}' missing")
    w = sum(s.get("weight", 0) for s in j.get("required_skills", []))
    if abs(w - 1) > 0.02:
        g.add("CAT-002", f"skill weights sum to {w:.2f}")
    if any(not 1 <= s.get("target_level", 0) <= 5 for s in j.get("required_skills", [])):
        g.add("SCH-002", "target_level outside 1..5")
    return g


def check_modules(mods: list[dict], rubric_registry: dict) -> list[GateResult]:
    ids = {m["module_id"] for m in mods}
    graph = {m["module_id"]: [p for p in str(m.get("prerequisites") or "").split("|") if p] for m in mods}
    out = []
    for m in mods:
        g = GateResult("module", m["module_id"], "lms/modules.csv")
        for f in _missing(m, ["module_id", "skill", "level", "hours", "rubric_template_id", "rubric_version"]):
            g.add("SCH-001", f"module field '{f}' missing")
        if float(m.get("hours") or 0) <= 0:
            g.add("SCH-002", "hours must be > 0")
        for p in graph[m["module_id"]]:
            if p not in ids:
                g.add("REF-004", f"prerequisite {p} not in catalogue")
        resolve_version(rubric_registry, m.get("rubric_template_id"), str(m.get("rubric_version")), g, "Rubric")
        out.append(g)
    # cycle detection (DFS)
    state = {}

    def dfs(n, stack):
        state[n] = 1
        for p in graph.get(n, []):
            if state.get(p) == 1:
                return stack + [p]
            if p in graph and not state.get(p):
                c = dfs(p, stack + [p])
                if c:
                    return c
        state[n] = 2
        return None

    for n in graph:
        if not state.get(n):
            cyc = dfs(n, [n])
            if cyc:
                for g in out:
                    if g.record_id in cyc:
                        g.add("REF-004", f"prerequisite cycle {' -> '.join(cyc)}")
    return out


def check_rubric(r: dict) -> GateResult:
    g = GateResult("rubric", f"{r['template_id']}:v{r['version']}", "lms/rubric_templates.json")
    w = sum(c["weight"] for c in r.get("criteria", []))
    if abs(w - 1) > 1e-6:
        g.add("CAT-001", f"criteria weights sum to {w}")
    for f in _missing(r, ["pass_threshold", "reviewer_role", "task_template"]):
        g.add("SCH-001", f"rubric field '{f}' missing")
    return g


def check_schedule_coverage(emp: str, weeks_present: set[str], horizon: list[str]) -> GateResult:
    g = GateResult("schedule_feed", emp, "calendar/calendar_availability.csv")
    missing = [w for w in horizon if w not in weeks_present]
    if missing:
        g.add("SCHED-001", f"calendar feed missing for {len(missing)}/{len(horizon)} weeks from {missing[0]} -> "
                           f"fallback capacity applied and flagged", missing_weeks=missing)
    return g


def check_leave(r: dict) -> GateResult:
    g = GateResult("leave", r["leave_id"], "hrms/leave.csv")
    if r.get("status") != "approved":
        g.add("SCHED-002", f"leave {r['leave_id']} status={r.get('status')} -> not used for capacity until approved")
    if parse_date(r["end"]) < parse_date(r["start"]):
        g.add("LOG-001", "leave end before start")
    return g


def check_event(e: dict, known_employees: set[str]) -> GateResult:
    """Gate for the streaming schedule-change events (used by the event listener)."""
    g = GateResult("schedule_event", e.get("event_id", "?"), "events/schedule_change_events.jsonl")
    for f in _missing(e, ["event_id", "type", "employee_id", "announced_at"]):
        g.add("SCH-001", f"event field '{f}' missing")
    if e.get("type") not in ("CAPACITY_CHANGE", "LEAVE_APPROVED", "DEADLINE_SHIFT", "SHIFT_CHANGE"):
        g.add("SCH-003", f"unknown event type {e.get('type')}")
    if e.get("employee_id") and e["employee_id"] not in known_employees:
        g.add("REF-001", f"employee {e['employee_id']} has no active plan")
    if e.get("type") in ("CAPACITY_CHANGE", "LEAVE_APPROVED"):
        ws, we = parse_date(e.get("window_start")), parse_date(e.get("window_end"))
        if not ws or not we:
            g.add("SCH-001", "window_start/window_end required")
        elif we < ws:
            g.add("LOG-001", f"window_end {we} before window_start {ws}")
        h = e.get("learning_hours_per_week")
        if h is None or float(h) < 0 or float(h) > 40:
            g.add("SCH-002", f"learning_hours_per_week={h} outside 0..40")
    if e.get("type") == "DEADLINE_SHIFT" and not parse_date(e.get("new_deadline")):
        g.add("SCH-001", "new_deadline required")
    return g
