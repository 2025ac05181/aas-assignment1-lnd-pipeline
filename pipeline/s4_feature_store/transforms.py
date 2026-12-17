"""Shared feature transformations: the only implementation of every feature.

Both the offline path (batch materialisation / backtests, reading the DuckDB warehouse) and the online
path (on-demand plan creation and event-driven recalculation, reading the operational copy) call these
functions on a point-in-time `Snapshot`. Sharing one code path rules out training-serving skew by construction, and
tests/test_pipeline.py::test_no_training_serving_skew checks offline == online for the same (entity, as_of).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import median

import pandas as pd

from pipeline.common import load_yaml, parse_date

# Columns that are labels/outcomes. They may never feed a feature (enforced by registry lint + tests).
LEAKY_COLUMNS = {"post_training_score", "post_training_score_ts", "outcome", "outcome_ts", "completed_calendar_on_time",
                 "completed_within_capacity_window", "post_skill_level", "label_ts", "promotion_decision"}
# Attributes that must not influence assessment/readiness scores (fairness). Capacity may use hours, never these.
PROTECTED_OR_PROXY = {"shift_pattern", "approved_leave_days", "location", "employment_type", "display_name", "grade"}

PIT_TABLES = ["employees", "skill_evidence", "feedback_items", "appraisals", "ratings_360", "expectations",
              "assignments", "calendar", "leave", "delivery_events", "feedback_conflicts", "schedule_flags"]
REF_TABLES = ["jd_requirements", "competency_targets", "modules", "holidays", "shift_roster"]


@dataclass
class Snapshot:
    as_of: str
    tables: dict

    def t(self, name: str) -> pd.DataFrame:
        return self.tables.get(name, pd.DataFrame())


def pit_filter(df: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """Point-in-time filter: only facts known at or before as_of. Rows without event time are kept only for
    reference tables (handled by caller). Identical semantics for offline and online paths."""
    if df.empty:
        return df
    if "event_ts" in df.columns:
        return df[df["event_ts"].astype(str).str[:10] <= as_of[:10]].copy()
    if "effective_from" in df.columns:
        return df[df["effective_from"].astype(str).str[:10] <= as_of[:10]].copy()
    return df.copy()


def _rules():
    return load_yaml("scoring_rules.yaml")


# --------------------------------------------------------------------------- skill levels & targets
def fused_skill_levels(snap: Snapshot, emp: str) -> dict:
    ev = snap.t("skill_evidence")
    ev = ev[(ev["employee_id"] == emp) & (ev["confidence"].astype(float) > 0)] if not ev.empty else ev
    rel = _rules()["evidence_fusion"]["source_reliability"]
    conflicts = set()
    fc = snap.t("feedback_conflicts")
    if not fc.empty:
        conflicts = set(fc[fc["employee_id"] == emp]["skill"])
    out = {}
    for skill, g in ev.groupby("skill"):
        per_source = {}
        for src, gs in g.groupby("source"):
            gs = gs.sort_values(["event_ts", "confidence", "level"], ascending=[False, False, False])
            best_conf = gs["confidence"].astype(float).max()
            per_source[src] = float(gs[gs["confidence"].astype(float) == best_conf]["level"].astype(float).max())
        if skill in conflicts:
            out[skill] = round(min(per_source.values()), 2)
        else:
            w = {s: rel.get(s, 0.5) for s in per_source}
            out[skill] = round(sum(per_source[s] * w[s] for s in per_source) / sum(w.values()), 2)
    return dict(sorted(out.items()))


def employee_row(snap: Snapshot, emp: str) -> dict:
    e = snap.t("employees")
    r = e[e["employee_id"] == emp]
    if r.empty:
        raise KeyError(f"{emp} not in Silver (quarantined or unknown)")
    return r.iloc[0].to_dict()


def target_profile(snap: Snapshot, emp: str) -> dict:
    """{skill: {"target": lvl, "weight": w, "source": ...}} for the employee's transition."""
    er = employee_row(snap, emp)
    rules = _rules()
    jdr = snap.t("jd_requirements")
    out = {}
    if er["track"] == "onboarding":
        req = jdr[(jdr["jd_id"] == er["current_jd_id"]) & (jdr["version"] == er["current_jd_version_effective"])]
        for _, r in req.iterrows():
            out[r["skill"]] = {"target": float(r["target_level"]), "weight": float(r["weight"]), "source": f"{r['jd_id']} v{r['version']}"}
    elif er["track"] == "promotion":
        ct = snap.t("competency_targets")
        ct = ct[ct["target_jd_id"] == er["target_jd_id"]]
        latest_ver = ct.sort_values("effective_from")["version"].iloc[-1]
        ct = ct[ct["version"] == latest_ver]
        wts = jdr[(jdr["jd_id"] == er["target_jd_id"]) & (jdr["version"] == er["target_jd_version"])].set_index("skill")["weight"]
        for _, r in ct.iterrows():
            out[r["skill"]] = {"target": float(r["target_level"]), "weight": float(wts.get(r["skill"], 0.1)),
                               "source": f"competency matrix {latest_ver}"}
    elif er["track"] == "poc_shift":
        a = snap.t("assignments")
        a = a[a["employee_id"] == emp].sort_values("event_ts").iloc[-1]
        stack = a["target_stack"].split(";")
        for s in stack:
            out[s] = {"target": 3.0, "weight": round(1 / len(stack), 4), "source": f"{a['poc_id']} brief"}
    # unsaid / kickoff deltas add or raise targets (with provenance)
    ex = snap.t("expectations")
    if not ex.empty:
        ex = ex[(ex["employee_id"] == emp) & (ex["status"] == "unsaid_delta")]
        uns = rules["unsaid_expectations"]
        for _, r in ex.iterrows():
            for s in json.loads(r["skills"]):
                tgt = float(uns["target_overrides"].get(s, uns["default_target_level"] if er["track"] != "poc_shift" else 3))
                if s in out:
                    if tgt > out[s]["target"]:
                        out[s] = {**out[s], "target": tgt, "source": out[s]["source"] + " + unsaid"}
                else:
                    out[s] = {"target": tgt, "weight": 0.05, "source": f"unsaid:{r['origin']}:{r['doc_id'].split('/')[-1]}#L{r['line_no']}"}
    return dict(sorted(out.items()))


def gap_vector(levels: dict, targets: dict) -> dict:
    return {s: round(max(t["target"] - levels.get(s, 0.0), 0.0), 2) for s, t in targets.items()}


def total_weighted_gap(gaps: dict, targets: dict) -> float:
    num = sum(targets[s]["weight"] * gaps[s] for s in gaps)
    den = sum(targets[s]["weight"] * targets[s]["target"] for s in gaps) or 1
    return round(num / den, 4)


def jd_match_score(levels: dict, targets: dict) -> float:
    den = sum(t["weight"] for t in targets.values()) or 1
    return round(sum(t["weight"] * min(levels.get(s, 0) / t["target"], 1) for s, t in targets.items()) / den, 4)


# ---------------------------------------------------------------- feedback / appraisal features
def interview_strength_score(snap, emp):
    fi = snap.t("feedback_items")
    fi = fi[(fi["employee_id"] == emp) & (fi["source"] == "interview")] if not fi.empty else fi
    if fi.empty:
        return None
    pos = fi[fi["polarity"] == "positive"]
    return round(len(pos) / len(fi) * (pos["implied_level"].astype(float).mean() / 5 if len(pos) else 0), 4)


def improvement_severity_index(snap, emp):
    fi = snap.t("feedback_items")
    fi = fi[(fi["employee_id"] == emp) & (fi["polarity"] == "gap")] if not fi.empty else fi
    if fi.empty:
        return 0.0, {}
    by_skill = fi.groupby("skill")["severity"].apply(lambda s: int(pd.to_numeric(s).max())).to_dict()
    return round(sum(by_skill.values()) / (3 * max(len(by_skill), 1)), 4), by_skill


def appraisal_stats(snap, emp):
    ap = snap.t("appraisals")
    ap = ap[ap["employee_id"] == emp].sort_values("cycle_end") if not ap.empty else ap
    if ap.empty:
        return None, None, 0
    r = ap["rating_norm_5"].astype(float).tolist()
    slope = (r[-1] - r[0]) / (len(r) - 1) if len(r) > 1 else 0.0
    return round(sum(r) / len(r), 3), round(slope, 3), len(r)


# ---------------------------------------------------------------------------- PoC / stack delta
def stack_delta(snap, emp):
    a = snap.t("assignments")
    a = a[a["employee_id"] == emp] if not a.empty else a
    if a.empty:
        return None
    a = a.sort_values("event_ts").iloc[-1]
    cur, tgt = set(a["current_stack"].split(";")), set(a["target_stack"].split(";"))
    return {"jaccard_distance": round(1 - len(cur & tgt) / len(cur | tgt), 4), "new_skills": sorted(tgt - cur),
            "deadline": a["demo_date"], "allocation_pct": float(a["allocation_pct"]), "poc_id": a["poc_id"],
            "poc_manager_id": a["poc_manager_id"]}


# ------------------------------------------------------------------------------- capacity calendar
def capacity_calendar(snap: Snapshot, emp: str, start: str, weeks: int = 14, overrides: list | None = None) -> dict:
    """Daily learning capacity. Uses committed learning hours from the calendar feed (conservative fallback when
    missing), removes holidays and approved leave, reduces for high-load delivery windows, then applies any
    schedule-change overrides (events). Shift pattern is NOT an input: a night-shift week has the same
    learning hours, only at different times of day (fairness)."""
    cfg = load_yaml("pipeline.yaml")["defaults"]
    er = employee_row(snap, emp)
    cal = snap.t("calendar")
    cal = cal[cal["employee_id"] == emp] if not cal.empty else cal
    known = {r["week_start"]: float(r["learning_hours_committed"]) for _, r in cal.iterrows()}
    fallback = round(0.8 * median(known.values()), 2) if known else cfg["fallback_weekly_learning_hours"]
    hol = snap.t("holidays")
    hol = set(hol[(hol["location"] == "ALL") | (hol["location"] == er["location"])]["date"]) if not hol.empty else set()
    lv = snap.t("leave")
    leave_days = set()
    if not lv.empty:
        for _, r in lv[(lv["employee_id"] == emp) & (lv["usable"].astype(str) == "True")].iterrows():
            d = parse_date(r["start"])
            while d <= parse_date(r["end"]):
                leave_days.add(d.isoformat()); d += timedelta(days=1)
    de = snap.t("delivery_events")
    loads = []
    if not de.empty:
        for _, r in de[de["employee_id"] == emp].iterrows():
            loads.append((r["start"], r["end"], float(r["load_factor"]), r["type"]))
    s0 = parse_date(start)
    s0 = s0 - timedelta(days=s0.weekday())
    days, weekly, imputed, high_load = [], {}, [], []
    for w in range(weeks):
        ws = (s0 + timedelta(weeks=w)).isoformat()
        base = known.get(ws)
        if base is None:
            base = fallback
            imputed.append(ws)
        wk_total = 0.0
        for d in range(5):
            day = (s0 + timedelta(weeks=w, days=d)).isoformat()
            per_day = base / 5
            reason = None
            for os_, oe, f, typ in loads:
                if os_ <= day <= oe:
                    per_day *= (1 - f); reason = typ
            for ov in overrides or []:
                if ov["window_start"] <= day <= ov["window_end"]:
                    per_day = float(ov["learning_hours_per_week"]) / 5
                    reason = ov.get("reason", "override")
            available = day not in hol and day not in leave_days and per_day > 0
            if day in hol or day in leave_days:
                per_day, reason = 0.0, "holiday" if day in hol else "leave"
            if reason in ("release", "quarter_end_close", "poc_milestone_internal_review", "release_crunch", "client_travel"):
                high_load.append({"date": day, "reason": reason})
            days.append({"date": day, "hours": round(per_day, 3), "available_for_checkpoint": bool(available),
                         "reason": reason})
            wk_total += per_day
        weekly[ws] = round(wk_total, 2)
    windows = _merge_windows(high_load)
    return {"daily": days, "weekly_hours": weekly, "imputed_weeks": imputed, "fallback_hours": fallback,
            "high_load_windows": windows, "leave_days": sorted(leave_days), "holidays": sorted(hol)}


def _merge_windows(points):
    out = []
    for p in sorted(points, key=lambda x: x["date"]):
        if out and out[-1]["reason"] == p["reason"] and (parse_date(p["date"]) - parse_date(out[-1]["end"])).days <= 3:
            out[-1]["end"] = p["date"]
        else:
            out.append({"start": p["date"], "end": p["date"], "reason": p["reason"]})
    return out


# ------------------------------------------------------------------------------ module features
def module_prereq_depth(modules: pd.DataFrame) -> dict:
    graph = {r["module_id"]: [p for p in str(r["prerequisites"] or "").split("|") if p] for _, r in modules.iterrows()}
    memo = {}

    def depth(m):
        if m not in memo:
            memo[m] = 0 if not graph.get(m) else 1 + max(depth(p) for p in graph[m])
        return memo[m]
    return {m: depth(m) for m in graph}


# ----------------------------------------------------------------- ramp-risk model input (shared)
MODEL_FEATURES = ["total_weighted_gap", "jd_match_score", "weekly_learning_hours", "load_ratio", "prior_rating_mean"]


def ramp_model_vector(total_gap: float, match: float, weekly_hours: float, plan_hours: float, prior_rating: float | None) -> list[float]:
    """Single definition of the model input used by training (offline) and scoring (online)."""
    weekly_hours = max(weekly_hours, 0.5)
    return [float(total_gap), float(match), float(weekly_hours), float(plan_hours) / (weekly_hours * 12),
            float(prior_rating if prior_rating is not None else 3.0)]


# ------------------------------------------------------------------------------- entity features
def compute_entity_features(snap: Snapshot, emp: str) -> dict:
    er = employee_row(snap, emp)
    levels = fused_skill_levels(snap, emp)
    targets = target_profile(snap, emp)
    gaps = gap_vector(levels, targets)
    sev_idx, sev_by_skill = improvement_severity_index(snap, emp)
    ap_mean, ap_trend, ap_n = appraisal_stats(snap, emp)
    sd = stack_delta(snap, emp)
    cap = capacity_calendar(snap, emp, start=load_yaml("pipeline.yaml")["reference_date"])
    ex = snap.t("expectations")
    unsaid = ex[(ex["employee_id"] == emp) & (ex["status"] == "unsaid_delta")] if not ex.empty else ex
    fc = snap.t("feedback_conflicts")
    conflicts = sorted(set(fc[fc["employee_id"] == emp]["skill"])) if not fc.empty else []
    weekly_avg = round(sum(cap["weekly_hours"].values()) / max(len(cap["weekly_hours"]), 1), 2)
    feats = {
        "track": er["track"],
        "fused_skill_levels": levels,
        "target_profile": targets,
        "skill_gap_vector": gaps,
        "total_weighted_gap": total_weighted_gap(gaps, targets),
        "jd_match_score": jd_match_score(levels, targets),
        "interview_strength_score": interview_strength_score(snap, emp),
        "improvement_severity_index": sev_idx,
        "improvement_severity_by_skill": sev_by_skill,
        "appraisal_mean": ap_mean, "appraisal_trend": ap_trend, "appraisal_cycles_used": ap_n,
        "feedback_conflict_skills": conflicts,
        "unsaid_responsibility_delta": int(len(unsaid)),
        "unsaid_skills": sorted({s for _, r in unsaid.iterrows() for s in json.loads(r["skills"])}),
        "promotion_readiness_gap": total_weighted_gap(gaps, targets) if er["track"] == "promotion" else None,
        "stack_delta": sd,
        "weekly_available_learning_hours": cap["weekly_hours"],
        "avg_weekly_learning_hours": weekly_avg,
        "high_load_windows": cap["high_load_windows"],
        "capacity_imputed_weeks": cap["imputed_weeks"],
        "prior_rating_mean": ap_mean,
    }
    if sd:
        est_hours = sum(g * 6 for s, g in gaps.items())
        avail = sum(d["hours"] for d in cap["daily"] if d["date"] <= sd["deadline"])
        feats["ramp_up_urgency"] = round(est_hours / max(avail, 0.1), 3)
    else:
        feats["ramp_up_urgency"] = None
    return feats
