"""Stage 5: customised, prerequisite-aware plan + post-training evaluation criteria.

Decision logic (rules + retrieval + a small risk model, all versioned):
  1. gap skills from the feature store (JD / competency matrix / PoC stack + Week-1 & kickoff deltas)
  2. candidate modules per gap skill: level in (current, target], filtered to the employee's track
  3. prerequisite closure — a prerequisite is skipped when existing proficiency already satisfies it
  4. priority = w_gap*gap + w_jd*weight + w_urgency*urgency + w_sev*severity  (config/scoring_rules.yaml)
  5. topological order with priority tie-break (Kahn + heap) => prerequisites always first
  6. ramp-risk model -> schedule buffer only (never used to judge the person)
  7. evaluation per module: rubric template (effective version), practical task grounded in real work,
     pass threshold, named reviewer + checkpoint date; plus a human-only track capstone
  8. plan saved as PENDING_APPROVAL — AI drafts, humans approve
"""
from __future__ import annotations

import heapq
import json
from contextlib import closing

import pandas as pd

from pipeline.common import CONFIG, LOGGER, OUTPUTS, ROOT, RUN_ID, SILVER, audit, load_yaml, now_iso, sha256_bytes, write_json
from pipeline.s3_storage import oltp
from pipeline.s4_feature_store import store as fstore
from pipeline.s4_feature_store import transforms as T
from pipeline.s4_feature_store.offline_training import score as ramp_score
from pipeline.s5_plan_engine import scheduler

STAGE = "s5_plan_engine"
PROMPT = ROOT / "prompts" / "evaluation_task_prompt.v1.txt"


def rules_version() -> str:
    return "rules-" + sha256_bytes((CONFIG / "scoring_rules.yaml").read_bytes() + PROMPT.read_bytes())[:12]


def _load_catalogue():
    mods = pd.read_parquet(SILVER / "modules.parquet")
    rub = pd.read_parquet(SILVER / "rubrics.parquet")
    lib = pd.read_parquet(SILVER / "task_library.parquet").set_index("module_id")["task"].to_dict()
    directory = pd.read_parquet(SILVER / "org_directory.parquet").set_index("person_id").to_dict("index")
    ident = pd.read_parquet(SILVER / "identity.parquet").set_index("employee_id")["display_name"].to_dict()
    emps = pd.read_parquet(SILVER / "employees.parquet").set_index("employee_id").to_dict("index")
    return mods, rub, lib, directory, ident, emps


def _reviewer(role: str, skill: str, emp: dict, feats: dict, directory: dict) -> str:
    def sme():
        for pid, p in directory.items():
            if p.get("role") == "SME" and skill in json.loads(p.get("skills") or "[]"):
                return f"{p['name']} (SME, {pid})"
        return "SME pool (L&D to assign)"
    mgr = directory.get(emp["manager_id"], {})
    if role == "SME":
        return sme()
    if role == "Manager":
        return f"{mgr.get('name', emp['manager_id'])} (Manager, {emp['manager_id']})"
    if role.startswith("Buddy"):
        return "Nikhil Joshi (Buddy / on-call lead, E0877)"
    if role.startswith("Hiring"):
        return "Hiring bar-raiser pool (BR01)"
    if role.startswith("PoC manager"):
        pm = (feats.get("stack_delta") or {}).get("poc_manager_id", "M2004")
        return f"{directory.get(pm, {}).get('name', pm)} (PoC manager, {pm}) + {sme()}"
    if role.startswith("LMS"):
        return f"LMS auto-score + {sme()}"
    return role


def _render_task(module, track, emp_id, feats, rubric, reviewer_role, lib):
    """Deterministic fill of the versioned prompt template (an LLM could draft it in production)."""
    criteria = json.loads(rubric["criteria"])
    work_context = lib.get(module["module_id"]) or f"apply {module['title'].lower()} to a current team work item"
    prompt = PROMPT.read_text().format(employee_track=track, employee_id=emp_id, module_title=module["title"],
                                       skill=module["skill"], target_level=feats["target_profile"].get(module["skill"], {}).get("target", module["level"]),
                                       work_context=work_context, max_hours=max(2, int(module["hours"] // 2)),
                                       reviewer_role=reviewer_role, rubric_id=rubric["template_id"],
                                       rubric_version=rubric["version"], criteria=", ".join(c["name"] for c in criteria),
                                       pass_threshold=rubric["pass_threshold"])
    task = rubric["task_template"].format(task=work_context)
    return task, criteria, sha256_bytes(prompt.encode())[:10]


def select_modules(feats: dict, mods: pd.DataFrame, track: str) -> tuple[list[dict], list[dict]]:
    levels, targets, gaps = feats["fused_skill_levels"], feats["target_profile"], feats["skill_gap_vector"]
    by_id = mods.set_index("module_id").to_dict("index")
    track_mods = mods[mods["tracks"].str.contains(track)]
    chosen, notes = {}, []
    for skill, gap in gaps.items():
        if gap <= 0:
            continue
        cur, tgt = levels.get(skill, 0.0), targets[skill]["target"]
        cands = track_mods[(track_mods["skill"] == skill) & (track_mods["level"] > cur) & (track_mods["level"] <= max(tgt, 2))]
        if cands.empty:
            cands = mods[(mods["skill"] == skill) & (mods["level"] > cur) & (mods["level"] <= max(tgt, 2))]
        if cands.empty:
            notes.append({"skill": skill, "note": "no catalogue module — routed to L&D partner as content gap"})
            continue
        for _, m in cands.iterrows():
            chosen[m["module_id"]] = {"reason": "gap", "skill": skill}
    # prerequisite closure
    stack = list(chosen)
    while stack:
        mid = stack.pop()
        for p in [x for x in str(by_id[mid]["prerequisites"] or "").split("|") if x]:
            pm = by_id[p]
            if levels.get(pm["skill"], 0.0) >= pm["level"]:
                notes.append({"module": p, "note": f"prerequisite of {mid} satisfied by existing {pm['skill']} level "
                                                    f"{levels.get(pm['skill'])} >= {pm['level']}"})
                continue
            if p not in chosen:
                chosen[p] = {"reason": f"prerequisite of {mid}", "skill": pm["skill"]}
                stack.append(p)
    out = []
    for mid, why in chosen.items():
        m = by_id[mid]
        prereqs = [x for x in str(m["prerequisites"] or "").split("|") if x and x in chosen]
        out.append({"module_id": mid, **{k: m[k] for k in ("title", "skill", "level", "hours", "modality",
                                                          "rubric_template_id", "rubric_version_effective")},
                    "prereqs": prereqs, "selection_reason": why["reason"]})
    return out, notes


def prioritise(items: list[dict], feats: dict, track: str) -> list[dict]:
    w = load_yaml("scoring_rules.yaml")["priority_weights"]
    gaps, targets = feats["skill_gap_vector"], feats["target_profile"]
    sev = feats.get("improvement_severity_by_skill") or {}
    unsaid = set(feats.get("unsaid_skills") or [])
    maxw = max([t["weight"] for t in targets.values()] or [1])
    for it in items:
        s = it["skill"]
        g = gaps.get(s, 0) / 5
        jw = targets.get(s, {}).get("weight", 0.05) / maxw
        urg = 1.0 if (track == "poc_shift" or s in unsaid) else 0.5
        if it["selection_reason"].startswith("prerequisite"):
            urg = 1.0
        it["priority"] = round(w["gap"] * g + w["jd_weight"] * jw + w["urgency"] * urg + w["severity"] * sev.get(s, 0) / 3, 4)
        it["rationale"] = (f"{s}: current {feats['fused_skill_levels'].get(s, 0)} -> target "
                           f"{targets.get(s, {}).get('target', it['level'])} ({targets.get(s, {}).get('source', 'prerequisite')})"
                           + ("; unsaid Week-1/kickoff expectation" if s in unsaid else "")
                           + (f"; feedback severity {sev[s]}" if s in sev else "")
                           + ("" if it["selection_reason"] == "gap" else f"; {it['selection_reason']}"))
    # Kahn's algorithm with max-priority heap
    ids = {i["module_id"]: i for i in items}
    indeg = {m: len(i["prereqs"]) for m, i in ids.items()}
    children = {m: [] for m in ids}
    for m, i in ids.items():
        for p in i["prereqs"]:
            children[p].append(m)
    heap = [(-ids[m]["priority"], m) for m, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    ordered = []
    while heap:
        _, m = heapq.heappop(heap)
        ordered.append(ids[m])
        for c in children[m]:
            indeg[c] -= 1
            if indeg[c] == 0:
                heapq.heappush(heap, (-ids[c]["priority"], c))
    for n, it in enumerate(ordered, 1):
        it["seq"] = n
    return ordered


def attach_evaluation(items, feats, emp, emp_id, track, rub, lib, directory):
    uplift = load_yaml("scoring_rules.yaml")["evaluation"]["pass_threshold_uplift"].get(track, 0)
    for it in items:
        r = rub[(rub["template_id"] == it["rubric_template_id"]) & (rub["version"] == str(it["rubric_version_effective"]))].iloc[0].to_dict()
        reviewer = _reviewer(r["reviewer_role"], it["skill"], emp, feats, directory)
        task, criteria, prompt_hash = _render_task(it, track, emp_id, feats, r, r["reviewer_role"], lib)
        thr = float(r["pass_threshold"])
        if thr > 5 and uplift:
            thr += uplift
        it["evaluation"] = {"type": r["evaluation_type"], "task": task, "criteria": criteria,
                            "pass_threshold": thr, "scale": r.get("scale") or "0-100 weighted",
                            "rubric_id": r["template_id"], "rubric_version": r["version"],
                            "reviewer": reviewer, "reviewer_role": r["reviewer_role"],
                            "evidence": json.loads(r["evidence"]), "prompt_template": PROMPT.name,
                            "prompt_render_hash": prompt_hash,
                            "decision_rule": "Reviewer scores against criteria; below threshold => targeted re-attempt within 2 weeks (no automated adverse outcome)"}
    return items


def build_items_and_timeline(feats, emp, emp_id, mods, rub, lib, directory, daily, start, buffer_pct):
    track = emp["track"]
    items, notes = select_modules(feats, mods, track)
    items = prioritise(items, feats, track)
    for it in items:
        it["base_hours"] = float(it["hours"])
        it["hours"] = round(float(it["hours"]) * (1 + buffer_pct), 2)
        it["must_have"] = True
    items = attach_evaluation(items, feats, emp, emp_id, track, rub, lib, directory)
    return items, notes


def deadline_check(items, feats, deadline: str | None):
    if not deadline:
        return None
    buf = load_yaml("scoring_rules.yaml")["poc"]["deadline_buffer_working_days"]
    cutoff = scheduler.working_days_before(deadline, buf)
    blockers = {}
    for item in items:
        reasons = []
        end = item["end"]
        checkpoint = item["evaluation"]["checkpoint_date"]
        if not end or item["status"] in {"INSUFFICIENT_CAPACITY", "BLOCKED_PREREQUISITE"}:
            reasons.append("training cannot finish with available capacity")
        elif end > cutoff:
            reasons.append("training finishes after the cutoff")
        if checkpoint is None:
            reasons.append("no evaluation checkpoint")
        elif checkpoint > cutoff:
            reasons.append("evaluation checkpoint is after the cutoff")
        if reasons:
            blockers[item["module_id"]] = reasons
    return {"deadline": deadline, "must_finish_by": cutoff, "status": "AT_RISK" if blockers else "ON_TRACK",
            "late_modules": list(blockers), "deadline_issues": blockers,
            "options_for_human_decision": ([
                "Increase learning allocation for the PoC window (PoC manager + line manager)",
                "Pair-deliver late modules with the SME instead of formal training",
                "Negotiate demo scope or date with the client steering committee",
            ] if blockers else [])}


def timeline_review_flags(warnings, deadline):
    flags = [f"Schedule review: {warning}" for warning in warnings]
    if deadline and deadline["status"] == "AT_RISK":
        flags.extend(f"PoC deadline AT_RISK: {module} ({', '.join(issues)})"
                     for module, issues in deadline["deadline_issues"].items())
    return flags


def generate_plan(emp_id: str, trigger: str = "BATCH", lineage: dict | None = None) -> dict:
    mods, rub, lib, directory, ident, emps = _load_catalogue()
    emp = emps[emp_id]
    track = emp["track"]
    feats = fstore.get_online_features(emp_id) or fstore.compute_online(emp_id, emp["plan_as_of"])
    cfg = load_yaml("pipeline.yaml")
    start = cfg["reference_date"]
    snap = fstore.online_snapshot(emp["plan_as_of"])
    cap = T.capacity_calendar(snap, emp_id, start, weeks=30)
    # first pass (no buffer) to get plan hours for the risk model
    items, notes = build_items_and_timeline(feats, emp, emp_id, mods, rub, lib, directory, cap["daily"], start, 0.0)
    plan_hours = sum(i["base_hours"] for i in items)
    p_complete, model_version = ramp_score(feats["total_weighted_gap"], feats["jd_match_score"],
                                           feats["avg_weekly_learning_hours"], plan_hours, feats.get("prior_rating_mean"))
    risk_cfg = cfg["defaults"]
    buffer_pct = risk_cfg["risk_buffer_pct"] if p_complete < risk_cfg["risk_buffer_threshold"] else 0.0
    if buffer_pct:
        for it in items:
            it["hours"] = round(it["base_hours"] * (1 + buffer_pct), 2)
    scheduled, warnings = scheduler.schedule(items, cap["daily"], start)
    deadline = (feats.get("stack_delta") or {}).get("deadline")
    dl = deadline_check(scheduled, feats, deadline)
    capstone_cfg = load_yaml("scoring_rules.yaml")["evaluation"]["capstones"][track]
    bounds = scheduler.schedule_bounds(scheduled)
    capstone_date = deadline if deadline else scheduler._next_checkpoint(cap["daily"], bounds["last_checkpoint"], 3)
    if capstone_cfg.get("not_before") and capstone_date and capstone_date < capstone_cfg["not_before"]:
        capstone_date = capstone_cfg["not_before"]
    rv = rules_version()
    plan = {
        "plan_id": f"PLN-{emp_id}", "employee_id": emp_id, "display_name": ident.get(emp_id), "track": track,
        "generated_at": now_iso(), "run_id": RUN_ID, "trigger": trigger, "status": "PENDING_APPROVAL",
        "approver_role": load_yaml("scoring_rules.yaml")["human_in_the_loop"]["approver_role"][track],
        "plan_start": start, "as_of": emp["plan_as_of"],
        "summary": {"modules": len(scheduled), "learning_hours": round(sum(i["hours"] for i in scheduled), 1),
                    **bounds},
        "risk": {"p_complete_within_capacity": round(p_complete, 3), "buffer_pct_applied": buffer_pct,
                 "model_version": model_version, "use": "schedule buffer + mentor check-in cadence only",
                 "mentor_checkins": "weekly" if buffer_pct else "fortnightly"},
        "deadline": dl,
        "capstone": {**capstone_cfg, "date": capstone_date},
        "key_features": {k: feats.get(k) for k in ("total_weighted_gap", "jd_match_score", "promotion_readiness_gap",
                                                    "unsaid_responsibility_delta", "unsaid_skills", "feedback_conflict_skills",
                                                    "improvement_severity_index", "ramp_up_urgency", "avg_weekly_learning_hours",
                                                    "capacity_imputed_weeks", "high_load_windows")},
        "human_review_flags": ([f"Feedback conflict on {s} — L&D partner to validate" for s in feats.get("feedback_conflict_skills", [])]
                               + ([f"Capacity imputed for {len(feats['capacity_imputed_weeks'])} weeks (calendar feed missing)"] if feats.get("capacity_imputed_weeks") else [])
                               + timeline_review_flags(warnings, dl)),
        "selection_notes": notes, "scheduler_warnings": warnings,
        "prereq_integrity": scheduler.prereq_integrity(scheduled),
        "schedule_overrides": [],
        "items": scheduled,
        "lineage": {**(lineage or {}), "feature_def_version": fstore.feature_def_version(), "rules_version": rv,
                    "model_version": model_version, "catalogue_version": "2026.11"},
    }
    if capstone_date is None:
        plan["human_review_flags"].append("Schedule review: no available capstone checkpoint")
    LOGGER.log(STAGE, "plan_generated", employee=emp_id, track=track, modules=len(scheduled),
               hours=plan["summary"]["learning_hours"], last_end=plan["summary"]["last_end"],
               p_complete=round(p_complete, 3), prereq_ok=plan["prereq_integrity"])
    return plan


def persist_plan(plan: dict, trigger: str, trigger_ref=None, diff=None):
    con = oltp.connect()
    v = oltp.save_plan_version(con, plan, trigger, trigger_ref, diff, plan["lineage"], RUN_ID)
    con.execute("INSERT INTO notifications VALUES (?,?,?,?,?)",
                (now_iso(), plan["approver_role"], plan["employee_id"], plan["plan_id"],
                 f"Plan v{v} ({trigger}) ready for review — status {plan['status']}"))
    con.commit(); con.close()
    write_json(OUTPUTS / "plans" / f"{plan['plan_id']}_v{v}.json", plan)
    return v


def generate_all(lineage: dict | None = None) -> dict:
    emps = pd.read_parquet(SILVER / "employees.parquet")["employee_id"].tolist()
    out = {}
    for e in emps:
        p = generate_plan(e, "BATCH", lineage)
        out[e] = persist_plan(p, "BATCH")
    return out


def approve(plan_id: str, actor: str, role: str, comment: str = ""):
    """Allow only the designated manager to approve a pending plan version."""
    try:
        with closing(oltp.connect()) as con, con:
            con.execute("BEGIN IMMEDIATE")
            plan = oltp.latest_plan(con, plan_id)
            if plan is None:
                raise ValueError(f"Unknown plan: {plan_id}")
            if actor == plan["employee_id"]:
                raise ValueError("Employees cannot approve their own plans")
            if plan["status"] != "PENDING_APPROVAL":
                raise ValueError(f"Plan is {plan['status']}; approval requires PENDING_APPROVAL")
            if role != plan["approver_role"]:
                raise ValueError(f"Plan approval requires the {plan['approver_role']} role")
            employee_id = plan["employee_id"]
            if plan["track"] == "poc_shift":
                snapshot = fstore.online_snapshot(plan["as_of"])
                expected_actor = (T.stack_delta(snapshot, employee_id) or {}).get("poc_manager_id")
            else:
                employees = pd.read_parquet(SILVER / "employees.parquet", columns=["employee_id", "manager_id"])
                managers = employees.loc[employees["employee_id"] == employee_id, "manager_id"]
                expected_actor = managers.iloc[0] if len(managers) == 1 else None
            if not isinstance(expected_actor, str) or actor != expected_actor:
                raise ValueError("Actor is not the designated approver for this employee")

            version = plan["version"]
            timestamp = now_iso()
            plan["status"] = "APPROVED"
            con.execute("UPDATE plans SET status='APPROVED', approved_by=?, approved_at=? WHERE plan_id=?",
                        (actor, timestamp, plan_id))
            con.execute("UPDATE plan_versions SET status='APPROVED', plan_json=? WHERE plan_id=? AND version=?",
                        (json.dumps(plan, default=str), plan_id, version))
            con.execute("INSERT INTO approvals VALUES (?,?,?,?,?,?,?)",
                        (plan_id, version, actor, role, "APPROVED", comment, timestamp))
    except ValueError as error:
        audit(actor, "APPROVE_PLAN", plan_id, decision="DENY", role=role, reason=str(error))
        raise
    write_json(OUTPUTS / "plans" / f"{plan_id}_v{version}.json", plan)
    audit(actor, "APPROVE_PLAN", plan_id, role=role, version=version)
    LOGGER.log(STAGE, "plan_approved_by_human", plan=plan_id, version=version, actor=actor, role=role)
    return version
