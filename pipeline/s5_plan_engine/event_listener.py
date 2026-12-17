"""Event-driven schedule recalculation.

Consumes the `schedule-change` topic (JSONL file standing in for Kafka / Event Grid; at-least-once delivery):
  gate (schema, references, logic) -> idempotency check (processed_events) -> load latest plan version ->
  apply override / deadline -> recompute capacity with the SAME capacity_calendar() as batch ->
  reschedule from the event time (completed modules frozen, in-progress keep progress, prerequisites kept) ->
  versioned timeline diff -> material-change check -> persist vN+1 + notify humans.
"""
from __future__ import annotations

import json
import time
from datetime import date

from pipeline.common import LANDING, LOGGER, OUTPUTS, QUARANTINE, RUN_ID, audit, load_yaml, now_iso, write_json
from pipeline.s2_quality_gates import gates
from pipeline.s3_storage import oltp
from pipeline.s4_feature_store import store as fstore
from pipeline.s4_feature_store import transforms as T
from pipeline.s5_plan_engine import planner, scheduler

STAGE = "s5_event_listener"


def read_topic() -> list[dict]:
    path = LANDING / load_yaml("pipeline.yaml")["events"]["topic_path"]
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def timeline_diff(old: dict, new: dict) -> dict:
    def shift(before, after):
        return (date.fromisoformat(after) - date.fromisoformat(before)).days if before and after else None

    o = {i["module_id"]: i for i in old["items"]}
    rows, max_shift = [], 0
    for i in new["items"]:
        p = o.get(i["module_id"])
        if not p:
            rows.append({"module_id": i["module_id"], "change": "added"}); continue
        old_checkpoint = p["evaluation"]["checkpoint_date"]
        new_checkpoint = i["evaluation"]["checkpoint_date"]
        de = shift(p["end"], i["end"])
        dc = shift(old_checkpoint, new_checkpoint)
        max_shift = max(max_shift, abs(de or 0), abs(dc or 0))
        if ((p["start"], p["end"], old_checkpoint, p.get("status")) !=
                (i["start"], i["end"], new_checkpoint, i.get("status"))):
            rows.append({"module_id": i["module_id"], "title": i["title"], "status": i["status"],
                         "old_start": p["start"], "new_start": i["start"], "old_end": p["end"], "new_end": i["end"],
                         "end_shift_days": de, "old_checkpoint": p["evaluation"]["checkpoint_date"],
                         "new_checkpoint": i["evaluation"]["checkpoint_date"], "checkpoint_shift_days": dc})
    return {"from_version": old.get("version"), "to_version": None, "changed_items": rows,
            "unchanged_items": len(new["items"]) - len(rows), "max_shift_days": max_shift,
            "old_last_end": old["summary"]["last_end"], "new_last_end": new["summary"]["last_end"]}


def _add_working_days(d: str, n: int) -> str:
    from datetime import timedelta
    x = date.fromisoformat(d)
    while n > 0:
        x += timedelta(days=1)
        if x.weekday() < 5:
            n -= 1
    return x.isoformat()


def quantify_options(snap, emp, plan, items, prev, overrides, now, dl) -> list[str]:
    """Turn an AT_RISK deadline into three costed options for the PoC manager (the system does not pick one)."""
    cutoff = dl["must_finish_by"]
    base = T.capacity_calendar(snap, emp, plan["plan_start"], weeks=30, overrides=overrides)
    window = [d for d in base["daily"] if now <= d["date"] <= cutoff and d["reason"] not in ("holiday", "leave")]
    current = round(sum(d["hours"] for d in window) / max(len(window), 1) * 5, 1)
    needed = None
    for h in range(int(current) + 1, 41):
        boost = [{"window_start": now, "window_end": cutoff, "learning_hours_per_week": h, "reason": "boost"}]
        cap = T.capacity_calendar(snap, emp, plan["plan_start"], weeks=30, overrides=boost + overrides)
        trial, _ = scheduler.schedule(items, cap["daily"], plan["plan_start"], now=now, previous=prev)
        if planner.deadline_check(trial, None, dl["deadline"])["status"] == "ON_TRACK":
            needed = h
            break
    late = [i for i in prev.values() if i["module_id"] in dl["late_modules"]]
    late_hours = round(sum(float(i["hours"]) for i in late), 1)
    last_checkpoint = scheduler.schedule_bounds(list(prev.values()))["last_checkpoint"]
    opts = []
    opts.append(f"Raise learning time from about {current:g} to {needed} h/week between {now} and {cutoff} (other constraints such as travel stay as they are)"
                if needed else f"Raising learning time alone cannot close the gap before {cutoff}")
    opts.append(f"Replace formal training for {', '.join(i['module_id'] for i in late)} ({late_hours:g} h) with SME pairing on the PoC work itself")
    opts.append(f"Ask the client to move the demo to {_add_working_days(last_checkpoint, 3)} or later "
                "(3 working days after the final assessment)"
                if last_checkpoint else "Confirm the remaining capacity and assessment dates before proposing a new demo date")
    return opts


def recalculate(plan: dict, event: dict) -> tuple[dict, dict]:
    new = json.loads(json.dumps(plan))
    now = event["announced_at"]
    if event["type"] in ("CAPACITY_CHANGE", "LEAVE_APPROVED", "SHIFT_CHANGE"):
        new["schedule_overrides"].append({k: event[k] for k in ("event_id", "window_start", "window_end", "learning_hours_per_week")}
                                         | {"reason": event.get("reason")})
    if event["type"] == "DEADLINE_SHIFT":
        new["deadline"] = {**(new.get("deadline") or {}), "deadline": event["new_deadline"]}
    emp = plan["employee_id"]
    snap = fstore.online_snapshot(max(plan["as_of"], now))
    cap = T.capacity_calendar(snap, emp, plan["plan_start"], weeks=30, overrides=new["schedule_overrides"])
    prev = {i["module_id"]: i for i in plan["items"]}
    items = [{k: v for k, v in i.items() if k not in ("start", "end", "status", "remaining_hours")} | {"evaluation": i["evaluation"]}
             for i in plan["items"]]
    if event["type"] == "DEADLINE_SHIFT":
        # capacity unchanged -> dates stay; only progress status and deadline risk are re-evaluated
        scheduled, warnings = [], list(plan["scheduler_warnings"])
        for item in plan["items"]:
            status = item["status"]
            if status in {"SCHEDULED", "IN_PROGRESS"} and item["end"]:
                if item["end"] < now:
                    status = "COMPLETED"
                elif item["start"] < now:
                    status = "IN_PROGRESS"
            scheduled.append({**item, "status": status})
    else:
        scheduled, warnings = scheduler.schedule(items, cap["daily"], plan["plan_start"], now=now, previous=prev)
    dl = planner.deadline_check(scheduled, None, (new.get("deadline") or {}).get("deadline"))
    if dl and dl["status"] == "AT_RISK":
        cur = {i["module_id"]: i for i in scheduled}
        dl["options_for_human_decision"] = quantify_options(snap, emp, plan, items, cur, new["schedule_overrides"], now, dl)
    new.update(items=scheduled, scheduler_warnings=warnings, deadline=dl, generated_at=now_iso(), run_id=RUN_ID,
               trigger=f"EVENT:{event['type']}", prereq_integrity=scheduler.prereq_integrity(scheduled))
    new["summary"] = {**new["summary"], **scheduler.schedule_bounds(scheduled)}
    if plan["track"] == "poc_shift" and dl:
        new["capstone"]["date"] = dl["deadline"]
    else:
        checkpoint = new["summary"]["last_checkpoint"]
        capstone = new["capstone"]["date"]
        if not checkpoint or not capstone or capstone < checkpoint:
            new["capstone"]["date"] = scheduler._next_checkpoint(cap["daily"], checkpoint, 3)
    diff = timeline_diff(plan, new)
    material = (bool(warnings) or diff["max_shift_days"] >= load_yaml("pipeline.yaml")["defaults"]["material_change_days"]
                or bool(dl and dl["status"] == "AT_RISK"))
    new["status"] = "PENDING_ACK" if material else plan["status"]
    flags = [flag for flag in new["human_review_flags"] if not flag.startswith(("PoC deadline", "Schedule review:"))]
    flags.extend(planner.timeline_review_flags(warnings, dl))
    if new["capstone"]["date"] is None:
        flags.append("Schedule review: no available capstone checkpoint")
    new["human_review_flags"] = flags
    diff.update(event_id=event["event_id"], material=bool(material), prereq_integrity=new["prereq_integrity"],
                deadline_status=dl["status"] if dl else None)
    return new, diff


def run_listener(events: list[dict] | None = None) -> dict:
    events = events if events is not None else read_topic()
    con = oltp.connect()
    active = {r["employee_id"]: r["plan_id"] for r in con.execute("SELECT employee_id, plan_id FROM plans")}
    stats = {"received": len(events), "applied": 0, "duplicates": 0, "quarantined": 0, "latencies_ms": []}
    for ev in sorted(events, key=lambda e: e.get("announced_at", "")):
        t0 = time.perf_counter()
        g = gates.check_event(ev, set(active))
        if g.verdict == "QUARANTINE":
            qd = QUARANTINE / "events"; qd.mkdir(parents=True, exist_ok=True)
            write_json(qd / f"{ev.get('event_id', 'unknown')}.json", {**g.as_dict(), "event": ev, "quarantined_at": now_iso()})
            stats["quarantined"] += 1
            LOGGER.log(STAGE, "event_quarantined", "WARN", event_id=ev.get("event_id"),
                       rules=",".join(sorted({f["rule"] for f in g.findings})))
            continue
        if con.execute("SELECT 1 FROM processed_events WHERE event_id=?", (ev["event_id"],)).fetchone():
            stats["duplicates"] += 1
            LOGGER.log(STAGE, "duplicate_event_ignored", event_id=ev["event_id"])
            continue
        plan_id = active[ev["employee_id"]]
        latest = oltp.latest_plan(con, plan_id)
        new, diff = recalculate(latest, ev)
        con.close()
        v = planner.persist_plan(new, f"EVENT:{ev['type']}", ev["event_id"], diff)
        diff["to_version"] = v
        con = oltp.connect()
        con.execute("UPDATE plan_versions SET diff_json=? WHERE plan_id=? AND version=?", (json.dumps(diff, default=str), plan_id, v))
        latency = round((time.perf_counter() - t0) * 1000, 1)
        con.execute("INSERT INTO processed_events VALUES (?,?,?,?,?,?)",
                    (ev["event_id"], ev["employee_id"], now_iso(), "APPLIED", v, latency))
        if diff["material"]:
            con.execute("INSERT INTO notifications VALUES (?,?,?,?,?)",
                        (now_iso(), new["approver_role"], ev["employee_id"], plan_id,
                         f"Material timeline change (max shift {diff['max_shift_days']}d, deadline {diff['deadline_status']}) — acknowledgement required"))
        con.commit()
        write_json(OUTPUTS / "timeline_diffs" / f"{plan_id}_v{diff['from_version']}_to_v{v}.json", diff)
        audit("svc-event-listener", "RECALCULATE_TIMELINE", f"{plan_id}/v{v}", event_id=ev["event_id"])
        stats["applied"] += 1
        stats["latencies_ms"].append(latency)
        LOGGER.log(STAGE, "timeline_recalculated", event_id=ev["event_id"], plan=plan_id, version=v,
                   changed=len(diff["changed_items"]), max_shift_days=diff["max_shift_days"],
                   new_last_end=diff["new_last_end"], material=diff["material"], prereq_ok=diff["prereq_integrity"],
                   latency_ms=latency)
    con.close()
    lat = sorted(stats["latencies_ms"])
    stats["p95_latency_ms"] = lat[int(0.95 * (len(lat) - 1))] if lat else None
    write_json(OUTPUTS / "event_listener_stats.json", stats)
    return stats
