"""Capacity-aware, prerequisite-safe scheduler (used by batch planning AND event-driven recalculation).

Day-level allocation: items are taken in topological (prerequisite-respecting) order and consume the
employee's daily learning capacity; an item never starts before all its prerequisites have ended.
Evaluation checkpoints land `reviewer_lead_days` working days after module end, on a day the employee is
available (not on leave / holiday) and preferably outside high-load windows.
On recalculation, completed items are frozen and in-progress items keep their progress.
"""
from __future__ import annotations

from datetime import date, timedelta

from pipeline.common import load_yaml

HIGH_LOAD = {"release", "quarter_end_close", "release_crunch", "client_travel", "poc_milestone_internal_review"}


def _next_checkpoint(daily: list[dict], after: str | None, lead: int) -> str | None:
    if after is None:
        return None
    remaining = max(lead, 1)
    for index, candidate in enumerate(daily):
        if candidate["date"] <= after or not candidate["available_for_checkpoint"]:
            continue
        remaining -= 1
        if remaining == 0:
            return next((d["date"] for d in daily[index:index + 10]
                         if d["available_for_checkpoint"] and d["reason"] not in HIGH_LOAD), candidate["date"])
    return None


def schedule_bounds(items: list[dict]) -> dict:
    starts = [item["start"] for item in items if item["start"]]
    ends = [item["end"] for item in items if item["end"]]
    checkpoints = [item["evaluation"]["checkpoint_date"] for item in items if item["evaluation"]["checkpoint_date"]]
    return {
        "first_start": min(starts, default=None),
        "last_end": max(ends) if ends and len(ends) == len(items) else None,
        "last_checkpoint": max(checkpoints) if checkpoints and len(checkpoints) == len(items) else None,
    }


def schedule(items: list[dict], daily: list[dict], start: str, now: str | None = None,
             previous: dict | None = None) -> tuple[list[dict], list[str]]:
    """items: ordered dicts with module_id, hours, prereqs. previous: {module_id: old item} for recalcs.
    Returns (scheduled items, warnings)."""
    lead = load_yaml("pipeline.yaml")["defaults"]["reviewer_lead_days"]
    begin = max(start, now or start)
    cap = {d["date"]: d["hours"] for d in daily}
    remaining_cap = dict(cap)
    end_of = {}
    out, warnings = [], []
    days = [d["date"] for d in daily]
    for it in items:
        it = dict(it)
        old = (previous or {}).get(it["module_id"])
        if (old and now and old["end"] and old["end"] < now and
                old.get("status") in ("COMPLETED", "SCHEDULED", "IN_PROGRESS")):
            it.update(start=old["start"], end=old["end"], status="COMPLETED", remaining_hours=0.0)
            it["evaluation"] = {**it["evaluation"], "checkpoint_date": old["evaluation"]["checkpoint_date"]}
            end_of[it["module_id"]] = it["end"]
            out.append(it)
            continue
        need = float(it["hours"])
        status = "SCHEDULED"
        fixed_start = None
        if old and now and old["start"] and old["end"] and old["start"] < now <= old["end"]:
            # in progress: credit hours already done in the previous timeline before `now`
            old_days = [d for d in days if old["start"] <= d <= old["end"] and cap.get(d, 0) > 0]
            elapsed = [d for d in old_days if d < now]
            done = need * len(elapsed) / max(len(old_days), 1)
            need = round(need - done, 2)
            status, fixed_start = "IN_PROGRESS", old["start"]
        blockers = [p for p in it["prereqs"] if p in end_of and end_of[p] is None]
        start_date, end_date = None, None
        if blockers:
            status = "BLOCKED_PREREQUISITE"
            warnings.append(f"{it['module_id']}: prerequisite has no finish date ({', '.join(blockers)})")
        else:
            earliest = max([begin] + [end_of[p] for p in it["prereqs"] if p in end_of])
            for current in days:
                if current < earliest or remaining_cap[current] <= 1e-9:
                    continue
                use = min(remaining_cap[current], need)
                remaining_cap[current] = round(remaining_cap[current] - use, 4)
                need = round(need - use, 4)
                start_date = start_date or current
                if need <= 1e-6:
                    end_date = current
                    break
            if end_date is None:
                status = "INSUFFICIENT_CAPACITY"
                warnings.append(f"{it['module_id']}: capacity horizon exhausted ({need:g}h unscheduled)")
        checkpoint = _next_checkpoint(daily, end_date, lead)
        if end_date and checkpoint is None:
            status = "CHECKPOINT_UNAVAILABLE"
            warnings.append(f"{it['module_id']}: no eligible evaluation checkpoint after training")
        it.update(start=fixed_start or start_date, end=end_date, status=status, remaining_hours=round(need, 4))
        it["evaluation"] = {**it["evaluation"], "checkpoint_date": checkpoint}
        end_of[it["module_id"]] = end_date
        out.append(it)
    # invariant: prerequisites end on/before dependent start
    pos = {i["module_id"]: i for i in out}
    for i in out:
        for p in i["prereqs"]:
            if p in pos and i["start"] and (not pos[p]["end"] or pos[p]["end"] > i["start"]):
                warnings.append(f"PREREQ_VIOLATION {p} ends {pos[p]['end']} after {i['module_id']} starts {i['start']}")
    return out, warnings


def working_days_before(d: str, n: int, daily: list[dict] | None = None) -> str:
    x = date.fromisoformat(d)
    k = 0
    while k < n:
        x -= timedelta(days=1)
        if x.weekday() < 5:
            k += 1
    return x.isoformat()


def prereq_integrity(items: list[dict]) -> bool:
    pos = {i["module_id"]: i for i in items}
    return all(pos[p]["end"] and pos[p]["end"] <= i["start"]
               for i in items if i["start"] for p in i["prereqs"] if p in pos)
