"""Stages 2-3: Bronze -> (parse) -> Quality Gates -> Silver (cleansed, conformed, provenance-tagged Parquet)
plus Quarantine for blocked records and the vector index used for reconciliation.

Silver tables (lakehouse/silver/*.parquet):
  identity (restricted)  employees  jd_requirements  jd_responsibilities  competency_targets
  skill_evidence  feedback_items  appraisals  ratings_360  expectations  assignments  modules
  rubrics  task_library  leave  holidays  shift_roster  calendar  delivery_events  org_directory
  historical_cohort  recent_plans  quality_results
"""
from __future__ import annotations

import io
import json
from datetime import date, timedelta

import pandas as pd

from pipeline.common import LOGGER, QUARANTINE, RUN_ID, SILVER, audit, load_yaml, now_iso, write_json
from pipeline.s1_ingestion.ingest import latest_bronze, read_bronze
from pipeline.s2_quality_gates import gates
from pipeline.s2_quality_gates.gates import GateResult
from pipeline.s2_quality_gates.pii import mask as pii_mask
from pipeline.s3_storage import parsers
from pipeline.s3_storage.vector_store import VectorStore

STAGE = "s2_s3_gates_silver"


def _csv(source: str) -> list[tuple[dict, pd.DataFrame]]:
    return [(e, pd.read_csv(io.StringIO(read_bronze(e)), dtype=str, keep_default_na=False)) for e in latest_bronze(source)]


def _json(source: str) -> list[tuple[dict, object]]:
    return [(e, json.loads(read_bronze(e))) for e in latest_bronze(source)]


def _text(source: str) -> list[tuple[dict, str]]:
    return [(e, read_bronze(e)) for e in latest_bronze(source)]


class SilverBuilder:
    def __init__(self):
        self.results: list[GateResult] = []
        self.tables: dict[str, list[dict]] = {}
        self.quarantined_employees: set[str] = set()
        self.vs = VectorStore()
        self.oov_terms: list[dict] = []

    # ---------------------------------------------------------------- bookkeeping
    def gate(self, g: GateResult, payload=None) -> bool:
        self.results.append(g)
        if g.verdict == "QUARANTINE":
            qdir = QUARANTINE / "records" / g.record_type
            qdir.mkdir(parents=True, exist_ok=True)
            safe_id = g.record_id.replace(":", "_").replace("/", "_")
            write_json(qdir / f"{safe_id}.json", {**g.as_dict(), "quarantined_at": now_iso(), "run_id": RUN_ID,
                                                  "payload_masked": payload, "fallback": self._fallback(g),
                                                  "ticket": f"DQ-{abs(hash(g.record_id)) % 100000:05d}"})
            LOGGER.log(STAGE, "record_quarantined", "WARN", type=g.record_type, id=g.record_id,
                       rules=",".join(sorted({f["rule"] for f in g.findings if f["action"] == "QUARANTINE"})))
            audit("svc-quality-gate", "QUARANTINE", f"{g.record_type}/{g.record_id}", decision="BLOCK")
            return False
        if g.verdict == "WARN":
            LOGGER.log(STAGE, "record_passed_with_warning", type=g.record_type, id=g.record_id,
                       rules=",".join(sorted({f["rule"] for f in g.findings})))
        return True

    @staticmethod
    def _fallback(g: GateResult) -> str:
        if g.record_type == "employee":
            return "Plan generation blocked for this employee; any last-known-good approved plan stays active; data steward ticket raised"
        if g.record_type in ("resume", "interview_feedback", "week1_notes", "adhoc_document"):
            return "Document excluded from features; raw copy restricted to DPO; owner asked to resubmit a minimised version"
        if g.record_type == "appraisal":
            return "Row excluded from appraisal features; HRBP notified to correct the source system"
        return "Record excluded; downstream uses previous valid version"

    def add(self, table: str, rows):
        if isinstance(rows, dict):
            rows = [rows]
        self.tables.setdefault(table, []).extend(rows)

    # ---------------------------------------------------------------- build
    def _ingestion_results(self):
        """Fold ingestion-time checks (ING-001 quarantined files, ING-002 schema drift) into the quality report."""
        from pipeline.s1_ingestion.ingest import MANIFEST
        for rf in sorted((QUARANTINE / "files").glob("*.reason.json")) if (QUARANTINE / "files").exists() else []:
            r = json.loads(rf.read_text())
            g = GateResult("file", r["file_name"], r["original_path"])
            g.add(r.get("rule", "ING-000"), r["reason"])
            self.results.append(g)
        seen = {}
        if MANIFEST.exists():
            for line in MANIFEST.read_text().splitlines():
                e = json.loads(line)
                if e.get("schema_drift"):
                    seen[e["file_name"]] = e
        for name, e in seen.items():
            g = GateResult("file", name, e["original_path"])
            g.add("ING-002", f"new column(s) {e['schema_drift']} not in the schema contract; ingested and logged for review")
            self.results.append(g)

    def build(self) -> dict:
        self._ingestion_results()
        directory = {k: v for e, d in _json("org_directory") for k, v in d.items()}
        self.add("org_directory", [{"person_id": k, **{kk: (json.dumps(vv) if isinstance(vv, list) else vv) for kk, vv in v.items()}}
                                   for k, v in directory.items()])

        # ---- JDs + competency matrix (reference data)
        jd_registry: dict = {}
        jd_docs = {}
        for e, j in _json("jd_repository"):
            g = gates.check_jd(j, e["original_path"])
            if self.gate(g, j):
                jd_registry.setdefault(j["jd_id"], {})[j["version"]] = {"status": j["status"], "superseded_by": j.get("superseded_by")}
                jd_docs[(j["jd_id"], j["version"])] = j
                for s in j["required_skills"]:
                    self.add("jd_requirements", {"jd_id": j["jd_id"], "version": j["version"], "status": j["status"],
                                                 "effective_from": j["effective_from"], **s, "source_hash": e["content_hash"][:16]})
                for i, r in enumerate(j["responsibilities"]):
                    self.add("jd_responsibilities", {"jd_id": j["jd_id"], "version": j["version"], "idx": i, "text": r})
                    self.vs.upsert(f"{j['jd_id']}:v{j['version']}", "jd_responsibility", r, jd_id=j["jd_id"],
                                   version=j["version"], status=j["status"], idx=i, source_hash=e["content_hash"][:16])
        for e, m in _json("competency_matrix"):
            if "competencies" in m:
                for s, lvl in m["competencies"].items():
                    self.add("competency_targets", {"matrix_id": m["matrix_id"], "version": m["version"],
                                                    "effective_from": m["effective_from"], "status": m["status"],
                                                    "target_jd_id": m["target_jd_id"], "skill": s, "target_level": lvl})
            elif "projects" in m:
                for p in m["projects"]:
                    self.add("project_history", {"employee_id": m["employee_id"], **p})
        # PoC JD-like registry entry (assignment target is the PoC brief)
        jd_registry.setdefault("POC-117", {})["1.0"] = {"status": "active"}

        # ---- catalogue
        rubric_registry: dict = {}
        for e, rubs in _json("rubric_templates"):
            for r in rubs:
                if self.gate(gates.check_rubric(r), r):
                    rubric_registry.setdefault(r["template_id"], {})[str(r["version"])] = {"status": r["status"], "superseded_by": r.get("superseded_by")}
                    self.add("rubrics", {**{k: v for k, v in r.items() if k not in ("criteria", "evidence")},
                                         "version": str(r["version"]), "criteria": json.dumps(r["criteria"]),
                                         "evidence": json.dumps(r.get("evidence", []))})
                    self.vs.upsert(f"{r['template_id']}:v{r['version']}", "rubric",
                                   f"{r['evaluation_type']} " + " ".join(c["name"] for c in r["criteria"]),
                                   version=str(r["version"]), status=r["status"])
        for e, df in _csv("lms_modules"):
            mods = df.to_dict("records")
            for g, m in zip(gates.check_modules(mods, rubric_registry), mods):
                if self.gate(g, m):
                    rv = g.remaps.get(f"Rubric:{m['rubric_template_id']}", {}).get("to", m["rubric_version"])
                    self.add("modules", {**m, "level": int(m["level"]), "hours": float(m["hours"]),
                                         "rubric_version_effective": str(rv), "rubric_remapped": bool(g.remaps)})
                    self.vs.upsert(m["module_id"], "module", f"{m['title']} {m['skill'].replace('_', ' ')}",
                                   skill=m["skill"], level=int(m["level"]))
        for e, lib in _json("task_library"):
            self.add("task_library", [{"module_id": k, "task": v} for k, v in lib.items()])

        # ---- employees
        employees = {}
        for e, df in _csv("hrms_employees"):
            for r in df.to_dict("records"):
                g = gates.check_employee(r, jd_registry, directory, e["original_path"])
                masked_payload = {k: v for k, v in r.items() if k not in ("email", "phone", "display_name")}
                if self.gate(g, masked_payload):
                    jd_ver = g.remaps.get(f"JD:{r['current_jd_id']}", {}).get("to", r["current_jd_version"])
                    employees[r["employee_id"]] = {**r, "current_jd_version_effective": jd_ver}
                    self.add("employees", {k: v for k, v in r.items() if k not in ("email", "phone", "display_name")}
                             | {"current_jd_version_effective": jd_ver, "jd_remapped": bool(g.remaps),
                                "source_hash": e["content_hash"][:16]})
                    self.add("identity", {"employee_id": r["employee_id"], "display_name": r["display_name"],
                                          "data_class": "restricted_identity"})
                else:
                    self.quarantined_employees.add(r["employee_id"])
        names = {k: v["display_name"] for k, v in employees.items()}
        all_names = names | {"E1004": "Vikram S"}

        def orphan_check(g: GateResult, emp: str):
            if emp in self.quarantined_employees:
                g.add("REF-005", f"parent employee {emp} is quarantined")

        # ---- resumes
        for e, txt in _text("ats_resumes"):
            emp = e["file_name"].split("_")[0]
            g, masked = gates.check_document_pii(txt, "resume", emp, e["original_path"])
            orphan_check(g, emp)
            masked, _ = pii_mask(masked, [all_names.get(emp, "")])
            if self.gate(g, masked[:400]):
                self.add("skill_evidence", parsers.parse_resume(masked, emp, e["bronze_path"]))
                self.add("documents", {"doc_id": e["bronze_path"], "employee_id": emp, "doc_type": "resume",
                                       "masked_text": masked, "content_hash": e["content_hash"][:16]})

        # ---- interview feedback
        for e, txt in _text("ats_interviews"):
            emp = e["file_name"].split("_")[0]
            g, masked = gates.check_document_pii(txt, "interview_feedback", emp, e["original_path"])
            p = parsers.parse_interview(masked, e["bronze_path"])
            gates.check_interview(p, jd_registry, g)
            orphan_check(g, emp)
            if self.gate(g, masked[:400]):
                self.add("feedback_items", p["items"])
                for it in p["items"]:
                    self.add("skill_evidence", {"employee_id": emp, "skill": it["skill"], "level": it["implied_level"],
                                                "source": "interview", "confidence": 0.9, "doc_id": it["doc_id"],
                                                "line_no": it["line_no"], "snippet": it["text"][:160], "event_ts": it["event_ts"]})

        # ---- appraisals
        appraisal_items_by_emp: dict[str, list] = {}
        for e, df in _csv("appraisals"):
            for r in df.to_dict("records"):
                g = gates.check_appraisal(r, e["original_path"])
                orphan_check(g, r["employee_id"])
                if self.gate(g, r):
                    self.add("appraisals", {"employee_id": r["employee_id"], "cycle": r["cycle"], "cycle_end": r["cycle_end"],
                                            "rating": float(r["rating"]), "rating_norm_5": round(float(r["rating"]) / float(r["scale_max"]) * 5, 2),
                                            "reviewer_id": r["reviewer_id"], "event_ts": r["cycle_end"]})
                    items = parsers.appraisal_items(r, e["bronze_path"])
                    self.add("feedback_items", items)
                    self.add("skill_evidence", [{"employee_id": it["employee_id"], "skill": it["skill"], "level": it["implied_level"],
                                                 "source": "appraisal", "confidence": 0.8, "doc_id": it["doc_id"], "line_no": None,
                                                 "snippet": it["text"][:160], "event_ts": it["event_ts"]} for it in items])
                    appraisal_items_by_emp.setdefault(r["employee_id"], []).extend(items)

        # ---- 360 feedback
        ratings_by_emp = {}
        for e, lst in _json("feedback_360"):
            for f in lst:
                g = GateResult("feedback_360", f["employee_id"], e["original_path"])
                if any(not 1 <= v <= 5 for v in f["ratings"].values()):
                    g.add("SCH-002", "360 rating outside 1..5")
                orphan_check(g, f["employee_id"])
                if not self.gate(g, {"employee_id": f["employee_id"]}):
                    continue
                ratings_by_emp[f["employee_id"]] = f["ratings"]
                for s, v in f["ratings"].items():
                    self.add("ratings_360", {"employee_id": f["employee_id"], "skill": s, "rating": v,
                                             "respondents": f["respondents"], "event_ts": f["collected_on"]})
                    self.add("skill_evidence", {"employee_id": f["employee_id"], "skill": s, "level": float(v),
                                                "source": "feedback_360", "confidence": 0.85, "doc_id": e["bronze_path"],
                                                "line_no": None, "snippet": f"360 avg rating ({f['respondents']} respondents)",
                                                "event_ts": f["collected_on"]})
                for c in f["comments"]:
                    neg = any(w in c.lower() for w in ("needs", "not yet", "inconsistent", "has not", "escalate"))
                    for s, _ in parsers.find_skills(c)[:1]:
                        self.add("feedback_items", {"employee_id": f["employee_id"], "skill": s,
                                                    "polarity": "gap" if neg else "positive", "severity": 2 if neg else 0,
                                                    "implied_level": None, "source": "feedback_360", "doc_id": e["bronze_path"],
                                                    "line_no": None, "text": c, "event_ts": f["collected_on"]})
        for emp, items in appraisal_items_by_emp.items():
            if emp in ratings_by_emp:
                g = gates.check_feedback_conflict(emp, items, ratings_by_emp[emp], "performance/*")
                self.gate(g)
                for fnd in g.findings:
                    self.add("feedback_conflicts", {"employee_id": emp, "skill": fnd["skill"], "manager_level": fnd["manager"],
                                                    "peer_360_level": fnd["peer_360"], "policy": "conservative_min",
                                                    "routed_to": "L&D partner"})

        # ---- PoC brief, kickoff transcript, KT docs (vector index first, then reconciliation)
        briefs = {}
        for e, txt in _text("poc_briefs"):
            g, masked = gates.check_document_pii(txt, "poc_brief", e["file_name"], e["original_path"])
            if self.gate(g, masked[:300]):
                pid = e["file_name"].split(".")[0]
                briefs[pid] = {"text": masked, "doc_id": e["bronze_path"], "event_ts": parsers.doc_date(masked)}
                for i, sent in enumerate([s.strip() for s in masked.replace("\n", " ").split(".") if len(s.strip()) > 15]):
                    self.vs.upsert(pid, "poc_brief", sent, idx=i, version="1.0", source_hash=e["content_hash"][:16])
        adhoc = []
        for e, txt in _text("adhoc_docs"):
            g, masked = gates.check_document_pii(txt, "adhoc_document", e["file_name"], e["original_path"])
            if self.gate(g, masked[:300]):
                adhoc.append((e, masked))
                kind = "kickoff_transcript" if "transcript" in e["file_name"].lower() else "kt_document"
                for i, sent in enumerate([s.strip() for s in masked.replace("\n", " ").split(".") if len(s.strip()) > 15]):
                    self.vs.upsert(e["file_name"], kind, sent, idx=i, source_hash=e["content_hash"][:16])
                for t in parsers.unknown_tech_terms(masked):
                    self.oov_terms.append({"term": t, "doc_id": e["bronze_path"]})
        self.vs.build()

        # ---- Week-1 'unsaid' expectations reconciled against the employee's active JD
        rules = load_yaml("scoring_rules.yaml")["unsaid_expectations"]
        for e, txt in _text("week1_checkins"):
            g, masked = gates.check_document_pii(txt, "week1_notes", e["file_name"], e["original_path"])
            p = parsers.parse_week1(masked, e["bronze_path"])
            emp = p["employee_id"]
            orphan_check(g, emp)
            if emp in employees and p.get("jd_ref"):
                ref = p["jd_ref"].replace(" ", ":")
                exp_ref = f"{employees[emp]['current_jd_id']}:v{employees[emp]['current_jd_version_effective']}"
                if ref != exp_ref:
                    g.add("REF-002", f"week-1 note references {ref} but active JD is {exp_ref}")
            if not self.gate(g, masked[:300]):
                continue
            jd_key = f"{employees[emp]['current_jd_id']}:v{employees[emp]['current_jd_version_effective']}"
            for it in p["items"]:
                hits = self.vs.search(it["text"], k=1, doc_type="jd_responsibility", where={"doc_id": jd_key})
                best = hits[0] if hits else {"similarity": 0.0, "text": None}
                corr = self.vs.search(it["text"], k=1, doc_type="kt_document")
                in_ref = best["similarity"] >= rules["similarity_threshold"]
                self.add("expectations", {
                    "employee_id": emp, "origin": "week1_checkin", "item": it["text"], "skills": json.dumps(it["skills"]),
                    "reference_doc": jd_key, "best_match": best["text"], "similarity": best["similarity"],
                    "status": "covered_by_jd" if in_ref else "unsaid_delta",
                    "corroborated_by": corr[0]["doc_id"] if corr and corr[0]["similarity"] > 0.08 else None,
                    "doc_id": p["doc_id"], "line_no": it["line_no"], "author_role": p["author_role"], "event_ts": p["event_ts"]})
                if not in_ref:
                    for s in it["skills"]:
                        self.add("skill_evidence", {"employee_id": emp, "skill": s, "level": 0.0, "source": "week1_observation",
                                                    "confidence": 0.0, "doc_id": p["doc_id"], "line_no": it["line_no"],
                                                    "snippet": "unsaid responsibility (target only)", "event_ts": p["event_ts"]})

        # ---- assignments (PoC / secondment) + kickoff reconciliation against brief
        for e, df in _csv("assignments"):
            for r in df.to_dict("records"):
                g = GateResult("assignment", r["assignment_id"], e["original_path"])
                if not r.get("target_stack"):
                    g.add("SCH-001", "target_stack missing")
                if r.get("demo_date") and r["demo_date"] < r["start"]:
                    g.add("LOG-001", "demo date before assignment start")
                orphan_check(g, r["employee_id"])
                if not self.gate(g, r):
                    continue
                self.add("assignments", {**r, "allocation_pct": float(r["allocation_pct"]), "event_ts": r["recorded_at"]})
                for s in r["current_stack"].split(";"):
                    self.add("skill_evidence", {"employee_id": r["employee_id"], "skill": s, "level": 3.0,
                                                "source": "assignment_stack", "confidence": 0.7, "doc_id": e["bronze_path"],
                                                "line_no": None, "snippet": "current stack per PMO", "event_ts": r["recorded_at"]})
                b = briefs.get(r["poc_id"])
                for se, txt in adhoc:
                    if r["poc_id"] in txt:
                        tp = parsers.parse_transcript(txt, se["bronze_path"])
                        for it in tp["items"]:
                            if not it["skills"]:
                                continue
                            hits = self.vs.search(it["text"], k=1, doc_type="poc_brief", where={"doc_id": r["poc_id"]})
                            sim = hits[0]["similarity"] if hits else 0.0
                            new_sk = [s for s in it["skills"] if s not in r["target_stack"].split(";")]
                            status = "unsaid_delta" if (new_sk and sim < rules["similarity_threshold"]) else "covered_by_brief"
                            if any(w in it["text"].lower() for w in ("have not used", "i have", "i am new")):
                                status = "self_report"
                            self.add("expectations", {
                                "employee_id": r["employee_id"], "origin": "poc_kickoff_transcript", "item": it["text"],
                                "skills": json.dumps(new_sk if status == "unsaid_delta" else it["skills"]),
                                "reference_doc": f"{r['poc_id']}:v1.0", "best_match": hits[0]["text"] if hits else None,
                                "similarity": sim, "status": status, "corroborated_by": None, "doc_id": tp["doc_id"],
                                "line_no": it["line_no"], "author_role": it["speaker_role"], "event_ts": tp["event_ts"]})
                            if "have not used azure" in it["text"].lower():
                                for s in ("azure_fundamentals", "python"):
                                    self.add("skill_evidence", {"employee_id": r["employee_id"], "skill": s, "level": 0.0,
                                                                "source": "transcript_self_report", "confidence": 0.75,
                                                                "doc_id": tp["doc_id"], "line_no": it["line_no"],
                                                                "snippet": it["text"][:160], "event_ts": tp["event_ts"]})

        # ---- schedule signals
        horizon_start = date.fromisoformat(load_yaml("pipeline.yaml")["reference_date"])
        horizon = [(horizon_start + timedelta(weeks=i)).isoformat() for i in range(gates.RULES["thresholds"]["planning_horizon_weeks"])]
        cal_rows = []
        for e, df in _csv("calendar"):
            cal_rows += df.to_dict("records")
        for emp in employees:
            weeks = {r["week_start"] for r in cal_rows if r["employee_id"] == emp}
            g = gates.check_schedule_coverage(emp, weeks, horizon)
            self.gate(g)
            if g.findings:
                self.add("schedule_flags", {"employee_id": emp, "flag": "capacity_imputed",
                                            "missing_weeks": json.dumps(g.findings[0]["missing_weeks"])})
        self.add("calendar", [{**r, "contracted_hours": float(r["contracted_hours"]), "meeting_hours": float(r["meeting_hours"]),
                               "learning_hours_committed": float(r["learning_hours_committed"]), "event_ts": r["synced_at"][:10]}
                              for r in cal_rows if r["employee_id"] not in self.quarantined_employees])
        for e, df in _csv("hrms_leave"):
            for r in df.to_dict("records"):
                g = gates.check_leave(r)
                self.gate(g, r)
                if g.verdict != "QUARANTINE":
                    self.add("leave", {**r, "usable": r["status"] == "approved", "event_ts": r["recorded_at"]})
        for src, tbl in (("hrms_shift_roster", "shift_roster"), ("holidays", "holidays"), ("delivery_events", "delivery_events")):
            for e, df in _csv(src):
                rows = df.to_dict("records")
                if tbl == "delivery_events":
                    rows = [{**r, "event_ts": r["recorded_at"]} for r in rows]
                self.add(tbl, rows)
        for e, df in _csv("historical_outcomes"):
            self.add("historical_cohort" if "historical" in e["file_name"] else "recent_plans", df.to_dict("records"))
        for e, lab in _json("sme_labels"):
            self.add("sme_labels", [{"employee_id": k, "module_id": m} for k, v in lab.items() for m in v])

        # ---- persist
        self.add("quality_results", [{"record_type": g.record_type, "record_id": g.record_id, "source_doc": g.source_doc,
                                      "verdict": g.verdict, "rules": ",".join(sorted({f["rule"] for f in g.findings})),
                                      "messages": " | ".join(f["message"] for f in g.findings), "run_id": RUN_ID}
                                     for g in self.results])
        self.add("oov_terms", self.oov_terms or [{"term": None, "doc_id": None}])
        for name, rows in self.tables.items():
            df = pd.DataFrame(rows)
            for c in df.columns:
                if df[c].dtype == object:
                    df[c] = df[c].map(lambda v: None if v is None else (json.dumps(v) if isinstance(v, (list, dict)) else str(v)))
            df.to_parquet(SILVER / f"{name}.parquet", index=False)
        self.vs.save()
        summary = {v: sum(1 for g in self.results if g.verdict == v) for v in ("PASS", "WARN", "QUARANTINE")}
        write_json(SILVER.parent / "quality_report.json", {"run_id": RUN_ID, "summary": summary,
                                                           "results": [g.as_dict() for g in self.results]})
        LOGGER.log(STAGE, "silver_written", tables=len(self.tables), vector_chunks=len(self.vs.chunks), **summary)
        return {"summary": summary, "tables": {k: len(v) for k, v in self.tables.items()},
                "quarantined_employees": sorted(self.quarantined_employees)}


def build_silver() -> dict:
    return SilverBuilder().build()


if __name__ == "__main__":
    print(json.dumps(build_silver(), indent=2))
