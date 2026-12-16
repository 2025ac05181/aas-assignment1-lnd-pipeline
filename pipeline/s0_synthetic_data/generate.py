"""Stage 0: synthetic dataset written to data/landing/ as if exported by each source system.

Case 1  E1001  New hire (Data Engineer II): resume, interview feedback, JD, Week-1 'unsaid' notes.
Case 2  E1002  Promotion candidate (Senior SWE -> Engineering Lead): current/target JD, appraisals, 360.
Case 3  E1003  PoC assignment (Java backend dev -> GenAI PoC on Azure): stack, brief, tight demo date.
Case 4  E1004  Intentionally malformed: missing JD version, exposed Aadhaar/PAN, contradictory fields.
Plus: learning catalogue + rubric templates, HRMS leave/shift/holidays, calendar, delivery events,
ad-hoc KT docs / transcripts, a schedule-change event stream and a historical cohort for backtesting.
All people and companies are fictitious.
"""
from __future__ import annotations

import csv
import json
import shutil
from datetime import date, timedelta

import numpy as np

from pipeline.common import LANDING, LOGGER

STAGE = "s0_synthetic_data"


def _w(rel: str, text: str):
    p = LANDING / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.strip() + "\n", encoding="utf-8")


def _csv(rel: str, rows: list[dict]):
    p = LANDING / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _json(rel: str, obj):
    p = LANDING / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------------------------- HRMS
def hrms():
    _csv("hrms/employees.csv", [
        dict(employee_id="E1001", display_name="Aarav Mehta", track="onboarding", current_role="Data Engineer II",
             current_jd_id="JD-DE2", current_jd_version="3.2", target_jd_id="", target_jd_version="",
             grade="L4", join_date="2026-11-30", tenure_months=0, manager_id="M2001", lnd_partner_id="LD01",
             location="Pune", shift_pattern="day", employment_type="FTE", plan_as_of="2026-12-11",
             email="aarav.mehta@northwind-fin.example", phone="+91 98200 11223"),
        dict(employee_id="E1002", display_name="Priya Nair", track="promotion", current_role="Senior Software Engineer",
             current_jd_id="JD-SSE", current_jd_version="4.1", target_jd_id="JD-EL", target_jd_version="2.0",
             grade="L5", join_date="2021-03-15", tenure_months=68, manager_id="M2002", lnd_partner_id="LD01",
             location="Bengaluru", shift_pattern="day", employment_type="FTE", plan_as_of="2026-12-11",
             email="priya.nair@northwind-fin.example", phone="+91 99860 44556"),
        dict(employee_id="E1003", display_name="Rahul Verma", track="poc_shift", current_role="Backend Engineer (Java)",
             current_jd_id="JD-BE", current_jd_version="2.2", target_jd_id="POC-117", target_jd_version="1.0",
             grade="L4", join_date="2023-08-01", tenure_months=40, manager_id="M2003", lnd_partner_id="LD02",
             location="Hyderabad", shift_pattern="rotational", employment_type="FTE", plan_as_of="2026-12-11",
             email="rahul.verma@northwind-fin.example", phone="+91 90000 77889"),
        # CASE 4 — malformed: JD version missing, join date after plan date, tenure contradicts track,
        # unknown manager, email field holds a personal address.
        dict(employee_id="E1004", display_name="Vikram S", track="promotion", current_role="Intern",
             current_jd_id="JD-DE2", current_jd_version="", target_jd_id="JD-EL", target_jd_version="2.0",
             grade="L1", join_date="2027-02-01", tenure_months=0, manager_id="M9999", lnd_partner_id="LD01",
             location="Chennai", shift_pattern="day", employment_type="Intern", plan_as_of="2026-12-11",
             email="vikram.s.personal@gmail.com", phone="9845012345"),
    ])
    _csv("hrms/leave.csv", [
        dict(leave_id="LV-501", employee_id="E1002", start="2026-12-24", end="2026-12-26", type="earned", status="approved", recorded_at="2026-11-20"),
        dict(leave_id="LV-502", employee_id="E1003", start="2027-01-14", end="2027-01-15", type="earned", status="approved", recorded_at="2026-12-01"),
        dict(leave_id="LV-503", employee_id="E1001", start="2027-01-26", end="2027-01-26", type="festival", status="pending", recorded_at="2026-12-09"),
    ])
    roster = []
    monday = date(2026, 12, 14)
    for wk in range(14):
        ws = monday + timedelta(weeks=wk)
        roster.append(dict(employee_id="E1003", week_start=ws.isoformat(), shift=["general", "night", "general", "evening"][wk % 4]))
    _csv("hrms/shift_roster.csv", roster)
    _csv("hrms/holidays.csv", [
        dict(date="2026-12-25", name="Christmas", location="ALL"),
        dict(date="2027-01-01", name="New Year", location="ALL"),
        dict(date="2027-01-14", name="Makar Sankranti / Pongal", location="Hyderabad"),
        dict(date="2027-01-26", name="Republic Day", location="ALL"),
        dict(date="2027-03-04", name="Holi", location="ALL"),
    ])


# ------------------------------------------------------------------------------------------ JDs etc.
def jds():
    de2_resp = [
        "Design, build and operate batch pipelines in Airflow and Spark that load finance ledger data into the lakehouse",
        "Build and maintain Kafka consumers for the payments event stream with exactly-once semantics",
        "Model curated datasets using dimensional modelling for finance reporting",
        "Implement automated data quality checks and publish data quality metrics",
        "Write performant SQL and review peers' pull requests",
        "Participate in sprint ceremonies and communicate status to the product owner",
    ]
    _json("jd_repository/JD-DE2_v3.2.json", {
        "jd_id": "JD-DE2", "version": "3.2", "status": "active", "effective_from": "2026-07-01",
        "role": "Data Engineer II", "grade": "L4", "family": "Data Platform",
        "required_skills": [
            {"skill": "python", "target_level": 3, "weight": 0.14}, {"skill": "sql", "target_level": 4, "weight": 0.14},
            {"skill": "data_modelling", "target_level": 3, "weight": 0.10}, {"skill": "airflow", "target_level": 3, "weight": 0.10},
            {"skill": "spark", "target_level": 3, "weight": 0.10}, {"skill": "kafka", "target_level": 3, "weight": 0.16},
            {"skill": "data_quality", "target_level": 3, "weight": 0.12}, {"skill": "git", "target_level": 3, "weight": 0.04},
            {"skill": "stakeholder_communication", "target_level": 2, "weight": 0.10}],
        "responsibilities": de2_resp,
        "description": "Data Engineer II in the Finance Data Platform team. " + " ".join(de2_resp)})
    _json("jd_repository/JD-DE2_v3.1.json", {
        "jd_id": "JD-DE2", "version": "3.1", "status": "deprecated", "effective_from": "2025-04-01", "superseded_by": "3.2",
        "role": "Data Engineer II", "grade": "L4", "family": "Data Platform",
        "required_skills": [{"skill": "python", "target_level": 3, "weight": 0.2}, {"skill": "sql", "target_level": 4, "weight": 0.2},
                            {"skill": "airflow", "target_level": 3, "weight": 0.2}, {"skill": "spark", "target_level": 3, "weight": 0.2},
                            {"skill": "data_modelling", "target_level": 3, "weight": 0.2}],
        "responsibilities": de2_resp[:1] + de2_resp[2:], "description": "Legacy JD without streaming."})
    sse_resp = ["Design and deliver backend services end to end", "Review code and designs of peers",
                "Mentor junior engineers informally", "Own production quality for owned services"]
    _json("jd_repository/JD-SSE_v4.1.json", {
        "jd_id": "JD-SSE", "version": "4.1", "status": "active", "effective_from": "2025-10-01",
        "role": "Senior Software Engineer", "grade": "L5", "family": "Engineering",
        "required_skills": [{"skill": "system_design", "target_level": 3, "weight": 0.3}, {"skill": "java", "target_level": 4, "weight": 0.3},
                            {"skill": "mentoring", "target_level": 2, "weight": 0.2}, {"skill": "stakeholder_communication", "target_level": 3, "weight": 0.2}],
        "responsibilities": sse_resp, "description": "Senior Software Engineer. " + " ".join(sse_resp)})
    el_resp = ["Set technical direction for a team of 6-8 engineers and own architecture decisions",
               "Break down roadmap items, delegate work and plan delivery across sprints",
               "Coach and mentor engineers, run 1:1s and growth conversations",
               "Manage cross-team stakeholders including product managers and partner teams",
               "Run structured hiring interviews and calibrate the bar",
               "Resolve conflicts within the team and escalate risks early"]
    _json("jd_repository/JD-EL_v2.0.json", {
        "jd_id": "JD-EL", "version": "2.0", "status": "active", "effective_from": "2026-10-01",
        "role": "Engineering Lead", "grade": "L6", "family": "Engineering",
        "required_skills": [{"skill": "technical_leadership", "target_level": 4, "weight": 0.16}, {"skill": "system_design", "target_level": 4, "weight": 0.14},
                            {"skill": "delegation", "target_level": 3, "weight": 0.12}, {"skill": "mentoring", "target_level": 3, "weight": 0.12},
                            {"skill": "stakeholder_management", "target_level": 4, "weight": 0.16}, {"skill": "hiring_interviewing", "target_level": 3, "weight": 0.08},
                            {"skill": "delivery_planning", "target_level": 4, "weight": 0.14}, {"skill": "conflict_resolution", "target_level": 3, "weight": 0.08}],
        "responsibilities": el_resp, "description": "Engineering Lead. " + " ".join(el_resp)})
    be_resp = ["Build Spring Boot microservices on the on-prem platform", "Write PL/SQL against the Oracle claims database",
               "Support production incidents during rotational shifts"]
    for v, st in (("2.2", "deprecated"), ("2.3", "active")):
        _json(f"jd_repository/JD-BE_v{v}.json", {
            "jd_id": "JD-BE", "version": v, "status": st, "effective_from": "2024-01-01" if v == "2.2" else "2026-04-01",
            **({"superseded_by": "2.3"} if st == "deprecated" else {}),
            "role": "Backend Engineer (Java)", "grade": "L4", "family": "Engineering",
            "required_skills": [{"skill": "java", "target_level": 4, "weight": 0.4}, {"skill": "spring_boot", "target_level": 3, "weight": 0.3},
                                {"skill": "oracle_db", "target_level": 3, "weight": 0.3}],
            "responsibilities": be_resp, "description": "Backend Engineer. " + " ".join(be_resp)})
    # Promotion bar (competency matrix) — two versions so drift monitoring can detect a bar change.
    for ver, eff, bump in (("PB-2026H1", "2026-01-01", 0), ("PB-2026H2", "2026-10-01", 1)):
        _json(f"competency/competency_matrix_EL_{ver}.json", {
            "matrix_id": "CM-EL", "version": ver, "effective_from": eff, "target_jd_id": "JD-EL",
            "status": "active" if bump else "superseded",
            "competencies": {"technical_leadership": 4, "system_design": 4, "delegation": 3, "mentoring": 3,
                             "stakeholder_management": 3 + bump, "hiring_interviewing": 3,
                             "delivery_planning": 3 + bump, "conflict_resolution": 3},
            "evidence_required": "Two quarters of sustained behaviour, observed by at least two reviewers"})


# ------------------------------------------------------------------------------------ Case documents
def case_documents():
    # ---------- CASE 1 (new hire)
    _w("ats/resumes/E1001_resume.txt", """
AARAV MEHTA | Pune | aarav.mehta@northwind-fin.example | +91 98200 11223
Submitted: 2026-10-20 | Data Engineer — 3 years experience

SUMMARY
Data engineer with 3 years building batch pipelines for an e-commerce analytics team.

SKILLS
- Python (pandas, PySpark scripts) — proficient, production pipelines for 3 years
- SQL — strong; window functions and query tuning on Postgres
- Airflow — hands-on, built and operated 40+ DAGs
- Spark — working knowledge, basic PySpark jobs on Databricks
- AWS S3 / Glue — proficient
- Git and pull requests — solid
- Kafka — coursework only, some exposure in a hackathon
- Data quality — familiar with Great Expectations from a side project

EXPERIENCE
ShopKart Analytics (2023-2026): Built Airflow DAGs loading clickstream to S3 and Redshift. Owned the nightly sales mart.
""")
    _w("ats/interview_feedback/E1001_interview_feedback.txt", """
Candidate: E1001 | Role: Data Engineer II (JD-DE2 v3.2) | Date: 2026-11-04 | Panel: technical round 1, technical round 2, manager round
Recommendation: HIRE (L4)

Positives:
- Strong SQL; solved the window-function problem cleanly and explained query tuning trade-offs.
- Python is solid; wrote readable pandas transformations with tests.
- Hands-on Airflow experience, understands retries and idempotent tasks.

Areas of improvement:
- Kafka / event streaming: major gap, could not explain consumer groups or offsets.
- Data modelling: moderate — star schema basics only, needs work on slowly changing dimensions.
- Data quality: minor — knows the tools but has not designed DQ checks for production.
- Communication with business stakeholders needs improvement; answers were very technical.
""")
    _w("checkins/E1001_week1_notes.md", """
# Week-1 check-in — E1001 (Aarav Mehta)
author_role: line_manager (M2001) | buddy: E0877 | date: 2026-12-07 | jd_ref: JD-DE2 v3.2

Practical expectations observed in week 1 (not written in the JD):
- Every Monday 9am, hand off the ledger-load status to the Finance Reporting team on Teams before their close call.
- Take part in the on-call rotation (1 week in 4) and triage failing legacy Informatica nightly jobs.
- Legacy quirk: two SSIS packages still feed the GL reconciliation; they must be restarted from the jump box, not the scheduler.
- Informal expectation from the Finance Controller: a short weekly data-quality summary in plain language.
- Build the Kafka consumer for the new payments event stream (this one is in the JD).
""")
    _w("adhoc/KT_finance_ledger_feed.md", """
# KT document — Finance ledger feed (source: Confluence export, author: E0877, 2026-12-08)
The ledger feed lands at 02:00 IST from the core banking extract. Reconciliation against the general ledger runs in SSIS.
When the reconciliation fails, the on-call engineer checks the Informatica session log first, then reruns.
Monthly close: during the last 3 working days of each month, no schema changes are allowed on finance tables.
""")
    # ---------- CASE 2 (promotion)
    _csv("performance/appraisals.csv", [
        dict(employee_id="E1002", cycle="FY2024-H2", cycle_end="2024-09-30", rating=4.0, scale_max=5, reviewer_id="M2002",
             strengths="Strong system design; delivered payments retry service", development="Delegation; tends to take on critical work herself"),
        dict(employee_id="E1002", cycle="FY2025-H2", cycle_end="2025-09-30", rating=4.0, scale_max=5, reviewer_id="M2002",
             strengths="Led design review for ledger v2; mentors two juniors", development="Cross-team stakeholder management with product managers"),
        dict(employee_id="E1002", cycle="FY2026-H2", cycle_end="2026-09-30", rating=4.5, scale_max=5, reviewer_id="M2002",
             strengths="Exceeds on stakeholder management; handled the partner bank escalation", development="Estimation and delivery planning for multi-sprint epics"),
        # Future appraisal row — must never be used for a plan dated 2026-12 (leakage guard demo)
        dict(employee_id="E1002", cycle="FY2027-H1", cycle_end="2027-03-31", rating=4.5, scale_max=5, reviewer_id="M2002",
             strengths="(future record, loaded for backtest only)", development=""),
        dict(employee_id="E1003", cycle="FY2026-H2", cycle_end="2026-09-30", rating=3.5, scale_max=5, reviewer_id="M2003",
             strengths="Reliable on production incidents", development="Broaden exposure beyond the current platform"),
        dict(employee_id="E1004", cycle="FY2026-H2", cycle_end="2026-09-30", rating=7, scale_max=5, reviewer_id="M2002",
             strengths="", development=""),
    ])
    _json("performance/feedback_360.json", [
        {"employee_id": "E1002", "collected_on": "2026-11-28", "cycle": "FY2026-H2", "respondents": 7,
         "ratings": {"technical_leadership": 4.2, "system_design": 4.4, "delegation": 2.1, "mentoring": 3.6,
                     "stakeholder_management": 2.3, "hiring_interviewing": 2.0, "delivery_planning": 2.6, "conflict_resolution": 3.0, "stakeholder_communication": 3.4},
         "comments": ["Go-to person for architecture questions; design reviews are excellent.",
                      "Does everything herself under pressure — needs to delegate more to the team.",
                      "Cross-team communication with product managers is inconsistent; PMs escalate around her.",
                      "Has not yet been on a hiring interview panel.",
                      "Great mentor for juniors, very patient."]},
        {"employee_id": "E1003", "collected_on": "2026-11-20", "cycle": "FY2026-H2", "respondents": 4,
         "ratings": {"java": 4.3, "spring_boot": 4.0, "incident_management": 4.1}, "comments": ["Calm during incidents."]},
    ])
    _json("competency/project_history_E1002.json", {"employee_id": "E1002", "projects": [
        {"name": "Payments retry service", "role": "Lead developer", "end": "2024-06-30", "outcome": "on time"},
        {"name": "Ledger v2", "role": "Design owner", "end": "2025-08-31", "outcome": "2 sprints late"},
        {"name": "Partner bank API", "role": "Acting tech lead", "end": "2026-08-15", "outcome": "on time"}]})
    # ---------- CASE 3 (PoC shift)
    _csv("delivery/assignments.csv", [
        dict(assignment_id="ASG-3317", employee_id="E1003", type="poc", poc_id="POC-117", start="2026-12-14", end="2027-02-05",
             allocation_pct=60, demo_date="2027-02-05", poc_manager_id="M2004",
             current_stack="java;spring_boot;oracle_db", target_stack="python;fastapi;azure_fundamentals;azure_openai;rag;azure_ai_search;prompt_engineering;responsible_ai",
             recorded_at="2026-12-10"),
    ])
    _w("delivery/poc_briefs/POC-117.md", """
# PoC brief POC-117 — GenAI Claims Assistant (v1.0, owner M2004, 2026-12-10)
Goal: prove that a retrieval-augmented assistant can answer claims-handler questions from policy documents.
Target platform: Azure. Stack: Python + FastAPI service, Azure OpenAI (gpt-4o), Azure AI Search vector index for RAG grounding.
Team: 3 engineers at 60% allocation. Demo to the client steering committee on 2027-02-05.
Deliverables: working API, demo UI, short architecture note. Responsible AI: no PII in prompts.
""")
    _w("adhoc/POC-117_kickoff_transcript.txt", """
[Transcript — POC-117 kickoff, 2026-12-11, auto-transcribed, speakers anonymised]
PM: The client also wants the environment provisioned with Terraform so their platform team can reuse it.
Client architect: We will judge the demo on groundedness — please bring an evaluation report on hallucination rate.
PM: Rahul, you will own the retrieval layer and the eval harness. We might try Semantic Kernel for orchestration.
Engineer: Understood, I have not used Azure before, mostly Java and Oracle.
""")
    # ---------- CASE 4 (malformed)
    _w("ats/resumes/E1004_resume.txt", """
VIKRAM S | Aadhaar: 4821 7730 1956 | PAN: ABCPV1234K | DOB 14/02/2001 | vikram.s.personal@gmail.com | 9845012345
Submitted: 2026-11-28
Religion: (stated) | Marital status: single
Intern — Data Platform. Skills: python basic, sql familiar.
""")
    _w("ats/interview_feedback/E1004_interview_feedback.txt", """
Candidate: E1004 | Role: ??? | Date: 2026-11-30 | Recommendation: HIRE and NO HIRE
Positives:
Areas of improvement:
""")


# --------------------------------------------------------------------------- catalogue + rubrics
MODULES = [
    # id, title, skill, level, hours, prereqs, rubric template, rubric version, modality, tracks
    ("M-PY-201", "Python for Data Pipelines", "python", 3, 6, "", "RT-HANDS-ON", "2", "self-paced+lab", "onboarding"),
    ("M-SQL-301", "Advanced SQL & Window Functions", "sql", 4, 5, "", "RT-HANDS-ON", "2", "self-paced+lab", "onboarding"),
    ("M-DM-201", "Dimensional Data Modelling & SCDs", "data_modelling", 3, 8, "M-SQL-301", "RT-HANDS-ON", "2", "cohort", "onboarding"),
    ("M-AF-201", "Airflow Orchestration Patterns", "airflow", 3, 6, "M-PY-201", "RT-HANDS-ON", "2", "self-paced+lab", "onboarding"),
    ("M-SPK-201", "Spark Fundamentals", "spark", 2, 8, "M-PY-201", "RT-HANDS-ON", "2", "self-paced+lab", "onboarding"),
    ("M-SPK-301", "Spark Performance Tuning", "spark", 3, 6, "M-SPK-201", "RT-HANDS-ON", "2", "lab", "onboarding"),
    ("M-KF-101", "Event Streaming Concepts", "kafka", 2, 4, "", "RT-QUIZ", "1", "self-paced", "onboarding|poc_shift"),
    ("M-KF-201", "Kafka Producers & Consumers in Python", "kafka", 3, 8, "M-KF-101|M-PY-201", "RT-HANDS-ON", "2", "lab", "onboarding"),
    ("M-DQ-201", "Designing Production Data Quality Checks", "data_quality", 3, 5, "M-SQL-301", "RT-HANDS-ON", "2", "lab", "onboarding"),
    ("M-DBT-201", "dbt Core Modelling", "dbt", 3, 6, "M-DM-201", "RT-HANDS-ON", "2", "self-paced+lab", "onboarding"),
    ("M-LEG-101", "Legacy Informatica & SSIS Support Runbook", "informatica_legacy", 2, 4, "", "RT-HANDS-ON", "1", "shadowing", "onboarding"),
    ("M-SSIS-101", "SSIS Package Restart from Jump Box", "ssis_legacy", 2, 2, "", "RT-RUNBOOK", "1", "shadowing", "onboarding"),
    ("M-OPS-101", "On-call & Incident Triage Basics", "incident_management", 2, 3, "", "RT-RUNBOOK", "1", "shadowing", "onboarding|poc_shift"),
    ("M-FIN-101", "Finance Ledger & Reconciliation Primer", "finance_domain", 2, 4, "", "RT-QUIZ", "1", "self-paced", "onboarding"),
    ("M-COM-101", "Stakeholder Communication for Engineers", "stakeholder_communication", 2, 3, "", "RT-BEHAV", "1", "workshop", "onboarding|promotion"),
    ("M-COM-201", "Writing Data-Quality Summaries for Business Readers", "stakeholder_communication", 3, 3, "M-COM-101|M-DQ-201", "RT-BEHAV", "1", "workshop", "onboarding"),
    ("M-LD-201", "From Engineer to Tech Lead", "technical_leadership", 4, 6, "", "RT-BEHAV", "1", "cohort", "promotion"),
    ("M-LD-202", "Delegation & Work Breakdown", "delegation", 3, 4, "M-LD-201", "RT-BEHAV", "1", "cohort", "promotion"),
    ("M-LD-203", "Coaching & Mentoring Engineers", "mentoring", 3, 5, "M-LD-201", "RT-BEHAV", "1", "cohort", "promotion"),
    ("M-LD-301", "Cross-team Stakeholder Management", "stakeholder_management", 4, 6, "M-COM-101", "RT-BEHAV", "1", "cohort", "promotion"),
    ("M-LD-302", "Structured Hiring Interviews", "hiring_interviewing", 3, 4, "", "RT-SHADOW", "1", "shadowing", "promotion"),
    ("M-LD-303", "Delivery Planning & Estimation", "delivery_planning", 4, 5, "M-LD-202", "RT-HANDS-ON", "2", "cohort", "promotion"),
    ("M-AR-301", "Architecture Decision Records & Reviews", "system_design", 4, 6, "", "RT-HANDS-ON", "2", "self-paced+lab", "promotion"),
    ("M-LD-304", "Handling Conflict in Teams", "conflict_resolution", 3, 3, "M-LD-203", "RT-BEHAV", "1", "workshop", "promotion"),
    ("M-AZ-101", "Azure Fundamentals (AZ-900 aligned)", "azure_fundamentals", 2, 6, "", "RT-QUIZ", "1", "self-paced", "poc_shift"),
    ("M-PY-101", "Python for Java Developers", "python", 2, 5, "", "RT-HANDS-ON", "2", "self-paced+lab", "poc_shift"),
    ("M-API-201", "FastAPI Service Development", "fastapi", 3, 5, "M-PY-101", "RT-HANDS-ON", "2", "lab", "poc_shift"),
    ("M-GAI-101", "GenAI & LLM Concepts", "llm_concepts", 2, 3, "", "RT-QUIZ", "1", "self-paced", "poc_shift"),
    ("M-GAI-201", "Azure OpenAI Service Hands-on", "azure_openai", 3, 6, "M-AZ-101|M-GAI-101", "RT-HANDS-ON", "2", "lab", "poc_shift"),
    ("M-GAI-202", "Prompt Engineering Patterns", "prompt_engineering", 3, 4, "M-GAI-101", "RT-HANDS-ON", "2", "lab", "poc_shift"),
    ("M-SRCH-201", "Azure AI Search Vector Indexes", "azure_ai_search", 3, 4, "M-AZ-101", "RT-HANDS-ON", "2", "lab", "poc_shift"),
    ("M-RAG-301", "RAG Pipelines with Azure AI Search", "rag", 3, 8, "M-GAI-201|M-API-201|M-SRCH-201", "RT-DEMO", "1", "lab", "poc_shift"),
    ("M-IAC-201", "Terraform on Azure", "terraform", 3, 6, "M-AZ-101", "RT-HANDS-ON", "2", "lab", "poc_shift"),
    ("M-EVAL-301", "LLM Evaluation & Guardrails", "llm_evaluation", 3, 5, "M-RAG-301", "RT-DEMO", "1", "lab", "poc_shift"),
    ("M-RAI-101", "Responsible AI & Data Privacy Basics", "responsible_ai", 2, 2, "", "RT-QUIZ", "1", "self-paced", "poc_shift|onboarding"),
]


def catalogue():
    keys = ["module_id", "title", "skill", "level", "hours", "prerequisites", "rubric_template_id", "rubric_version",
            "modality", "tracks"]
    _csv("lms/modules.csv", [dict(zip(keys, m)) | {"catalogue_version": "2026.11"} for m in MODULES])
    _json("lms/rubric_templates.json", [
        {"template_id": "RT-HANDS-ON", "version": "2", "status": "active", "evaluation_type": "hands-on task",
         "task_template": "Build and walk through: {task}", "pass_threshold": 70,
         "criteria": [{"name": "Correctness", "weight": 0.4}, {"name": "Code quality & tests", "weight": 0.25},
                      {"name": "Operational readiness (logging, retries, idempotency)", "weight": 0.2},
                      {"name": "Explanation of trade-offs", "weight": 0.15}],
         "reviewer_role": "SME", "evidence": ["repository link", "recorded walkthrough"]},
        {"template_id": "RT-HANDS-ON", "version": "1", "status": "deprecated", "superseded_by": "2", "evaluation_type": "hands-on task",
         "task_template": "Complete lab: {task}", "pass_threshold": 60, "criteria": [{"name": "Completion", "weight": 1.0}],
         "reviewer_role": "SME", "evidence": ["screenshot"]},
        {"template_id": "RT-QUIZ", "version": "1", "status": "active", "evaluation_type": "knowledge check + applied question",
         "task_template": "Scenario quiz: {task}", "pass_threshold": 75,
         "criteria": [{"name": "Concept accuracy", "weight": 0.6}, {"name": "Applied scenario answer", "weight": 0.4}],
         "reviewer_role": "LMS auto-score + SME spot check", "evidence": ["quiz score"]},
        {"template_id": "RT-BEHAV", "version": "1", "status": "active", "evaluation_type": "observed behaviour on the job",
         "task_template": "Demonstrate on the job: {task}", "pass_threshold": 3.0, "scale": "1-4 behavioural anchors",
         "criteria": [{"name": "Observed behaviour (2 instances)", "weight": 0.5}, {"name": "Stakeholder / peer feedback", "weight": 0.3},
                      {"name": "Written reflection", "weight": 0.2}],
         "reviewer_role": "Manager", "evidence": ["two observed instances", "peer note", "reflection"]},
        {"template_id": "RT-RUNBOOK", "version": "1", "status": "active", "evaluation_type": "shadow then reverse-shadow",
         "task_template": "Reverse-shadow: {task}", "pass_threshold": 1, "scale": "pass/fail sign-off",
         "criteria": [{"name": "Follows runbook without prompting", "weight": 0.6}, {"name": "Correct escalation", "weight": 0.4}],
         "reviewer_role": "Buddy / on-call lead", "evidence": ["on-call log entry"]},
        {"template_id": "RT-SHADOW", "version": "1", "status": "active", "evaluation_type": "shadow + lead with feedback",
         "task_template": "Shadow 2 and lead 1: {task}", "pass_threshold": 3.0, "scale": "1-4",
         "criteria": [{"name": "Structured, bias-aware questioning", "weight": 0.5}, {"name": "Evidence-based write-up", "weight": 0.5}],
         "reviewer_role": "Hiring bar-raiser", "evidence": ["interview write-ups"]},
        {"template_id": "RT-DEMO", "version": "1", "status": "active", "evaluation_type": "PoC demo deliverable",
         "task_template": "Demo: {task}", "pass_threshold": 75,
         "criteria": [{"name": "Working end-to-end demo", "weight": 0.4}, {"name": "Grounding / evaluation evidence", "weight": 0.3},
                      {"name": "Architecture note", "weight": 0.15}, {"name": "Responsible-AI checks", "weight": 0.15}],
         "reviewer_role": "PoC manager + SME", "evidence": ["demo recording", "eval report"]},
    ])
    _json("lms/task_library.json", {
        "M-KF-201": "a Kafka consumer that reads the payments sandbox topic, commits offsets safely and writes to a Delta table",
        "M-DQ-201": "five production DQ checks for the ledger table, with alerting and a quarantine path",
        "M-DM-201": "a star schema for the finance close mart including one SCD-2 dimension",
        "M-COM-201": "a one-page weekly data-quality summary for the Finance Controller, reviewed by them",
        "M-COM-101": "a status handoff to a non-technical stakeholder, with their feedback captured",
        "M-LEG-101": "triage of one failed Informatica nightly session using the runbook",
        "M-SSIS-101": "restart of the GL reconciliation SSIS package from the jump box during a supervised window",
        "M-OPS-101": "handling of one on-call ticket end to end with the on-call lead observing",
        "M-FIN-101": "explaining a ledger-to-GL reconciliation break and its root cause",
        "M-LD-202": "a work-breakdown of the next epic with at least 60% of tasks delegated",
        "M-LD-203": "three coaching 1:1s with a junior engineer, with growth goals agreed",
        "M-LD-301": "running the quarterly roadmap alignment with two product managers",
        "M-LD-302": "two shadowed and one led structured interview",
        "M-LD-303": "a multi-sprint delivery plan with estimates and risk register, tracked for 2 sprints",
        "M-LD-304": "facilitating resolution of one real team disagreement",
        "M-LD-201": "leading the team's design review for one feature",
        "M-AR-301": "two ADRs for the partner-bank integration reviewed by the architecture board",
        "M-GAI-201": "calling Azure OpenAI from Python with retries, token limits and logging",
        "M-RAG-301": "a RAG endpoint over 50 claims-policy PDFs using Azure AI Search",
        "M-EVAL-301": "an evaluation report on groundedness and hallucination rate for 30 test questions",
        "M-IAC-201": "Terraform modules that provision the PoC resource group, AI Search and OpenAI deployment",
        "M-API-201": "a FastAPI service with /ask endpoint, input validation and OpenAPI docs",
        "M-SRCH-201": "a vector index with hybrid search over the sample policy corpus",
        "M-GAI-202": "a prompt pack with system prompt, few-shot examples and refusal behaviour",
        "M-PY-101": "porting one Java utility class to idiomatic, tested Python",
    })


# --------------------------------------------------------------------------- schedule & events
def schedules_and_events():
    rows = []
    monday = date(2026, 12, 14)
    base = {"E1001": (40, 6), "E1002": (40, 4), "E1003": (40, 12)}
    for emp, (contract, learn) in base.items():
        for wk in range(14):
            ws = monday + timedelta(weeks=wk)
            if emp == "E1003" and wk >= 5:      # missing calendar feed for E1003 after 2027-01-11
                continue
            rows.append(dict(employee_id=emp, week_start=ws.isoformat(), contracted_hours=contract,
                             meeting_hours=[12, 14, 9, 16][wk % 4], learning_hours_committed=learn,
                             source="calendar_sync", synced_at="2026-12-10T22:00:00",
                             focus_time_hours=[6, 4, 8, 5][wk % 4]))   # new column the vendor added -> schema drift (ING-002)
    _csv("calendar/calendar_availability.csv", rows)
    # A second team's export that dropped the committed-hours column -> schema contract violation (ING-001)
    _csv("calendar/calendar_availability_teamB.csv", [
        dict(employee_id="E1002", week_start="2026-12-14", contracted_hours=40, meeting_hours=11, source="calendar_sync_teamB",
             synced_at="2026-12-10T22:00:00")])
    _csv("delivery/delivery_events.csv", [
        dict(event_id="DE-01", scope="team:finance-data", employee_id="E1001", type="quarter_end_close", start="2026-12-28", end="2027-01-02", load_factor=0.5, recorded_at="2026-12-01"),
        dict(event_id="DE-02", scope="team:payments", employee_id="E1002", type="release", start="2027-01-11", end="2027-01-15", load_factor=0.5, recorded_at="2026-12-01"),
        dict(event_id="DE-03", scope="poc:POC-117", employee_id="E1003", type="poc_milestone_internal_review", start="2027-01-22", end="2027-01-22", load_factor=0.8, recorded_at="2026-12-10"),
    ])
    events = [
        {"event_id": "EV-9001", "type": "CAPACITY_CHANGE", "employee_id": "E1001", "announced_at": "2026-12-28",
         "reason": "release_crunch", "window_start": "2027-01-04", "window_end": "2027-01-17", "learning_hours_per_week": 1.5,
         "source": "jira_release_calendar", "note": "Payments release 27.1 crunch — study bandwidth drops from 6 to 1.5 h/week"},
        {"event_id": "EV-9002", "type": "LEAVE_APPROVED", "employee_id": "E1002", "announced_at": "2027-01-04",
         "reason": "approved_leave", "window_start": "2027-01-18", "window_end": "2027-01-29", "learning_hours_per_week": 0,
         "source": "hrms_leave", "note": "Two weeks approved leave"},
        {"event_id": "EV-9003", "type": "DEADLINE_SHIFT", "employee_id": "E1003", "announced_at": "2026-12-21",
         "reason": "poc_deadline_pulled_in", "new_deadline": "2027-01-27", "old_deadline": "2027-02-05",
         "source": "pmo_poc_tracker", "note": "Client steering committee moved demo forward by 7 working days"},
        {"event_id": "EV-9004", "type": "CAPACITY_CHANGE", "employee_id": "E1003", "announced_at": "2026-12-21",
         "reason": "client_travel", "window_start": "2027-01-04", "window_end": "2027-01-08", "learning_hours_per_week": 4,
         "source": "travel_desk", "note": "Client site visit for PoC discovery"},
        {"event_id": "EV-9001", "type": "CAPACITY_CHANGE", "employee_id": "E1001", "announced_at": "2026-12-28",
         "reason": "release_crunch", "window_start": "2027-01-04", "window_end": "2027-01-17", "learning_hours_per_week": 1.5,
         "source": "jira_release_calendar", "note": "DUPLICATE delivery (at-least-once broker) — must be ignored"},
        {"event_id": "EV-9005", "type": "CAPACITY_CHANGE", "announced_at": "2026-12-29", "reason": "shift_duty",
         "window_start": "2027-01-10", "window_end": "2027-01-03", "learning_hours_per_week": -3,
         "source": "unknown", "note": "MALFORMED: no employee_id, window ends before it starts, negative hours"},
    ]
    p = LANDING / "events" / "schedule_change_events.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")


# --------------------------------------------------------------------- SME labels & directory
def reference_data():
    _json("reference/org_directory.json", {
        "M2001": {"name": "Kavita Rao", "role": "Engineering Manager, Finance Data"},
        "M2002": {"name": "Arjun Menon", "role": "Director, Payments Engineering"},
        "M2003": {"name": "Deepa Krishnan", "role": "Engineering Manager, Claims Platform"},
        "M2004": {"name": "Farhan Ali", "role": "PoC Manager, Innovation Office"},
        "LD01": {"name": "Sneha Iyer", "role": "L&D Partner"}, "LD02": {"name": "Joseph Thomas", "role": "L&D Partner"},
        "S3001": {"name": "Imran Shaikh", "role": "SME", "skills": ["kafka", "spark", "python", "airflow"]},
        "S3002": {"name": "Meera Pillai", "role": "SME", "skills": ["data_modelling", "sql", "data_quality", "dbt"]},
        "S3003": {"name": "Ravi Shankar", "role": "SME", "skills": ["azure_openai", "rag", "llm_evaluation", "prompt_engineering", "azure_ai_search", "llm_concepts", "responsible_ai"]},
        "S3004": {"name": "Anita Desai", "role": "SME", "skills": ["terraform", "azure_fundamentals", "fastapi", "python"]},
        "S3005": {"name": "Gopal Rao", "role": "SME", "skills": ["informatica_legacy", "ssis_legacy", "incident_management", "finance_domain"]},
        "S3006": {"name": "Lakshmi Narayan", "role": "SME", "skills": ["system_design", "technical_leadership", "delivery_planning"]},
        "BR01": {"name": "Hiring Bar-raiser Pool", "role": "Bar-raiser", "skills": ["hiring_interviewing"]},
        "E0877": {"name": "Nikhil Joshi", "role": "Buddy / on-call lead"},
        "PC01": {"name": "Engineering Promotion Committee", "role": "Promotion Committee"},
    })
    # SME-labelled "expected" modules — used only to measure plan relevance (never as model input).
    _json("reference/sme_expected_modules.json", {
        "E1001": ["M-KF-101", "M-KF-201", "M-DM-201", "M-DQ-201", "M-COM-101", "M-COM-201", "M-LEG-101", "M-SSIS-101", "M-OPS-101", "M-FIN-101", "M-DBT-201"],
        "E1002": ["M-LD-202", "M-LD-301", "M-LD-302", "M-LD-303", "M-LD-304"],
        "E1003": ["M-PY-101", "M-AZ-101", "M-GAI-101", "M-GAI-201", "M-API-201", "M-SRCH-201", "M-RAG-301", "M-IAC-201", "M-EVAL-301", "M-RAI-101", "M-GAI-202"],
        "E1005": ["M-SQL-301", "M-AF-201", "M-DM-201", "M-DBT-201", "M-FIN-101", "M-OPS-101"],
    })


# ------------------------------------------------------------------- historical cohort (backtest)
def historical_cohort(n: int = 900, seed: int = 7):
    """Past plans with point-in-time features AND post-plan outcomes (which must never be features).

    Ground truth: completion within a capacity-adjusted window depends on ability, gap size and
    capacity/plan ratio. It does not depend on shift pattern or leave. The legacy 'calendar on-time' label is biased:
    rotational-shift staff and staff with approved leave were marked late more often by fixed calendar
    deadlines. The cohort also carries leaky columns (post_training_score, outcome) timestamped after
    the plan start.
    """
    rng = np.random.default_rng(seed)
    start = date(2023, 1, 2)
    rows = []
    for i in range(n):
        ps = start + timedelta(days=int(rng.integers(0, 1400)))
        track = rng.choice(["onboarding", "promotion", "poc_shift"], p=[0.45, 0.30, 0.25])
        shift = rng.choice(["day", "rotational"], p=[0.72, 0.28])
        ability = rng.normal(0, 1)
        gap = float(np.clip(rng.beta(2.2, 3.5) + (0.08 if track == "poc_shift" else 0), 0, 1))
        match = float(np.clip(1 - gap + rng.normal(0, 0.08), 0, 1))
        hours = float(np.clip(rng.normal(5.5, 2.0), 1, 12))
        plan_hours = float(np.clip(rng.normal(45, 15) + 30 * gap, 10, 110))
        rating = float(np.clip(np.round((3.2 + 0.45 * ability + rng.normal(0, 0.4)) * 2) / 2, 1, 5))
        leave_days = int(rng.choice([0, 0, 0, 2, 5, 10, 15]))
        load_ratio = plan_hours / (hours * 12)
        logit = 1.1 * ability - 2.2 * gap - 1.4 * (load_ratio - 0.7) + 0.6
        p_complete = 1 / (1 + np.exp(-logit))
        completed_adj = int(rng.random() < p_complete)
        cal = completed_adj
        if completed_adj and shift == "rotational" and rng.random() < 0.38:
            cal = 0
        if completed_adj and leave_days >= 5 and rng.random() < 0.45:
            cal = 0
        post_score = float(np.clip(58 + 9 * ability + 16 * completed_adj + rng.normal(0, 5), 0, 100))
        pre_lvl = float(np.clip(np.round(3.2 - 3 * gap + rng.normal(0, 0.4)), 0, 5))
        lift = (1.1 if completed_adj else 0.3) + rng.normal(0, 0.3)
        rows.append(dict(
            plan_id=f"HP-{i:04d}", employee_id=f"H{i:04d}", track=track, plan_start=ps.isoformat(),
            feature_ts=ps.isoformat(), total_weighted_gap=round(gap, 4), jd_match_score=round(match, 4),
            weekly_learning_hours=round(hours, 2), plan_hours=round(plan_hours, 1), prior_rating_mean=rating,
            shift_pattern=shift, approved_leave_days=leave_days,
            completed_calendar_on_time=cal, completed_within_capacity_window=completed_adj,
            label_ts=(ps + timedelta(days=90)).isoformat(),
            post_training_score=round(post_score, 1), post_training_score_ts=(ps + timedelta(days=95)).isoformat(),
            outcome=("promoted" if track == "promotion" and completed_adj and rng.random() < 0.6 else
                     "poc_success" if track == "poc_shift" and completed_adj and rng.random() < 0.7 else "n/a"),
            outcome_ts=(ps + timedelta(days=150)).isoformat(),
            pre_skill_level=pre_lvl, post_skill_level=float(np.clip(pre_lvl + lift, 0, 5)),
        ))
    _csv("history/historical_cohort.csv", rows)

    # A "recent" batch (Q4-2026) with a shifted distribution: many more GenAI PoCs, bigger gaps,
    # more schedule slippage — used by the drift monitor.
    rec = []
    for i in range(220):
        ps = date(2026, 10, 1) + timedelta(days=int(rng.integers(0, 70)))
        gap = float(np.clip(rng.beta(3.2, 2.6), 0, 1))
        rec.append(dict(plan_id=f"RP-{i:04d}", plan_start=ps.isoformat(),
                        track=rng.choice(["onboarding", "promotion", "poc_shift"], p=[0.30, 0.20, 0.50]),
                        total_weighted_gap=round(gap, 4), jd_match_score=round(float(np.clip(1 - gap + rng.normal(0, 0.08), 0, 1)), 4),
                        weekly_learning_hours=round(float(np.clip(rng.normal(4.2, 1.8), 1, 12)), 2),
                        plan_hours=round(float(np.clip(rng.normal(58, 16), 10, 120)), 1),
                        prior_rating_mean=float(np.clip(np.round(rng.normal(3.3, 0.5) * 2) / 2, 1, 5)),
                        reschedules=int(rng.poisson(1.7))))
    _csv("history/recent_plans_2026Q4.csv", rec)


def arrive_e1005():
    """On-demand scenario: a second new hire's records land AFTER the batch run (Week-1 check-in filed 14 Dec)."""
    import csv as _csv_mod
    emp_path = LANDING / "hrms" / "employees.csv"
    with open(emp_path, newline="", encoding="utf-8") as f:
        rows = list(_csv_mod.DictReader(f))
    if not any(r["employee_id"] == "E1005" for r in rows):
        rows.append(dict(employee_id="E1005", display_name="Sana Qureshi", track="onboarding", current_role="Data Engineer II",
                         current_jd_id="JD-DE2", current_jd_version="3.2", target_jd_id="", target_jd_version="", grade="L4",
                         join_date="2026-12-07", tenure_months=0, manager_id="M2001", lnd_partner_id="LD01", location="Pune",
                         shift_pattern="day", employment_type="FTE", plan_as_of="2026-12-14",
                         email="sana.qureshi@northwind-fin.example", phone="+91 98111 22334"))
        _csv("hrms/employees.csv", rows)
    _w("ats/resumes/E1005_resume.txt", """
SANA QURESHI | Pune | sana.qureshi@northwind-fin.example | +91 98111 22334
Submitted: 2026-10-28 | Data Engineer — 4 years, streaming platforms

SKILLS
- Kafka — advanced; built exactly-once consumers for a payments switch, 4 years
- Python — proficient, production services
- Spark — proficient, structured streaming jobs in production
- SQL — working knowledge; basic joins, limited window functions
- Data quality — hands-on, built DQ checks with Great Expectations in production
- Airflow — no hands-on use; our team used cron and Jenkins
- Data modelling — familiar with star schemas from coursework
""")
    _w("ats/interview_feedback/E1005_interview_feedback.txt", """
Candidate: E1005 | Role: Data Engineer II (JD-DE2 v3.2) | Date: 2026-11-10 | Panel: technical round 1, technical round 2, manager round
Recommendation: HIRE (L4)

Positives:
- Strong Kafka; explained consumer groups, rebalancing and exactly-once trade-offs in depth.
- Solid Spark structured streaming experience.
- Good communication; explained a past incident clearly to a non-technical interviewer.

Areas of improvement:
- SQL: moderate gap, struggled with window functions under time pressure.
- Airflow / DAG scheduling: major gap, has never built a DAG.
- Data modelling: needs work on dimensional design for finance marts.
""")
    _w("checkins/E1005_week1_notes.md", """
# Week-1 check-in — E1005 (Sana Qureshi)
author_role: line_manager (M2001) | buddy: E0877 | date: 2026-12-14 | jd_ref: JD-DE2 v3.2

Practical expectations observed in week 1 (not written in the JD):
- New finance models must be built in the shared dbt project, following the team's dbt conventions.
- Owns the month-end close checklist for the ledger mart and signs it off with the Finance Controller.
- Joins the on-call rotation from February for the payments streaming jobs.
""")
    cal = LANDING / "calendar" / "calendar_availability.csv"
    with open(cal, newline="", encoding="utf-8") as f:
        crow = list(_csv_mod.DictReader(f))
    if not any(r["employee_id"] == "E1005" for r in crow):
        monday = date(2026, 12, 14)
        for wk in range(14):
            crow.append(dict(employee_id="E1005", week_start=(monday + timedelta(weeks=wk)).isoformat(), contracted_hours=40,
                             meeting_hours=[10, 12, 9, 11][wk % 4], learning_hours_committed=5, source="calendar_sync",
                             synced_at="2026-12-10T22:00:00", focus_time_hours=[5, 4, 6, 5][wk % 4]))
        _csv("calendar/calendar_availability.csv", crow)
    LOGGER.log(STAGE, "on_demand_records_arrived", employee="E1005", files=5)
    return {"employee": "E1005"}


def main():
    if LANDING.exists():
        shutil.rmtree(LANDING)
    hrms(); jds(); case_documents(); catalogue(); schedules_and_events(); reference_data(); historical_cohort()
    n = sum(1 for p in LANDING.rglob("*") if p.is_file())
    LOGGER.log(STAGE, "synthetic_dataset_written", files=n, path=str(LANDING.relative_to(LANDING.parents[1])))
    return {"files": n}


if __name__ == "__main__":
    main()
