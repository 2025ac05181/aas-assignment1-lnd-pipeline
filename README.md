# AI-Enabled L&D Competency, Onboarding & Career Progression — Data & Feature Pipeline (prototype)

Architecting AI Systems — Assignment I. Runs fully offline on a laptop (Python 3.10+, no cloud accounts).

## Quick start
```bash
pip install -r requirements.txt
python run_demo.py              # full scripted walkthrough (~15 s), writes outputs/demo/*.txt
python run_demo.py --pause      # same, pausing between sections for a live demonstration
python -m pytest -q             # 27 acceptance tests (re-runs the whole flow from scratch)
```

Individual commands (`python run_pipeline.py -h`):
```bash
python run_pipeline.py reset
python run_pipeline.py generate-data                       # synthetic dataset -> data/landing
python run_pipeline.py simulate-arrival                    # a second new hire's records land after the batch (E1005)
python run_pipeline.py run --mode batch                    # DAG: ingest -> gates -> warehouse -> features -> model -> plans -> versions -> drift -> metrics
python run_pipeline.py run --mode on-demand --employee E1001
python run_pipeline.py approve --plan PLN-E1001 --actor M2001 --role Manager    # human-in-the-loop
python run_pipeline.py listen                              # event-driven schedule recalculation
python run_pipeline.py lineage --plan PLN-E1001 --version 2
python run_pipeline.py rollback --plan PLN-E1001 --to 1
python run_pipeline.py access-demo                         # RBAC allow / deny scenarios
```

## Layout (organised by pipeline stage)
| Folder | Stage |
|---|---|
| `pipeline/s0_synthetic_data/` | Synthetic dataset: Case 1 new hire, Case 2 promotion, Case 3 PoC shift, Case 4 malformed + catalogue, schedules, events, historical cohort |
| `pipeline/s1_ingestion/` | Connectors -> immutable Bronze with envelopes, retries/backoff, SHA-256 idempotency, CSV schema contracts, audit log |
| `pipeline/s2_quality_gates/` | Gate rules (schema, refs, logic, conflicts, schedule coverage), PII detection/masking, RBAC + audit |
| `pipeline/s3_storage/` | Parsers (resumes, interview notes, Week-1 notes, transcripts), Silver build + quarantine, DuckDB OLAP, TF-IDF vector store, SQLite OLTP |
| `pipeline/s4_feature_store/` | Shared transforms, registry lint, offline (DuckDB) + online (SQLite) stores, skew check, leakage/fairness backtest + ramp-risk model |
| `pipeline/s5_plan_engine/` | Planner (gap -> modules -> prerequisite order -> rubrics), capacity scheduler, event listener |
| `pipeline/s6_ops/` | DAG orchestrator, versioning/lineage/rollback, drift monitor, metrics |
| `config/` | Versioned config: pipeline, schema contracts, taxonomy, quality rules, scoring rules, feature registry, RBAC/DPDP policy |
| `prompts/` | Versioned evaluation-task prompt template |
| `tests/` | Acceptance tests mapped to the assignment requirements |

Generated at run time: `data/landing/` (sources), `lakehouse/` (bronze, silver, quarantine, warehouse.duckdb, vector_store, oltp.sqlite, feature_store, models), `outputs/` (plans, timeline diffs, reports), `logs/` (structured JSONL stage logs + audit trail), `versions/` (data manifests, run lineage).

All people, companies and documents are fictitious.
