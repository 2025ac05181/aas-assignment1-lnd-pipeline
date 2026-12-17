# Individual Contribution – Assignment I

**Name:** Choudhury Suprateek Nanda  
**BITS ID:** 2025ac05108  
**Group:** 45  
**Course:** Architecting AI Systems  
**Assigned Responsibility:** Data Ingestion and Multi-Layer Storage Architecture

## 1. Contribution Scope

My assigned responsibility covers the data ingestion pipeline and multi-layer storage architecture for the AI-enabled Learning and Development system. This includes source ingestion, schema 
validation, Bronze and Silver storage, document parsing, analytical storage, document indexing and operational storage.

## 2. Files Contributed

| File | Responsibility |
|---|---|
| `pipeline/s1_ingestion/ingest.py` | Source ingestion, retries, duplicate detection and Bronze storage |
| `pipeline/s3_storage/silver.py` | Cleansed and structured Silver-layer data |
| `pipeline/s3_storage/parsers.py` | Parsing structured, semi-structured and unstructured documents |
| `pipeline/s3_storage/warehouse.py` | DuckDB analytical warehouse |
| `pipeline/s3_storage/vector_store.py` | TF-IDF document indexing and similarity matching |
| `pipeline/s3_storage/oltp.py` | SQLite operational storage |
| `pipeline/common.py` | Shared utility functions |
| `config/pipeline.yaml` | Data source and pipeline configuration |
| `config/schema_contracts.yaml` | Source schema definitions and validation contracts |

## 3. Technical Highlights

- Content-addressed Bronze storage using SHA-256 fingerprints.
- Idempotent ingestion and retry mechanisms for transient failures.
- Schema validation and detection of schema drift.
- Multi-layer storage using Parquet, DuckDB and SQLite.
- Document similarity matching using TF-IDF and cosine similarity.
- Source-level metadata and data lineage for auditability and reproducibility.

## 4. Assigned Report and Demonstration Responsibilities

- Section 2: Architecture and data flow.
- Appendix B: Data sources and event dates.
- Architecture overview and batch ingestion demonstration.

## 5. GitHub Contribution Evidence

**Original commit:** `d11b3a1`

**Commit message:** Add data ingestion and multi-layer storage components

**Commit link:** https://github.com/2025ac05181/aas-assignment1-lnd-pipeline/commit/d11b3a1

The original commit contains all nine files associated with my allocated ingestion and storage responsibilities. The commit was created using a local Git email address before my GitHub email 
configuration was corrected.

## 6. Peer Review

**Assigned peer reviewer:** Kondla Uday Kumar (2025ac05054)

Peer review comments, testing results and subsequent improvements will be documented as completed.
