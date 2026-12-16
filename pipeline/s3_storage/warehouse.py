"""Analytical warehouse (OLAP) on DuckDB: Silver tables loaded as columnar tables + analytic views.

Restricted tables (identity, raw masked documents) are deliberately NOT loaded: the warehouse is the
de-identified analytics layer used by L&D analysts, monitoring and the offline feature store.
"""
from __future__ import annotations

import duckdb

from pipeline.common import LOGGER, SILVER, WAREHOUSE_DB

STAGE = "s3_warehouse"
EXCLUDED = {"identity", "documents"}

VIEWS = {
    "v_dq_summary": """SELECT record_type, verdict, count(*) AS n FROM quality_results GROUP BY 1,2 ORDER BY 1,2""",
    "v_unsaid_deltas": """SELECT employee_id, origin, item, skills, similarity, corroborated_by, doc_id, line_no, author_role
                          FROM expectations WHERE status = 'unsaid_delta'""",
    "v_cohort_outcomes_by_shift": """SELECT shift_pattern, count(*) n,
                          avg(CAST(completed_calendar_on_time AS DOUBLE)) calendar_on_time_rate,
                          avg(CAST(completed_within_capacity_window AS DOUBLE)) capacity_adjusted_rate
                          FROM historical_cohort GROUP BY 1""",
    "v_skill_lift": """SELECT track, avg(CAST(post_skill_level AS DOUBLE) - CAST(pre_skill_level AS DOUBLE)) avg_lift,
                          avg(CASE WHEN completed_within_capacity_window='1' THEN CAST(post_skill_level AS DOUBLE)-CAST(pre_skill_level AS DOUBLE) END) lift_if_completed
                          FROM historical_cohort GROUP BY 1 ORDER BY 1""",
}


def connect(read_only: bool = False):
    return duckdb.connect(str(WAREHOUSE_DB), read_only=read_only)


def load_warehouse() -> dict:
    con = connect()
    loaded = {}
    for p in sorted(SILVER.glob("*.parquet")):
        if p.stem in EXCLUDED:
            continue
        con.execute(f"CREATE OR REPLACE TABLE {p.stem} AS SELECT * FROM read_parquet('{p.as_posix()}')")
        loaded[p.stem] = con.execute(f"SELECT count(*) FROM {p.stem}").fetchone()[0]
    for name, sql in VIEWS.items():
        con.execute(f"CREATE OR REPLACE VIEW {name} AS {sql}")
    con.close()
    LOGGER.log(STAGE, "warehouse_loaded", tables=len(loaded), views=len(VIEWS), engine="duckdb")
    return loaded


def query(sql: str, params=None):
    con = connect(read_only=True)
    try:
        return con.execute(sql, params or []).df()
    finally:
        con.close()


if __name__ == "__main__":
    load_warehouse()
    print(query("SELECT * FROM v_dq_summary"))
    print(query("SELECT * FROM v_cohort_outcomes_by_shift"))
