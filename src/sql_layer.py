"""Secure, read-only SQL execution over DuckDB with a rule-based fallback.

Defence in depth:
  1. Static validation  - single SELECT/WITH statement, forbidden keywords blocked.
  2. Read-only database - data is copied to a DuckDB file that is re-opened with read_only=True.
  3. External access disabled - no file / network reads from SQL.
  4. Row cap - results are limited.
If the LLM is unavailable or its SQL is rejected, keyword-based SQL templates are used.
"""
import re
import shutil
import tempfile
from pathlib import Path

import duckdb
import pandas as pd

from .config import TABLE_NAME

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|copy|export|import|"
    r"pragma|install|load|call|set|reset|truncate|merge|vacuum|checkpoint|"
    r"read_csv|read_csv_auto|read_parquet|read_json|read_text|read_blob|glob|"
    r"httpfs|http|parquet_scan|sniff_csv)\b", re.IGNORECASE)


class UnsafeSQLError(ValueError):
    """Raised when a query fails validation."""


def validate_sql(sql: str) -> str:
    if not sql or not sql.strip():
        raise UnsafeSQLError("Empty query.")
    s = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)       # block comments
    s = re.sub(r"--[^\n]*", " ", s).strip()              # line comments
    s = s.rstrip(";").strip()
    if ";" in s:
        raise UnsafeSQLError("Only a single statement is allowed.")
    if not re.match(r"^(select|with)\b", s, re.IGNORECASE):
        raise UnsafeSQLError("Only SELECT queries are allowed.")
    bad = FORBIDDEN.search(s)
    if bad:
        raise UnsafeSQLError(f"Forbidden keyword detected: '{bad.group(0)}'.")
    return s


def extract_sql(text: str) -> str:
    """Pull SQL out of an LLM reply (handles ```sql fences)."""
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.S | re.I)
    return (m.group(1) if m else text).strip()


class SecureSQLEngine:
    def __init__(self, df: pd.DataFrame, max_rows: int = 1000):
        self.max_rows = max_rows
        self._tmp = Path(tempfile.mkdtemp(prefix="sqlengine_"))
        db_path = str(self._tmp / "data.duckdb")
        data = df.copy()
        for c in data.select_dtypes(include=["category"]).columns:
            data[c] = data[c].astype(str)
        writer = duckdb.connect(db_path)
        writer.register("src_df", data)
        writer.execute(f"CREATE TABLE {TABLE_NAME} AS SELECT * FROM src_df")
        writer.close()
        self.con = duckdb.connect(db_path, read_only=True)
        try:
            self.con.execute("SET enable_external_access=false")
        except Exception:
            pass  # older DuckDB versions: validation + read-only still protect us

    def schema_text(self) -> str:
        info = self.con.execute(f"DESCRIBE {TABLE_NAME}").fetchall()
        cols = ", ".join(f"{r[0]} ({r[1]})" for r in info)
        return f"Table {TABLE_NAME}: {cols}"

    def run(self, sql: str):
        clean = validate_sql(sql)
        out = self.con.execute(
            f"SELECT * FROM ({clean}) AS q LIMIT {self.max_rows}").df()
        return clean, out

    def close(self):
        try:
            self.con.close()
        finally:
            shutil.rmtree(self._tmp, ignore_errors=True)


T = TABLE_NAME
TEMPLATES = [
    (("average revenue", "avg revenue", "mean revenue"), "Average revenue by sector",
     f"SELECT sector, ROUND(AVG(revenue),1) AS avg_revenue FROM {T} GROUP BY sector ORDER BY avg_revenue DESC"),
    (("anomal", "outlier", "unusual"), "Rows flagged by 2+ anomaly methods",
     f"SELECT date, sector, revenue, anomaly_votes FROM {T} WHERE anomaly_votes >= 2 ORDER BY anomaly_votes DESC, date"),
    (("highest risk", "riskiest", "top risk", "risk index"), "Top 10 highest risk-index rows",
     f"SELECT date, sector, ROUND(risk_index,1) AS risk_index, risk_band FROM {T} WHERE risk_index IS NOT NULL ORDER BY risk_index DESC LIMIT 10"),
    (("default",), "Average default rate by sector",
     f"SELECT sector, ROUND(AVG(default_rate_pct),2) AS avg_default_rate_pct FROM {T} GROUP BY sector ORDER BY 2 DESC"),
    (("inflation", "correlat"), "Correlation between inflation and default rate by sector",
     f"SELECT sector, ROUND(corr(inflation_pct, default_rate_pct),3) AS corr_inflation_default FROM {T} GROUP BY sector"),
    (("trend", "yearly", "year", "annual"), "Yearly revenue by sector",
     f"SELECT EXTRACT(year FROM date) AS year, sector, ROUND(SUM(revenue),0) AS total_revenue FROM {T} GROUP BY 1,2 ORDER BY 2,1"),
    (("margin", "profit"), "Average margin by sector",
     f"SELECT sector, ROUND(AVG(margin_pct),2) AS avg_margin_pct FROM {T} GROUP BY sector ORDER BY 2 DESC"),
]
DEFAULT_TEMPLATE = ("Dataset overview by sector",
    f"SELECT sector, COUNT(*) AS rows, MIN(date) AS first_date, MAX(date) AS last_date, ROUND(AVG(revenue),1) AS avg_revenue FROM {T} GROUP BY sector")


def rule_based_sql(question: str):
    q = question.lower()
    for keys, title, sql in TEMPLATES:
        if any(k in q for k in keys):
            return title, sql
    return DEFAULT_TEMPLATE


def build_sql_prompt(question: str, schema: str) -> str:
    return (
        "You write DuckDB SQL. Return ONE read-only SELECT query and nothing else.\n"
        "Rules: only SELECT/WITH; no semicolon chains; no DDL/DML; no file functions.\n"
        f"{schema}\n"
        "Notes: risk_index is 0-100 (higher = riskier); anomaly_votes counts how many of 3 "
        "detectors flagged the row; high_risk is 0/1.\n"
        f"Question: {question}\nSQL:"
    )


def answer_question(engine: SecureSQLEngine, question: str, llm_fn=None) -> dict:
    note = ""
    if llm_fn is not None:
        try:
            raw = llm_fn(build_sql_prompt(question, engine.schema_text()))
            sql, result = engine.run(extract_sql(raw))
            return {"source": "LLM-generated (validated, read-only)", "sql": sql,
                    "result": result, "note": note}
        except Exception as exc:
            note = f"LLM path rejected or failed ({type(exc).__name__}: {exc}). Used rule-based fallback."
    title, sql = rule_based_sql(question)
    sql, result = engine.run(sql)
    return {"source": f"Rule-based template: {title}", "sql": sql,
            "result": result, "note": note}
