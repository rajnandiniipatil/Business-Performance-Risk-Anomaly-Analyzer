import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from src import (anomaly, data_quality, forecasting, indicators, ml_tuning,
                 sql_layer, stats_analysis, utils)

DATA = Path(__file__).resolve().parents[1] / "data" / "sample_sector_data.csv"


@pytest.fixture(scope="module")
def frames():
    raw = utils.load_data(DATA)
    clean = utils.clean_data(raw)
    ind = indicators.build_indicators(clean)
    df, summ = anomaly.detect_anomalies(ind)
    return raw, clean, df, summ


def test_quality_finds_injected_issues(frames):
    q = data_quality.profile_quality(frames[0])
    assert q["duplicates"] >= 8
    assert q["missing"]["missing"].sum() > 0


def test_cleaning_removes_gaps(frames):
    assert frames[1].isna().sum().sum() == 0


def test_risk_index_range(frames):
    r = frames[2]["risk_index"].dropna()
    assert r.min() >= 0 and r.max() <= 100


def test_anomalies_detected(frames):
    assert frames[3]["consensus_2plus"] > 0


def test_stats_functions(frames):
    df = frames[2]
    assert "p_value" in stats_analysis.anova_across_sectors(df, "revenue")
    assert stats_analysis.regression_diagnostics(df)["r2"] > 0


def test_forecast(frames):
    s = forecasting.prepare_series(frames[2], "Retail")
    out = forecasting.run_forecast(s)
    assert len(out["future"]) == 12 and out["best_mape"] < 50


def test_ml_small_run(frames):
    out = ml_tuning.run_tuning(frames[2], n_trials=3, seeds=(0, 1))
    assert len(out["runs"]) == 2


# ---------------- SQL security
@pytest.mark.parametrize("bad", [
    "DROP TABLE business_data", "DELETE FROM business_data",
    "SELECT 1; DROP TABLE business_data", "UPDATE business_data SET revenue=0",
    "SELECT * FROM read_csv('/etc/passwd')", "COPY business_data TO 'x.csv'",
    "ATTACH 'x.db'", "PRAGMA database_list", "",
])
def test_validator_blocks(bad):
    with pytest.raises(sql_layer.UnsafeSQLError):
        sql_layer.validate_sql(bad)


def test_validator_allows_select_and_with():
    sql_layer.validate_sql("SELECT sector, AVG(revenue) FROM business_data GROUP BY sector;")
    sql_layer.validate_sql("WITH a AS (SELECT 1 x) SELECT * FROM a")


def test_engine_readonly_and_fallback(frames):
    eng = sql_layer.SecureSQLEngine(frames[2])
    out = sql_layer.answer_question(eng, "average revenue per sector")
    assert len(out["result"]) == 4 and "Rule-based" in out["source"]
    # a malicious "LLM" must be rejected and fall back to rules
    evil = lambda prompt: "DROP TABLE business_data"
    out2 = sql_layer.answer_question(eng, "default rate", evil)
    assert "Rule-based" in out2["source"] and out2["note"]
    with pytest.raises(Exception):
        eng.con.execute("DROP TABLE business_data")   # DB itself is read-only
    eng.close()
