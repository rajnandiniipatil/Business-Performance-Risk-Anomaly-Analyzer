"""Central configuration for the Business Performance Risk & Anomaly Analyzer."""

REQUIRED_COLUMNS = [
    "date", "sector", "revenue", "cost",
    "credit_growth_pct", "inflation_pct", "default_rate_pct",
]
NUMERIC_COLUMNS = [c for c in REQUIRED_COLUMNS if c not in ("date", "sector")]

TABLE_NAME = "business_data"
MIN_GROUP_SIZE = 30          # minimum rows per sector for reliable statistics
HIGH_RISK_QUANTILE = 0.75    # default rate above this quantile => high_risk = 1

# Weights of the composite risk index (normalised to sum to 1 at runtime)
RISK_WEIGHTS = {
    "volatility": 0.30,
    "growth": 0.25,
    "ma_deviation": 0.20,
    "default_rate": 0.25,
}

ML_FEATURES = [
    "revenue_growth", "volatility", "ma_deviation",
    "margin_pct", "credit_growth_pct", "inflation_pct",
]
