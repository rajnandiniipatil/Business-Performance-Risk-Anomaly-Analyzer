"""Analytical indicators and the composite risk index."""
import pandas as pd
from .config import RISK_WEIGHTS, HIGH_RISK_QUANTILE


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def build_indicators(df: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    """Add growth, volatility, MA-deviation, margin, composite risk index and label."""
    w = dict(weights or RISK_WEIGHTS)
    total = sum(w.values())
    w = {k: v / total for k, v in w.items()}

    parts = []
    for _, g in df.sort_values("date").groupby("sector"):
        g = g.copy()
        g["revenue_growth"] = g["revenue"].pct_change() * 100          # MoM %
        g["volatility"] = g["revenue_growth"].rolling(6).std()          # 6-month std of growth
        g["ma_deviation"] = (g["revenue"] / g["revenue"].rolling(12).mean() - 1) * 100
        g["margin_pct"] = (g["revenue"] - g["cost"]) / g["revenue"] * 100
        parts.append(g)
    res = pd.concat(parts)

    comp = (
        w["volatility"] * _z(res["volatility"])
        + w["growth"] * _z(-res["revenue_growth"])
        + w["ma_deviation"] * _z(-res["ma_deviation"])
        + w["default_rate"] * _z(res["default_rate_pct"])
    )
    valid = comp.dropna()
    res["risk_index"] = (comp - valid.min()) / (valid.max() - valid.min()) * 100
    res["risk_band"] = pd.cut(
        res["risk_index"], [-0.1, 33, 66, 100.1], labels=["Low", "Medium", "High"]
    ).astype("object")
    res["high_risk"] = (
        res["default_rate_pct"] > res["default_rate_pct"].quantile(HIGH_RISK_QUANTILE)
    ).astype(int)
    return res.sort_values(["sector", "date"]).reset_index(drop=True)
