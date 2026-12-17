"""Generate a SYNTHETIC monthly sector dataset (2015-2025) with injected issues.

It contains seasonality, a COVID-style shock, injected anomalies, missing values
and duplicate rows so every module of the app has something to find.
Replace it with real data (e.g. RBI / data.gov.in) before showing it to recruiters.
"""
from pathlib import Path
import numpy as np
import pandas as pd


def generate(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", "2025-12-01", freq="MS")
    n = len(dates)
    t = np.arange(n)
    inflation = 5 + 1.5 * np.sin(t / 18) + rng.normal(0, 0.4, n)
    credit = 9 + 2 * np.sin(t / 24 + 1) + rng.normal(0, 0.8, n)

    sectors = {  # base revenue, monthly trend, seasonal amplitude, noise, risk offset
        "Manufacturing": (1000, 0.004, 0.10, 0.04, 0.0),
        "Retail":        (800, 0.005, 0.18, 0.05, 0.3),
        "Agriculture":   (600, 0.002, 0.25, 0.07, 0.8),
        "Services":      (1200, 0.006, 0.06, 0.03, -0.4),
    }
    frames = []
    for i, (name, (base, trend, amp, noise, roff)) in enumerate(sectors.items()):
        seasonal = 1 + amp * np.sin(2 * np.pi * (t % 12) / 12 + i)
        revenue = base * (1 + trend) ** t * seasonal * (1 + rng.normal(0, noise, n))
        covid = (dates >= "2020-04-01") & (dates <= "2020-06-01")
        revenue[covid] *= 0.7
        idx = rng.choice(n, 4, replace=False)                  # injected anomalies
        revenue[idx] *= rng.choice([1.6, 0.5], 4)
        cost = revenue * (0.72 + rng.normal(0, 0.03, n))
        margin = (1 - cost / revenue) * 100
        default = (2.0 + roff + 0.45 * (inflation - 5) - 0.10 * (credit - 9)
                   - 0.12 * (margin - 28) + rng.normal(0, 0.3, n))
        frames.append(pd.DataFrame({
            "date": dates, "sector": name,
            "revenue": revenue.round(1), "cost": cost.round(1),
            "credit_growth_pct": credit.round(2), "inflation_pct": inflation.round(2),
            "default_rate_pct": np.clip(default, 0.2, 15).round(2),
        }))
    df = pd.concat(frames, ignore_index=True)

    for col in ["revenue", "inflation_pct", "credit_growth_pct"]:     # missing values
        df.loc[rng.choice(len(df), int(0.015 * len(df)), replace=False), col] = np.nan
    df = pd.concat([df, df.sample(8, random_state=seed)], ignore_index=True)  # duplicates
    return df


if __name__ == "__main__":
    out = Path(__file__).parent / "data" / "sample_sector_data.csv"
    out.parent.mkdir(exist_ok=True)
    generate().to_csv(out, index=False)
    print(f"Saved {out}")
