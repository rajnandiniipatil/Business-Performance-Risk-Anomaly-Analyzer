"""Data-quality profiling using DuckDB + Pandas."""
import duckdb
import pandas as pd
from .config import NUMERIC_COLUMNS, MIN_GROUP_SIZE


def profile_quality(df: pd.DataFrame) -> dict:
    """Check missing values, duplicates, outliers, sample size and consistency."""
    con = duckdb.connect()
    con.register("t", df)
    n_rows = con.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    n_distinct = con.execute("SELECT COUNT(*) FROM (SELECT DISTINCT * FROM t)").fetchone()[0]
    duplicates = int(n_rows - n_distinct)

    missing = pd.DataFrame({
        "column": df.columns,
        "missing": df.isna().sum().values,
        "missing_pct": (df.isna().mean().values * 100).round(2),
    })

    outlier_rows = []
    for c in NUMERIC_COLUMNS:
        s = df[c].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        outlier_rows.append({"column": c, "iqr_outliers": n_out,
                             "outlier_pct": round(100 * n_out / max(len(s), 1), 2)})
    outliers = pd.DataFrame(outlier_rows)

    group_sizes = (
        df.dropna(subset=["sector"]).groupby("sector").size()
        .reset_index(name="rows")
    )
    group_sizes["adequate_sample"] = group_sizes["rows"] >= MIN_GROUP_SIZE

    consistency = {
        "negative_revenue": int((df["revenue"] < 0).sum()),
        "revenue_below_cost": int((df["revenue"] < df["cost"]).sum()),
        "default_rate_out_of_range": int(
            ((df["default_rate_pct"] < 0) | (df["default_rate_pct"] > 100)).sum()
        ),
        "invalid_dates": int(df["date"].isna().sum()),
    }

    warnings = []
    if duplicates:
        warnings.append(f"{duplicates} duplicate rows found (removed during cleaning).")
    for _, r in missing[missing.missing > 0].iterrows():
        warnings.append(f"Column '{r['column']}' has {r['missing']} missing values "
                        f"({r['missing_pct']}%) - filled by interpolation.")
    small = group_sizes[~group_sizes.adequate_sample]
    for _, r in small.iterrows():
        warnings.append(f"Sector '{r['sector']}' has only {r['rows']} rows "
                        f"(< {MIN_GROUP_SIZE}); statistics may be unreliable.")
    for k, v in consistency.items():
        if v:
            warnings.append(f"Consistency check '{k}': {v} rows affected.")

    return {
        "n_rows": int(n_rows), "n_cols": int(df.shape[1]),
        "duplicates": duplicates, "missing": missing, "outliers": outliers,
        "group_sizes": group_sizes, "consistency": consistency,
        "warnings": warnings,
    }
