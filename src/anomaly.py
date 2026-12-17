"""Anomaly detection: Z-score, IQR and Isolation Forest, compared side by side."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def detect_anomalies(df, metric="revenue", z_thresh=3.0, iqr_k=3.0,
                     contamination=0.02, seed=42):
    d = df.copy().sort_values(["sector", "date"]).reset_index(drop=True)
    # Detrend: deviation from a centred 12-month rolling median, per sector
    d["_dev"] = d.groupby("sector")[metric].transform(
        lambda s: s - s.rolling(12, center=True, min_periods=3).median()
    )
    grp = d.groupby("sector")["_dev"]
    d["dev_z"] = (d["_dev"] - grp.transform("mean")) / grp.transform("std")
    d["flag_zscore"] = d["dev_z"].abs() > z_thresh

    q1 = grp.transform(lambda s: s.quantile(0.25))
    q3 = grp.transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    d["flag_iqr"] = (d["_dev"] < q1 - iqr_k * iqr) | (d["_dev"] > q3 + iqr_k * iqr)

    feats = ["dev_z", "revenue_growth", "ma_deviation", "default_rate_pct"]
    X = StandardScaler().fit_transform(d[feats].fillna(0))
    iso = IsolationForest(contamination=contamination, random_state=seed, n_estimators=200)
    d["flag_iforest"] = iso.fit_predict(X) == -1

    d["anomaly_votes"] = d[["flag_zscore", "flag_iqr", "flag_iforest"]].sum(axis=1).astype(int)
    d = d.drop(columns=["_dev"])

    methods = ["flag_zscore", "flag_iqr", "flag_iforest"]
    overlap = pd.DataFrame(index=methods, columns=methods, dtype=float)
    for a in methods:
        for b in methods:
            union = (d[a] | d[b]).sum()
            overlap.loc[a, b] = round((d[a] & d[b]).sum() / union, 3) if union else np.nan

    summary = {
        "counts": {m: int(d[m].sum()) for m in methods},
        "consensus_2plus": int((d["anomaly_votes"] >= 2).sum()),
        "jaccard_overlap": overlap,
    }
    return d, summary
