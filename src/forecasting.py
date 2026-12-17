"""Forecasting with Holt-Winters and seasonal ARIMA (Statsmodels)."""
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")


def prepare_series(df, sector, metric="revenue") -> pd.Series:
    s = df.loc[df.sector == sector].set_index("date")[metric].sort_index()
    s = s.groupby(level=0).mean().asfreq("MS").interpolate()
    return s


def _mape(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float)
    return float(np.mean(np.abs((a - f) / a)) * 100)


def _rmse(a, f):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(f, float)) ** 2)))


def _fit(name, series):
    if name == "Holt-Winters":
        return ExponentialSmoothing(series, trend="add", seasonal="add",
                                    seasonal_periods=12).fit()
    return ARIMA(series, order=(1, 1, 1), seasonal_order=(1, 0, 0, 12)).fit()


def run_forecast(series: pd.Series, test_size=12, horizon=12) -> dict:
    if len(series) < test_size + 24:
        raise ValueError("Need at least 36 monthly observations to forecast reliably.")
    train, test = series.iloc[:-test_size], series.iloc[-test_size:]

    rows, test_preds = [], {}
    for name in ["Holt-Winters", "ARIMA(1,1,1)(1,0,0,12)"]:
        key = "Holt-Winters" if name.startswith("Holt") else "ARIMA"
        try:
            model = _fit(key, train)
            pred = pd.Series(np.asarray(model.forecast(test_size)), index=test.index)
            test_preds[name] = pred
            rows.append({"model": name, "MAPE_%": round(_mape(test, pred), 2),
                         "RMSE": round(_rmse(test, pred), 2)})
        except Exception as exc:  # keep app alive if one model fails
            rows.append({"model": name, "MAPE_%": np.nan, "RMSE": np.nan})
            print(f"[forecast] {name} failed: {exc}")
    metrics = pd.DataFrame(rows).sort_values("MAPE_%").reset_index(drop=True)
    best = metrics.dropna().iloc[0]["model"]

    key = "Holt-Winters" if best.startswith("Holt") else "ARIMA"
    full = _fit(key, series)
    idx = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    future = pd.Series(np.asarray(full.forecast(horizon)), index=idx)

    return {"train": train, "test": test, "test_preds": test_preds,
            "metrics": metrics, "best_model": best, "future": future,
            "best_mape": float(metrics.dropna().iloc[0]["MAPE_%"]),
            "next_change_pct": float((future.iloc[-1] / series.iloc[-1] - 1) * 100)}
