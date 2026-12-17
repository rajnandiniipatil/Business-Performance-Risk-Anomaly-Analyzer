"""Business Performance Risk & Anomaly Analyzer - Streamlit app."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src import (anomaly, data_quality, forecasting, indicators, llm_explain,
                 ml_tuning, sql_layer, stats_analysis, utils)
from src.config import RISK_WEIGHTS, REQUIRED_COLUMNS

st.set_page_config(page_title="Risk & Anomaly Analyzer", page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")
SAMPLE = Path(__file__).parent / "data" / "sample_sector_data.csv"

# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
source = st.sidebar.radio("Data source", ["Sample dataset", "Upload CSV"])
uploaded = st.sidebar.file_uploader("CSV file", type="csv") if source == "Upload CSV" else None
st.sidebar.caption(f"Required columns: {', '.join(REQUIRED_COLUMNS)}")

with st.sidebar.expander("Risk index weights"):
    weights = {k: st.slider(k, 0.0, 1.0, v, 0.05) for k, v in RISK_WEIGHTS.items()}
with st.sidebar.expander("Anomaly settings"):
    z_thresh = st.slider("Z-score threshold", 2.0, 5.0, 3.0, 0.1)
    contamination = st.slider("Isolation Forest contamination", 0.005, 0.10, 0.02, 0.005)
provider = st.sidebar.selectbox("AI provider", ["None (rule-based only)", "Gemini", "OpenAI"])
llm_fn = llm_explain.get_llm(provider)
if provider != "None (rule-based only)" and llm_fn is None:
    st.sidebar.warning("No API key found - falling back to rule-based mode.")

# ---------------------------------------------------------------- data pipeline
try:
    if source == "Upload CSV":
        if uploaded is None:
            st.info("Upload a CSV in the sidebar, or switch to the sample dataset.")
            st.stop()
        raw = utils.load_data(uploaded)
    else:
        raw = utils.load_data(SAMPLE)
except Exception as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()


@st.cache_data(show_spinner="Running analysis pipeline...")
def pipeline(raw_df, weights, z_thresh, contamination):
    quality = data_quality.profile_quality(raw_df)
    clean = utils.clean_data(raw_df)
    ind = indicators.build_indicators(clean, weights)
    anom_df, anom_sum = anomaly.detect_anomalies(ind, z_thresh=z_thresh,
                                                 contamination=contamination)
    return quality, clean, anom_df, anom_sum


quality, clean, df, anom_sum = pipeline(raw, weights, z_thresh, contamination)
sectors = sorted(df["sector"].unique())

st.title("📊 Business Performance Risk & Anomaly Analyzer")
st.caption("Profile data → test statistically → score risk → detect anomalies → forecast → "
           "tune ML → query safely → explain in plain language.")

st.sidebar.download_button("⬇️ Cleaned data for Power BI (CSV)",
                          df.to_csv(index=False).encode(), "powerbi_export.csv", "text/csv")

tabs = st.tabs(["1 Data Quality", "2 Statistics", "3 Risk Index", "4 Anomalies",
                "5 Forecast", "6 ML + Optuna", "7 Ask SQL", "8 AI Summary"])

# ---------------------------------------------------------------- 1 quality
with tabs[0]:
    a, b, c, d = st.columns(4)
    a.metric("Rows (raw)", quality["n_rows"])
    b.metric("Columns", quality["n_cols"])
    c.metric("Duplicates", quality["duplicates"])
    d.metric("Missing cells", int(quality["missing"]["missing"].sum()))
    if quality["warnings"]:
        for w in quality["warnings"]:
            st.warning(w)
    else:
        st.success("No data-quality issues detected.")
    l, r = st.columns(2)
    l.subheader("Missing values"); l.dataframe(quality["missing"], use_container_width=True)
    r.subheader("IQR outliers"); r.dataframe(quality["outliers"], use_container_width=True)
    st.subheader("Sample size per sector"); st.dataframe(quality["group_sizes"])
    st.subheader("Consistency checks"); st.json(quality["consistency"])

# ---------------------------------------------------------------- 2 statistics
with tabs[1]:
    metrics = ["revenue", "margin_pct", "default_rate_pct", "revenue_growth"]
    st.subheader("Distribution analysis")
    st.dataframe(stats_analysis.distribution_summary(df, metrics), use_container_width=True)
    m = st.selectbox("Metric", metrics, key="dist_metric")
    fig, ax = plt.subplots(figsize=(8, 3))
    sns.histplot(data=df, x=m, hue="sector", kde=True, ax=ax)
    st.pyplot(fig)

    st.subheader("Hypothesis tests")
    t1, t2 = st.columns(2)
    sa = t1.selectbox("Sector A", sectors, 0)
    sb = t2.selectbox("Sector B", sectors, min(1, len(sectors) - 1))
    if sa != sb:
        res = stats_analysis.ttest_between_sectors(df, m, sa, sb)
        st.write(f"**Welch t-test on {m}:** t={res['t_stat']:.3f}, p={res['p_value']:.4g}, "
                 f"Cohen's d={res['cohens_d']:.2f} → "
                 f"{'significant' if res['significant'] else 'not significant'} at 5%.")
    an = stats_analysis.anova_across_sectors(df, m)
    st.write(f"**ANOVA across sectors on {m}:** F={an['f_stat']:.3f}, p={an['p_value']:.4g}")
    ch = stats_analysis.chi_square_sector_vs_risk(df)
    st.write(f"**Chi-square (sector vs high-risk label):** χ²={ch['chi2']:.2f}, "
             f"p={ch['p_value']:.4g}")
    st.dataframe(ch["table"])

    st.subheader("Regression: drivers of default rate (OLS)")
    reg = stats_analysis.regression_diagnostics(df)
    r1, r2, r3 = st.columns(3)
    r1.metric("R²", f"{reg['r2']:.3f}"); r2.metric("Adj. R²", f"{reg['adj_r2']:.3f}")
    r3.metric("Durbin-Watson", f"{reg['durbin_watson']:.2f}")
    st.dataframe(reg["coefficients"], use_container_width=True)
    st.write("**Multicollinearity (VIF)**"); st.dataframe(reg["vif"])
    for note in reg["notes"]:
        st.info(note)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.scatter(reg["fitted"], reg["resid"], alpha=0.5)
    ax.axhline(0, color="red"); ax.set_xlabel("Fitted"); ax.set_ylabel("Residual")
    st.pyplot(fig)

# ---------------------------------------------------------------- 3 risk
with tabs[2]:
    st.caption("Composite index = weighted z-scores of volatility, revenue decline, "
               "negative deviation from 12-month average and default rate, scaled 0-100.")
    pivot = df.pivot_table(index="date", columns="sector", values="risk_index")
    fig, ax = plt.subplots(figsize=(10, 4))
    pivot.plot(ax=ax); ax.set_ylabel("Risk index (0-100)")
    st.pyplot(fig)
    latest = (df.dropna(subset=["risk_index"]).sort_values("date")
              .groupby("sector").tail(1)[["sector", "date", "risk_index", "risk_band"]]
              .sort_values("risk_index", ascending=False))
    st.subheader("Latest risk by sector"); st.dataframe(latest, use_container_width=True)

# ---------------------------------------------------------------- 4 anomalies
with tabs[3]:
    st.write("Detected rows per method:", anom_sum["counts"],
             "| flagged by 2+ methods:", anom_sum["consensus_2plus"])
    st.write("**Method agreement (Jaccard overlap)**")
    st.dataframe(anom_sum["jaccard_overlap"])
    sec = st.selectbox("Sector", sectors, key="anom_sector")
    g = df[df.sector == sec]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(g["date"], g["revenue"], label="Revenue")
    for col, mk, colr in [("flag_zscore", "o", "orange"), ("flag_iqr", "s", "green"),
                          ("flag_iforest", "^", "red")]:
        p = g[g[col]]
        ax.scatter(p["date"], p["revenue"], marker=mk, c=colr, s=60, label=col, alpha=0.8)
    ax.legend(); st.pyplot(fig)
    st.dataframe(g[g.anomaly_votes > 0][["date", "revenue", "flag_zscore", "flag_iqr",
                                          "flag_iforest", "anomaly_votes"]])

# ---------------------------------------------------------------- 5 forecast
fc_result = None
with tabs[4]:
    fs = st.selectbox("Sector", sectors, key="fc_sector")
    horizon = st.slider("Horizon (months)", 3, 24, 12)
    try:
        series = forecasting.prepare_series(df, fs)
        fc = forecasting.run_forecast(series, horizon=horizon)
        fc_result = {**fc, "sector": fs}
        st.dataframe(fc["metrics"])
        st.success(f"Best model: {fc['best_model']} (MAPE {fc['best_mape']:.2f}%)")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(fc["train"].index, fc["train"], label="Train")
        ax.plot(fc["test"].index, fc["test"], label="Test (actual)", color="black")
        for name, p in fc["test_preds"].items():
            ax.plot(p.index, p, "--", label=f"{name} (test)")
        ax.plot(fc["future"].index, fc["future"], color="red", label="Forecast")
        ax.legend(); st.pyplot(fig)
        st.session_state["forecast"] = fc_result
    except Exception as exc:
        st.error(f"Forecast failed: {exc}")

# ---------------------------------------------------------------- 6 ML
with tabs[5]:
    st.write("Random Forest predicts the **high_risk** label (default rate above the 75th "
             "percentile). Optuna tunes hyper-parameters; the whole study is repeated over "
             "several seeds to measure **model stability**. Test set = latest 20% of dates.")
    n_trials = st.slider("Optuna trials per seed", 5, 40, 15)
    n_seeds = st.slider("Number of seeds", 2, 8, 5)
    if st.button("Run tuning"):
        bar = st.progress(0.0)
        st.session_state["ml"] = ml_tuning.run_tuning(
            df, n_trials=n_trials, seeds=tuple(range(n_seeds)), progress_cb=bar.progress)
    ml = st.session_state.get("ml")
    if ml:
        st.write(f"Train rows: {ml['n_train']}, test rows: {ml['n_test']}, "
                 f"majority-class baseline accuracy: {ml['baseline_accuracy']}")
        st.subheader("Per-seed results"); st.dataframe(ml["runs"])
        st.subheader("Stability (mean ± std across seeds)"); st.dataframe(ml["summary"])
        st.subheader("Best params (seed 0)"); st.json(ml["best_params"])
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.barplot(data=ml["importances"], x="importance", y="feature", ax=ax)
        st.pyplot(fig)

# ---------------------------------------------------------------- 7 SQL
with tabs[6]:
    st.write("Ask a question in plain English. The LLM (if configured) writes SQL that is "
             "validated and run **read-only**; otherwise a rule-based template is used.")
    sig = (source, len(df), z_thresh, contamination, tuple(weights.values()))
    if st.session_state.get("engine_sig") != sig:
        st.session_state["engine"] = sql_layer.SecureSQLEngine(df)
        st.session_state["engine_sig"] = sig
    engine = st.session_state["engine"]
    st.caption(engine.schema_text())
    q = st.text_input("Question", "Which sector has the highest average default rate?")
    if st.button("Run query") and q:
        out = sql_layer.answer_question(engine, q, llm_fn)
        st.write(f"**Source:** {out['source']}")
        if out["note"]:
            st.warning(out["note"])
        st.code(out["sql"], language="sql")
        st.dataframe(out["result"], use_container_width=True)
    with st.expander("Try the security validator"):
        test_sql = st.text_input("SQL to validate", "DROP TABLE business_data")
        try:
            sql_layer.validate_sql(test_sql); st.success("Query accepted.")
        except sql_layer.UnsafeSQLError as exc:
            st.error(f"Blocked: {exc}")

# ---------------------------------------------------------------- 8 AI summary
with tabs[7]:
    st.write("Generates a short business explanation using only computed facts. "
             "Run the Forecast and ML tabs first to include them.")
    facts = llm_explain.build_facts(quality, anom_sum, df,
                                    st.session_state.get("forecast"), st.session_state.get("ml"))
    with st.expander("Facts passed to the model"):
        st.json(facts)
    if st.button("Generate summary"):
        text, src = llm_explain.explain_results(facts, llm_fn)
        st.caption(f"Source: {src}")
        st.markdown(text)

    report = utils.build_excel_report({
        "Data Quality Missing": quality["missing"], "Outliers": quality["outliers"],
        "Latest Risk": latest, "Anomalies": df[df.anomaly_votes >= 2],
        "Forecast Metrics": (st.session_state.get("forecast") or {}).get("metrics"),
    })
    st.download_button("⬇️ Download Excel report", report, "analysis_report.xlsx")
