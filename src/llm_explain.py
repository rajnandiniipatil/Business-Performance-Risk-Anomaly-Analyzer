"""OpenAI / Gemini integration with controlled prompts and a rule-based fallback."""
import json
import os

from dotenv import load_dotenv

load_dotenv()

SYSTEM_RULES = (
    "You are a business analytics assistant. Use ONLY the facts provided. "
    "Never invent numbers. Be concise and write for a non-technical manager."
)


def _get_key(name: str):
    val = os.getenv(name)
    if val:
        return val
    try:                                   # Streamlit Cloud secrets
        import streamlit as st
        return st.secrets.get(name)
    except Exception:
        return None


def _gemini(prompt: str) -> str:
    from google import genai
    client = genai.Client(api_key=_get_key("GEMINI_API_KEY"))
    resp = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=f"{SYSTEM_RULES}\n\n{prompt}",
        config={"temperature": 0.2, "max_output_tokens": 600},
    )
    return resp.text


def _openai(prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=_get_key("OPENAI_API_KEY"))
    r = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[{"role": "system", "content": SYSTEM_RULES},
                  {"role": "user", "content": prompt}],
        temperature=0.2, max_tokens=500,
    )
    return r.choices[0].message.content


def get_llm(provider: str):
    """Return a callable(prompt)->str, or None if the provider/key is unavailable."""
    if provider == "Gemini" and _get_key("GEMINI_API_KEY"):
        return _gemini
    if provider == "OpenAI" and _get_key("OPENAI_API_KEY"):
        return _openai
    return None


def build_facts(quality, anomaly_summary, risk_df, forecast=None, ml=None) -> dict:
    latest = (risk_df.dropna(subset=["risk_index"]).sort_values("date")
              .groupby("sector").tail(1).sort_values("risk_index", ascending=False))
    facts = {
        "rows_analysed": quality["n_rows"],
        "data_quality_warnings": quality["warnings"][:5],
        "latest_risk_index_by_sector": {r.sector: round(float(r.risk_index), 1)
                                         for r in latest.itertuples()},
        "anomalies_flagged": anomaly_summary["counts"],
        "anomalies_flagged_by_2plus_methods": anomaly_summary["consensus_2plus"],
    }
    if forecast:
        facts["forecast"] = {"sector": forecast["sector"], "best_model": forecast["best_model"],
                             "test_MAPE_pct": round(forecast["best_mape"], 2),
                             "revenue_change_next_12m_pct": round(forecast["next_change_pct"], 1)}
    if ml:
        facts["ml_high_risk_classifier"] = {
            "test_accuracy_mean": float(ml["summary"].loc["test_accuracy", "mean"]),
            "test_accuracy_std": float(ml["summary"].loc["test_accuracy", "std"]),
            "baseline_accuracy": ml["baseline_accuracy"]}
    return facts


def rule_based_summary(facts: dict) -> str:
    risk = facts["latest_risk_index_by_sector"]
    top = next(iter(risk)) if risk else "n/a"
    lines = ["**What changed**",
             f"- {top} currently shows the highest risk index ({risk.get(top)}/100).",
             f"- {facts['anomalies_flagged_by_2plus_methods']} data points were flagged as unusual by at least two detection methods."]
    if "forecast" in facts:
        f = facts["forecast"]
        lines.append(f"- {f['sector']} revenue is forecast to change by {f['revenue_change_next_12m_pct']}% "
                     f"over 12 months ({f['best_model']}, test error {f['test_MAPE_pct']}%).")
    lines += ["", "**Why it matters**",
              "- Higher-risk sectors and unusual spikes/drops deserve review before planning decisions."]
    lines += ["", "**Limitations**",
              "- Indicators are statistical signals, not causal proof; forecasts assume past patterns continue."]
    if facts["data_quality_warnings"]:
        lines.append(f"- Data issues were found and corrected ({len(facts['data_quality_warnings'])} warnings).")
    return "\n".join(lines)


def explain_results(facts: dict, llm_fn=None):
    """Return (text, source). Falls back to rule-based text on any failure."""
    if llm_fn is not None:
        prompt = (
            "Using ONLY this JSON of analysis results, write a business summary in <=150 words "
            "with exactly three headed sections: 'What changed' (2 bullets), 'Why it matters' "
            "(1-2 bullets), 'Limitations' (1-2 bullets). Do not invent numbers.\n"
            f"FACTS:\n{json.dumps(facts, indent=2, default=str)}"
        )
        try:
            return llm_fn(prompt), "LLM"
        except Exception as exc:
            return rule_based_summary(facts), f"Rule-based fallback ({type(exc).__name__})"
    return rule_based_summary(facts), "Rule-based (no API key configured)"
