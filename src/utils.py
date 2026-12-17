"""Loading, cleaning and exporting helpers."""
import io
import pandas as pd
from .config import REQUIRED_COLUMNS, NUMERIC_COLUMNS


def load_data(path_or_buffer) -> pd.DataFrame:
    """Read a CSV and validate that it matches the expected schema."""
    df = pd.read_csv(path_or_buffer)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Expected: {REQUIRED_COLUMNS}"
        )
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in NUMERIC_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates / bad dates and interpolate gaps within each sector."""
    d = df.drop_duplicates().dropna(subset=["date", "sector"]).copy()
    d = d.sort_values(["sector", "date"])
    parts = []
    for _, g in d.groupby("sector"):
        g = g.copy()
        g[NUMERIC_COLUMNS] = (
            g[NUMERIC_COLUMNS].interpolate(limit_direction="both")
        )
        parts.append(g)
    return pd.concat(parts).sort_values(["sector", "date"]).reset_index(drop=True)


def build_excel_report(sheets: dict) -> bytes:
    """Return an .xlsx file (as bytes) with one sheet per DataFrame."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            if frame is not None and len(frame):
                frame.to_excel(writer, sheet_name=name[:31], index=False)
    return buf.getvalue()
