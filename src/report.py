"""Small helpers for writing Markdown reports."""
import pandas as pd


def md_table(df: pd.DataFrame, index: bool = False, digits: int = 4) -> str:
    """Render a DataFrame as a Markdown table (no extra dependency)."""
    if index:
        df = df.reset_index()

    def fmt(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else f"{round(v, digits):g}" if abs(v) < 1e6 else f"{v:.0f}"
        return str(v).replace("|", "\\|").replace("\n", " ")

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def write(path: str, parts: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n")
