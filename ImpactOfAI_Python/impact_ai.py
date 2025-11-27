"""
impact_ai.py

Analysis of ImpactofAI.csv using pandas and matplotlib.

Features:
- Robust CSV loading (handles common encodings).
- Summary report with descriptive stats.
- Distribution plot for the 1–5 AI usage rating.
- Bar charts for key categorical survey questions.
- Correlation heatmap (if 2+ numeric columns exist).

Usage:
    python impact_ai.py
    python impact_ai.py path/to/ImpactofAI.csv
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ---------- Helpers ----------

def short_label(name: str, max_len: int = 35) -> str:
    """
    Shortens long column names for plotting.
    You can hard-code nice labels for specific questions here.
    """
    presets = {
        "Please rate how actively you use AI-powered products in your daily life on a scale from 1 to 5.": "AI Usage (1–5)",
        "Do you think your own job could be affected by artificial intelligence (AI)?": "Own Job Affected by AI",
        "Do you generally trust artificial intelligence (AI)?": "Trust in AI",
        "Do you believe that artificial intelligence (AI) should be limited by ethical rules?": "Limit AI with Ethics",
        "Could artificial intelligence (AI) one day become conscious like humans?": "AI Becomes Conscious",
    }

    if name in presets:
        return presets[name]

    clean = re.sub(r"\s+", " ", name).strip()
    if len(clean) > max_len:
        clean = clean[:max_len].rstrip() + "…"
    return clean


def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Try a few common encodings
    encodings_to_try = ["utf-8", "utf-8-sig", "latin1", "cp1252"]

    last_error = None
    for enc in encodings_to_try:
        try:
            print(f"[+] Trying encoding: {enc}")
            df = pd.read_csv(csv_path, encoding=enc)
            if df.empty:
                raise ValueError("CSV file is empty.")
            print(f"[+] Successfully read CSV with encoding: {enc}")
            return df
        except UnicodeDecodeError as e:
            print(f"[!] Failed with encoding {enc}: {e}")
            last_error = e

    raise UnicodeDecodeError(
        f"Could not decode {csv_path} with encodings {encodings_to_try}. "
        f"Last error: {last_error}"
    )


def get_numeric_columns(df: pd.DataFrame):
    """
    Return numeric columns, excluding ID (which is just an index).
    """
    numeric_df = df.select_dtypes(include=["number"])
    numeric_cols = [col for col in numeric_df.columns if col.lower() != "id"]
    return numeric_cols


def ensure_plots_dir(base_dir: Path) -> Path:
    plots_dir = base_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    return plots_dir


def summarize_data(df: pd.DataFrame, numeric_cols, report_path: Path):
    """Write basic summary information to report.txt"""
    lines = []
    lines.append("=== Impact of AI – Data Summary ===")
    lines.append(f"Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")
    lines.append("")
    lines.append("Columns:")
    for col in df.columns:
        lines.append(f"  - {col} (dtype: {df[col].dtype})")
    lines.append("")

    if numeric_cols:
        lines.append("Numeric columns used for analysis (excluding ID):")
        for col in numeric_cols:
            lines.append(f"  - {col}")
        lines.append("")
        lines.append("Descriptive statistics (numeric columns):")
        lines.append(df[numeric_cols].describe().to_string())
        lines.append("")
        lines.append("Correlation matrix (numeric columns):")
        lines.append(df[numeric_cols].corr().to_string())
    else:
        lines.append("No numeric survey columns detected (other than ID).")
        lines.append("Only categorical analyses and distributions will be produced.")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[+] Wrote summary report to {report_path}")


# ---------- Plotting ----------

def plot_trends(df: pd.DataFrame, numeric_cols, plots_dir: Path):
    """
    If there is only one numeric column (besides ID), plot a distribution
    of its values (e.g., how many people chose each rating 1–5).
    If there are multiple numeric columns, fall back to line plots vs the first column.
    """
    if not numeric_cols:
        print("[!] No numeric survey columns to plot.")
        return

    x_col = df.columns[0]  # usually ID or first column
    x_label = short_label(x_col)

    # CASE 1: only one numeric survey column (your current case)
    if len(numeric_cols) == 1:
        col = numeric_cols[0]
        series = df[col]

        y_label = short_label(col)

        counts = series.value_counts().sort_index()
        x = counts.index
        y = counts.values

        plt.figure(figsize=(8, 4))
        plt.bar(x, y)
        plt.title(f"Distribution of {y_label}")
        plt.xlabel(f"{y_label} (rating)")
        plt.ylabel("Number of respondents")
        plt.grid(axis="y", alpha=0.3)

        safe_y = re.sub(r"[^A-Za-z0-9_]+", "_", y_label)
        out_path = plots_dir / f"{safe_y}_distribution.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()

        print(f"[+] Saved distribution plot: {out_path}")
        return

    # CASE 2: multiple numeric columns – line plots vs first column
    x = df[x_col]
    for col in numeric_cols:
        y = df[col]

        y_label = short_label(col)

        plt.figure(figsize=(8, 4))
        plt.plot(x, y, marker="o")
        plt.title(f"{y_label} vs {x_label}")
        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.grid(alpha=0.3)

        if x.dtype == "object":
            plt.xticks(rotation=45, ha="right")

        safe_y = re.sub(r"[^A-Za-z0-9_]+", "_", y_label)
        safe_x = re.sub(r"[^A-Za-z0-9_]+", "_", x_label)

        out_path = plots_dir / f"{safe_y}_vs_{safe_x}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()

        print(f"[+] Saved trend plot: {out_path}")


def plot_categorical_distributions(df: pd.DataFrame, plots_dir: Path):
    """
    Creates bar charts for important categorical survey questions.
    """
    important_columns = [
        "What is your age range?",
        "What is your gender?",
        "What is your education level?",
        "What is your employment status?",
        "Do you generally trust artificial intelligence (AI)?",
        "Do you think artificial intelligence (AI) will be generally beneficial or harmful to humanity?",
        "Would you like to use more AI products in the future?",
        "I think artificial intelligence (AI) could threaten individual freedoms.",
        "Could artificial intelligence (AI) completely eliminate some professions?",
        "Do you think your own job could be affected by artificial intelligence (AI)?",
        "Do you believe that artificial intelligence (AI) should be limited by ethical rules?",
        "Could artificial intelligence (AI) one day become conscious like humans?",
    ]

    for col in important_columns:
        if col not in df.columns:
            continue  # skip if this column doesn't exist

        counts = df[col].astype(str).value_counts()

        plt.figure(figsize=(9, 4))
        counts.plot(kind="bar")
        plt.title(short_label(col))
        plt.xlabel("Response")
        plt.ylabel("Number of respondents")
        plt.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=45, ha="right")

        safe_name_file = re.sub(r"[^A-Za-z0-9_]+", "_", col)
        out_path = plots_dir / f"{safe_name_file}_distribution.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()

        print(f"[+] Saved categorical distribution: {out_path}")


def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols, plots_dir: Path):
    """
    Plot a correlation heatmap if there are at least 2 numeric survey columns.
    """
    if not numeric_cols or len(numeric_cols) < 2:
        print("[!] Not enough numeric columns for a correlation heatmap.")
        return

    corr = df[numeric_cols].corr()
    short_names = [short_label(c) for c in numeric_cols]

    plt.figure(figsize=(6, 5))
    im = plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)

    plt.xticks(range(len(short_names)), short_names, rotation=45, ha="right")
    plt.yticks(range(len(short_names)), short_names)
    plt.title("Correlation Heatmap – Impact of AI")

    plt.tight_layout()
    out_path = plots_dir / "correlation_heatmap.png"
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"[+] Saved correlation heatmap: {out_path}")


# ---------- Main ----------

def main():
    parser = argparse.ArgumentParser(description="Analyze ImpactofAI.csv with pandas and matplotlib.")
    parser.add_argument(
        "csv",
        nargs="?",
        default="ImpactofAI.csv",
        help="Path to ImpactofAI.csv (default: ImpactofAI.csv in this folder)",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    csv_path = (base_dir / args.csv).resolve()

    print(f"[+] Loading data from: {csv_path}")
    df = load_data(csv_path)
    numeric_cols = get_numeric_columns(df)

    plots_dir = ensure_plots_dir(base_dir)
    report_path = base_dir / "report.txt"

    summarize_data(df, numeric_cols, report_path)
    plot_trends(df, numeric_cols, plots_dir)
    plot_categorical_distributions(df, plots_dir)
    plot_correlation_heatmap(df, numeric_cols, plots_dir)

    print("\nDone! Check the 'plots' folder and report.txt for results.")


if __name__ == "__main__":
    main()
