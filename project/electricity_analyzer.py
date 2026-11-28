import argparse
import os
import sys
import warnings
from pathlib import Path

import matplotlib

# Fall back to a file-only backend on machines with no display (servers, CI)
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CHART_DIR = Path("charts")
TEAL, ORANGE, GREY = "#0F8B8D", "#EC9A29", "#6B7280"


def fmt(value):
    """300.0 -> '300', 250.5 -> '250.50' (keeps whole numbers clean)."""
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:.2f}"



def load_usage(path):
    """Read the CSV with Pandas and clean it.

    Returns (DataFrame[Month, Units], list_of_skip_messages).
    Row numbers in messages count data rows, starting at 1.
    """
    try:
        raw = pd.read_csv(path, header=None, names=["Month", "Units"],
                          usecols=[0, 1], dtype=str, skipinitialspace=True)
    except FileNotFoundError:
        sys.exit(f"Error: file '{path}' not found.")
    except pd.errors.EmptyDataError:
        sys.exit(f"Error: file '{path}' is empty.")

    # Accept an optional "Month,Units" header line
    if len(raw) and str(raw.iloc[0]["Month"]).strip().lower() == "month":
        raw = raw.iloc[1:].reset_index(drop=True)

    valid, skipped = [], []
    for i, row in enumerate(raw.itertuples(index=False), start=1):
        month = "" if pd.isna(row.Month) else str(row.Month).strip()
        text = "" if pd.isna(row.Units) else str(row.Units).strip()

        if not month:
            skipped.append(f"Row {i} skipped: Month is missing.")
            continue
        if not text:
            skipped.append(f"Row {i} skipped: Units is missing.")
            continue
        try:
            units = float(text)
            if not np.isfinite(units):
                raise ValueError
        except ValueError:
            skipped.append(f"Row {i} skipped: invalid Units '{text}'.")
            continue
        if units < 0:
            skipped.append(f"Row {i} skipped: Units cannot be negative.")
            continue
        valid.append((month, units))

    return pd.DataFrame(valid, columns=["Month", "Units"]), skipped

# 2. Statistics (NumPy) + boolean filtering (Pandas)
def compute_stats(df):
    units = df["Units"].to_numpy()
    total, average = np.sum(units), np.mean(units)
    return {
        "total": total,
        "average": average,
        "std": np.std(units),                       # population std (np.std default)
        "highest": df[df["Units"] == np.max(units)].iloc[0],
        "lowest": df[df["Units"] == np.min(units)].iloc[0],
        "above": df[df["Units"] > average],         # boolean filtering
    }


def print_summary(stats):
    hi, lo = stats["highest"], stats["lowest"]
    print(f"Total: {fmt(stats['total'])} units | Average: {stats['average']:.2f}")
    print(f"Highest: {hi.Month} ({fmt(hi.Units)}) | Lowest: {lo.Month} ({fmt(lo.Units)})")
    print(f"Std Dev: {stats['std']:.2f}")


def print_above_average(stats):
    above = stats["above"]
    names = ", ".join(f"{r.Month} ({fmt(r.Units)})" for r in above.itertuples()) or "None"
    print(f"Months above average ({stats['average']:.2f}): {names}")


# 3. Visualisation (Matplotlib)
def _finish(fig, filename, show):
    CHART_DIR.mkdir(exist_ok=True)
    out = CHART_DIR / filename
    fig.savefig(out, dpi=150, bbox_inches="tight")
    if show and matplotlib.get_backend().lower() != "agg":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plt.show()
    plt.close(fig)
    return out


def bar_chart(df, average, show=True):
    colors = [ORANGE if u > average else TEAL for u in df["Units"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(df["Month"], df["Units"], color=colors)
    ax.bar_label(bars, labels=[fmt(u) for u in df["Units"]], padding=3)
    ax.axhline(average, color=GREY, linestyle="--", label=f"Average ({average:.2f})")
    ax.set_title("Monthly Consumption", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Units (kWh)")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    return _finish(fig, "monthly_consumption.png", show)


def line_chart(df, average, show=True):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df["Month"], df["Units"], marker="o", color=TEAL, linewidth=2.5, label="Units")
    ax.axhline(average, color=GREY, linestyle="--", label=f"Average ({average:.2f})")
    for m, u in zip(df["Month"], df["Units"]):
        ax.annotate(fmt(u), (m, u), textcoords="offset points", xytext=(0, 8), ha="center")
    ax.set_title("Consumption Trend", fontsize=14, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Units (kWh)")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    return _finish(fig, "consumption_trend.png", show)

# 4. Menu
MENU = """
=== Electricity Consumption Analyzer ===
1. Summary (total, average, highest, lowest, std dev)
2. Above-average months and chart
3. Trend line chart
4. Exit"""


def run_option(choice, df, stats, show=True):
    """Returns False when the user chose to exit."""
    if choice == "1":
        print_summary(stats)
    elif choice == "2":
        print_above_average(stats)
        path = bar_chart(df, stats["average"], show)
        print("Bar chart 'Monthly Consumption' displayed")
        print(f"(saved to {path})")
    elif choice == "3":
        path = line_chart(df, stats["average"], show)
        print("Line chart 'Consumption Trend' displayed")
        print(f"(saved to {path})")
    elif choice == "4":
        print("Goodbye!")
        return False
    else:
        print("Invalid option. Please choose 1-4.")
    return True


def main():
    parser = argparse.ArgumentParser(description="Electricity Consumption Analyzer")
    parser.add_argument("csv", nargs="?", default="usage.csv", help="CSV file (Month,Units)")
    parser.add_argument("-o", "--option", choices=["1", "2", "3"],
                        help="run a single menu option and exit")
    parser.add_argument("--no-show", action="store_true",
                        help="save charts as PNG without opening a window")
    args = parser.parse_args()

    df, skipped = load_usage(args.csv)
    for msg in skipped:
        print(msg)
    if skipped:
        print(f"Valid rows: {len(df)} | Total: {fmt(df['Units'].sum())} units")
    if df.empty:
        sys.exit("No valid data to analyse.")

    stats = compute_stats(df)
    show = not args.no_show

    if args.option:
        run_option(args.option, df, stats, show)
        return

    while True:
        print(MENU)
        try:
            choice = input("Choose an option (1-4): ").strip()
        except EOFError:
            break
        if not run_option(choice, df, stats, show):
            break


if __name__ == "__main__":
    main()

