"""
src/features.py
---------------
Feature engineering pipeline.

Consumes: data/Cleaned_Data.csv   (output of src/clean.py)
Produces: data/Modeling_Data.csv  (scoped to research question, with targets + features)

Research question:
    For 18 high-attention mega-cap stocks (2021-2022), does Twitter sentiment
    correlate with next-day price movement?

Run:
    python src/features.py
"""

import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_PATH  = "data/Cleaned_Data.csv"
OUTPUT_PATH = "data/Modeling_Data.csv"

TWEET_WINDOW_START = "2021-09-30"
TWEET_WINDOW_END   = "2022-09-29"

# Tickers with <100 tweets total — too sparse for sentiment modeling
LOW_VOLUME_DROP = {"NOC", "F", "BX"}

COMPANY_NAMES = {
    "TSLA": "Tesla Inc.",
    "TSM":  "Taiwan Semiconductor Manufacturing Co.",
    "AAPL": "Apple Inc.",
    "PG":   "Procter & Gamble Co.",
    "AMZN": "Amazon.com Inc.",
    "MSFT": "Microsoft Corp.",
    "META": "Meta Platforms Inc.",
    "AMD":  "Advanced Micro Devices Inc.",
    "NFLX": "Netflix Inc.",
    "PYPL": "PayPal Holdings Inc.",
    "DIS":  "The Walt Disney Co.",
    "COST": "Costco Wholesale Corp.",
    "BA":   "Boeing Co.",
    "INTC": "Intel Corp.",
    "KO":   "The Coca-Cola Co.",
    "CRM":  "Salesforce Inc.",
    "ZS":   "Zscaler Inc.",
    "VZ":   "Verizon Communications Inc.",
}

# Known stock split dates — these rows distort next_day_return
SPLIT_DATES = {
    "AMZN": pd.Timestamp("2022-06-06"),
    "TSLA": pd.Timestamp("2022-08-25"),
}


def section(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


# ── Load ──────────────────────────────────────────────────────────────────────
section("LOAD")
df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
print(f"  Input: {df.shape[0]:,} rows x {df.shape[1]} columns")


# ── Step 1: Filter to tweet-tickers ──────────────────────────────────────────
section("STEP 1 — Filter to tweet-tickers only")
tweet_tickers = set(df.loc[df["has_tweet"], "Company"].unique())
df = df[df["Company"].isin(tweet_tickers)].copy()
print(f"  Tickers retained: {len(tweet_tickers)}")


# ── Step 2: Drop low-volume tickers ──────────────────────────────────────────
section("STEP 2 — Drop low-volume tickers (<100 tweets)")
df = df[~df["Company"].isin(LOW_VOLUME_DROP)].copy()
remaining = sorted(df["Company"].unique())
print(f"  Remaining ({len(remaining)}): {remaining}")


# ── Step 3: Date window ───────────────────────────────────────────────────────
section("STEP 3 — Filter to tweet window")
df = df[(df["Date"] >= TWEET_WINDOW_START) & (df["Date"] <= TWEET_WINDOW_END)].copy()
df = df[df["Volume"] > 0].copy()   # drop non-trading days
print(f"  Date range: {df['Date'].min().date()} -> {df['Date'].max().date()}")
print(f"  Rows: {len(df):,}")


# ── Step 4: Company names + dividend flag ─────────────────────────────────────
section("STEP 4 — Company names & dividend flag")
df["Company Name"]    = df["Company"].map(COMPANY_NAMES)
df["dividend_event"]  = (df["Dividends"] > 0).astype(int)


# ── Step 4b: Remove stock-split rows and pre-split rows ───────────────────────
split_rows = df["Stock Splits"] != 0
print(f"  Dropping {split_rows.sum()} split rows")
df = df[~split_rows].reset_index(drop=True)

for ticker, split_date in SPLIT_DATES.items():
    prev = (df["Company"] == ticker) & (df["Date"] == split_date - pd.Timedelta(days=1))
    df = df[~prev].reset_index(drop=True)


# ── Step 5: Target variables ──────────────────────────────────────────────────
section("STEP 5 — Engineer target variables")
df = df.sort_values(["Company", "Date"]).reset_index(drop=True)

df["next_close"]         = df.groupby("Company")["Close"].shift(-1)
df["next_day_return"]    = (df["next_close"] - df["Close"]) / df["Close"]
df["next_day_direction"] = (df["next_day_return"] >= 0).astype(int)

before = len(df)
df = df.dropna(subset=["next_close"]).reset_index(drop=True)
df = df.drop(columns=["next_close"])
print(f"  Dropped {before - len(df)} final-day rows (no next-day label)")

vc = df["next_day_direction"].value_counts()
print(f"  Up/flat (1): {vc.get(1, 0):,}  ({100*vc.get(1,0)/len(df):.1f}%)")
print(f"  Down    (0): {vc.get(0, 0):,}  ({100*vc.get(0,0)/len(df):.1f}%)")


# ── Step 6: Lagged price features ────────────────────────────────────────────
section("STEP 6 — Lagged price features (no lookahead)")
grp = df.groupby("Company")

# Lag-1 daily return (momentum)
df["prev_day_return"] = grp["Close"].transform(lambda x: x.pct_change(1))

# 5-day rolling return volatility (lagged by 1 to avoid lookahead)
df["rolling_vol_5d"] = grp["Close"].transform(
    lambda x: x.pct_change().shift(1).rolling(5).std()
)

# 5-day rolling average volume (lagged)
df["rolling_vol_avg_5d"] = grp["Volume"].transform(
    lambda x: x.shift(1).rolling(5).mean()
)

# Relative volume: today vs 5-day average (unusual activity signal)
df["relative_volume"] = df["Volume"] / df["rolling_vol_avg_5d"]


# ── Step 7: Normalize tweet_count within ticker ───────────────────────────────
section("STEP 7 — Normalize tweet_count (z-score within ticker)")
df["tweet_count_zscore"] = grp["tweet_count"].transform(
    lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0.0
)
print("  Prevents TSLA's raw volume from dominating cross-ticker comparisons")


# ── Summary & save ────────────────────────────────────────────────────────────
section("FINAL SUMMARY")
print(f"  Shape:            {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"  Date range:       {df['Date'].min().date()} -> {df['Date'].max().date()}")
print(f"  Tickers:          {df['Company'].nunique()}")
print(f"  Rows with tweets: {df['has_tweet'].sum():,} ({100*df['has_tweet'].mean():.1f}%)")

df.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved to: {OUTPUT_PATH}")
