"""
src/clean.py
------------
Dataset audit and cleaning pipeline.

Consumes: data/Initial_Data.csv   (merged Yahoo Finance + Tweet data)
Produces: data/Cleaned_Data.csv   (one row per ticker-date, tweets aggregated)

Run:
    python src/clean.py
"""

import pandas as pd
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
INPUT_PATH  = "data/Initial_Data.csv"
OUTPUT_PATH = "data/Cleaned_Data.csv"

PRICE_COLS   = ["Open", "High", "Low", "Close"]
NUMERIC_COLS = PRICE_COLS + ["Volume", "Dividends", "Stock Splits"]

THRESHOLDS = {
    "min_tweet_tickers":   15,
    "max_price_nan_pct":    5.0,
    "max_volume_nan_pct":   5.0,
    "min_date_range_days": 300,
    "tweet_overlap_days":   30,
    "max_duplicate_pct":   10.0,
    "min_tweets_per_ticker": 10,
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def section(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}")

def check(label, passed, detail=""):
    status = "PASS" if passed else "FAIL"
    print(f"  [{status}]  {label}")
    if detail:
        print(f"           -> {detail}")


# ── Load ──────────────────────────────────────────────────────────────────────
section("LOAD")
df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
print(f"  Raw shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"  Columns:   {list(df.columns)}")


# ── 1. Schema ─────────────────────────────────────────────────────────────────
section("1. SCHEMA CHECK")
expected = {"Date", "Open", "High", "Low", "Close", "Volume",
            "Dividends", "Stock Splits", "Company", "Tweet"}
missing = expected - set(df.columns)
check("All expected columns present",
      len(missing) == 0,
      f"Missing: {missing}" if missing else "All present")
check("Date parsed as datetime",
      pd.api.types.is_datetime64_any_dtype(df["Date"]),
      str(df["Date"].dtype))


# ── 2. Date range ─────────────────────────────────────────────────────────────
section("2. DATE RANGE & COVERAGE")
fin_min, fin_max = df["Date"].min(), df["Date"].max()
fin_days = (fin_max - fin_min).days
print(f"  Finance data: {fin_min.date()} -> {fin_max.date()} ({fin_days} days)")
check("Finance data spans enough days",
      fin_days >= THRESHOLDS["min_date_range_days"],
      f"{fin_days} days (threshold: {THRESHOLDS['min_date_range_days']})")

tweet_dates = df.loc[df["Tweet"].notna(), "Date"]
if len(tweet_dates):
    tw_min, tw_max = tweet_dates.min(), tweet_dates.max()
    overlap = max(0, (min(fin_max, tw_max) - max(fin_min, tw_min)).days)
    print(f"  Tweet data:   {tw_min.date()} -> {tw_max.date()}")
    print(f"  Overlap:      {overlap} days")
    check("Tweet/finance windows overlap sufficiently",
          overlap >= THRESHOLDS["tweet_overlap_days"],
          f"{overlap} days (threshold: {THRESHOLDS['tweet_overlap_days']})")


# ── 3. Ticker coverage ────────────────────────────────────────────────────────
section("3. TICKER COVERAGE")
all_tickers   = df["Company"].nunique()
tweet_tickers = df.loc[df["Tweet"].notna(), "Company"].nunique()
print(f"  Total tickers:         {all_tickers}")
print(f"  Tickers with tweets:   {tweet_tickers}")
check("Enough tickers have tweet data",
      tweet_tickers >= THRESHOLDS["min_tweet_tickers"],
      f"{tweet_tickers} tickers have tweets")

tweets_per_ticker = (df.loc[df["Tweet"].notna()]
                       .groupby("Company")["Tweet"].count()
                       .sort_values(ascending=False))
print(f"\n  Tweet counts per ticker:\n{tweets_per_ticker.to_string()}")


# ── 4. Missing values ─────────────────────────────────────────────────────────
section("4. MISSING VALUES")
nan_pct = 100 * df.isnull().mean()
for col in df.columns:
    n = df[col].isna().sum()
    if n > 0:
        print(f"    {col:<20} {n:>8,}  ({nan_pct[col]:5.1f}%)")
for col in PRICE_COLS:
    check(f"NaN% in {col} within limit",
          nan_pct.get(col, 0) <= THRESHOLDS["max_price_nan_pct"])


# ── 5. Duplicates ─────────────────────────────────────────────────────────────
section("5. DUPLICATE ANALYSIS")
true_dupes    = df.duplicated(subset=["Date", "Company", "Tweet"]).sum()
true_dupe_pct = 100 * true_dupes / len(df)
multi         = (df.groupby(["Date", "Company"]).size() > 1).sum()
print(f"  True duplicates (Date+Company+Tweet): {true_dupes:,} ({true_dupe_pct:.2f}%)")
print(f"  (Date, Company) pairs with >1 tweet:  {multi:,}  [expected — multiple tweets/day]")
check("Duplicate rate within limit",
      true_dupe_pct <= THRESHOLDS["max_duplicate_pct"],
      f"{true_dupe_pct:.2f}% (threshold: {THRESHOLDS['max_duplicate_pct']}%)")


# ── 6. Price sanity ───────────────────────────────────────────────────────────
section("6. PRICE SANITY CHECKS")
check("No negative prices",   (df[PRICE_COLS] < 0).any(axis=1).sum() == 0)
check("High >= Low",          (df["High"] < df["Low"]).sum() == 0)
check("Open within [Low, High]",
      ((df["Open"] < df["Low"]) | (df["Open"] > df["High"])).sum() == 0)
check("Close within [Low, High]",
      ((df["Close"] < df["Low"]) | (df["Close"] > df["High"])).sum() == 0)


# ── Cleaning ──────────────────────────────────────────────────────────────────
section("CLEANING")

# Drop true duplicates
df_clean = df.drop_duplicates(subset=["Date", "Company", "Tweet"])
print(f"  After dedup:               {len(df_clean):,} rows")

# Aggregate tweets -> one row per (Date, Company)
fin_cols  = ["Date", "Company", "Open", "High", "Low", "Close",
             "Volume", "Dividends", "Stock Splits"]
if "Company Name" in df.columns:
    fin_cols.append("Company Name")

finance_df = df_clean[fin_cols].drop_duplicates(subset=["Date", "Company"])

tweet_agg = (
    df_clean[df_clean["Tweet"].notna()]
    .groupby(["Date", "Company"])["Tweet"]
    .agg(tweet_count="count",
         tweets_combined=lambda x: " ||| ".join(x))
    .reset_index()
)

df_agg = finance_df.merge(tweet_agg, on=["Date", "Company"], how="left")
df_agg["tweet_count"] = df_agg["tweet_count"].fillna(0).astype(int)
df_agg["has_tweet"]   = df_agg["tweet_count"] > 0
print(f"  After tweet aggregation:   {len(df_agg):,} rows")

# Drop all-NaN price rows
df_agg = df_agg.dropna(subset=PRICE_COLS, how="all")

# Drop price outlier rows
outliers = (
    (df_agg["Open"]  < df_agg["Low"]) | (df_agg["Open"]  > df_agg["High"]) |
    (df_agg["Close"] < df_agg["Low"]) | (df_agg["Close"] > df_agg["High"])
)
df_agg = df_agg[~outliers].sort_values(["Company", "Date"]).reset_index(drop=True)
print(f"  After price sanity filter: {len(df_agg):,} rows")


# ── Summary & save ────────────────────────────────────────────────────────────
section("CLEANED DATASET SUMMARY")
print(f"  Shape:               {df_agg.shape[0]:,} rows x {df_agg.shape[1]} columns")
print(f"  Date range:          {df_agg['Date'].min().date()} -> {df_agg['Date'].max().date()}")
print(f"  Tickers (total):     {df_agg['Company'].nunique()}")
print(f"  Tickers with tweets: {df_agg.loc[df_agg['has_tweet'], 'Company'].nunique()}")
print(f"  Rows with tweets:    {df_agg['has_tweet'].sum():,}")

df_agg.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved to: {OUTPUT_PATH}")
