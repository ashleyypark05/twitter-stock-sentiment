# Twitter Sentiment & Stock Price Movement

Does Twitter sentiment predict next-day stock price direction for mega-cap equities?

Analysis of 18 high-attention stocks over the 2021–2022 period using Yahoo Finance price data and Twitter tweet data. Models range from a logistic regression baseline to a random forest, with VADER sentiment scoring and lag correlation analysis.

---

## Pipeline

```
data/Initial_Data.csv
        |
        v
python src/clean.py          -> data/Cleaned_Data.csv
        |
        v
python src/features.py       -> data/Modeling_Data.csv
        |
        v
notebooks/01_eda.ipynb       -> figures/fig1_*.png ... fig4_*.png
        |
        v
notebooks/02_modeling.ipynb  -> figures/stage1_*.png ... stage4_*.png
```

---

## Modeling Stages

| Stage | Model | Features | Goal |
|---|---|---|---|
| 1 | Logistic Regression | Price & volume only | Establish baseline |
| 2 | Logistic Regression | + VADER sentiment | Does sentiment add signal? |
| 3 | Pearson correlation at lags 0-3 | VADER compound | Does sentiment *lead* returns? |
| 4 | Random Forest | All features | Non-linear improvements + feature importance |

All models use a **chronological 80/20 train/test split** — no shuffling, to avoid lookahead bias.

---

## Tickers

18 mega-cap stocks with sufficient tweet volume (>= 100 tweets over the window):

AAPL, AMD, AMZN, BA, COST, CRM, DIS, INTC, KO, META, MSFT, NFLX, PG, PYPL, TSLA, TSM, VZ, ZS

---

## Data

The raw data (`Initial_Data.csv`) is a left join of:
- **Yahoo Finance** daily OHLCV data (all tickers, full date range)
- **Twitter** tweet data (subset of tickers, Sep 2021 - Sep 2022)

The data is not committed to this repository due to size. To reproduce the analysis, place `Initial_Data.csv` in the `data/` folder and run the pipeline above.

---

## Setup

```bash
git clone https://github.com/your-username/twitter-stock-sentiment.git
cd twitter-stock-sentiment
pip install -r requirements.txt
```

---

## Key Design Decisions

- **`src/clean.py`** consolidates all data audit and cleaning logic in one place. Run once; inspect the pass/fail report before proceeding.
- **`src/features.py`** handles all feature engineering — target construction, lagged features, and tweet volume normalization — with explicit notes on lookahead discipline.
- **Chronological split** throughout: the test set is always the most recent 20% of dates, matching how such a model would be deployed.
- **Sentiment scored at inference time** (in the modeling notebook) rather than baked into the CSV, so the scoring function is transparent and swappable.

---

## Acknowledgements

Final project for CS 216: Everything Data — Duke University.
Team: Ashley Park, Sreya Gnanavel, Srika Gopal, Jennifer Lee.
