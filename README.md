# Stock Forecasting with LSTMs: Detecting False Signal

Can an LSTM predict Google's next-day stock move from past prices? This project builds the
models most people build, then checks every apparent win against a trivial baseline. Two
"wins" turn out to be false signal; an 8-year test with proper significance testing shows why.

## TL;DR

- **Price-level LSTM (v1)** looks accurate but has **2.4× the error** of naive persistence
  ("tomorrow = today").
- **Returns-based LSTM (v2)** appears to beat that baseline on short tests, but it predicts
  **"up" on all but at most 1 of 2,011 days**. Its edge is just the stock's upward drift.
- On an **8-year test (2018–2025, 2,011 days)**, its **53.4% directional accuracy** exactly
  matches the share of up days (53.3%). Against an always-up baseline, **p ≈ 0.5**. In 2022
  (GOOGL −40%) it drops to 45.7%.
- A **tuned v2** (48 seeded runs, validation data only) does respond to the data, but scores
  **52.1–53.1%**, below always-up.
- **Conclusion:** with only past Open-price returns as input, neither LSTM finds an exploitable
  next-day signal.

## Results

### Extended test: train 2005–2017, test 2018–2025 (2,011 days, 3 seeds each)

| Model | RMSE vs naive persistence | Direction accuracy | p vs 50% | p vs always-up | Days predicted "up" |
|---|---|---|---|---|---|
| Always up (no model) | 0.19% better | 53.3% | 0.002 | 0.51 | 100% |
| Original v2 | 0.25–0.26% better | 53.3–53.4% | 0.001–0.002 | 0.49–0.51 | **99.95–100%** |
| Tuned v2 | 0.1% better to 3.0% worse | 52.1–53.1% | 0.003–0.03 | 0.58–0.86 | 70–86% |

The "p vs 50%" column is the trap: against a coin flip, every model looks significant. Google
rose on 53.3% of test days, so **always up** is the fair bar, and nothing beats it.

**Year by year (direction accuracy):**

| Year | GOOGL return | Days up | Original v2 | Tuned v2 |
|---|---|---|---|---|
| 2018 | +0% | 49.8% | 49.8% | 47.8% |
| 2019 | +26% | 54.0% | 54.0% | 55.6% |
| 2020 | +30% | 55.3% | 55.3% | 51.1% |
| 2021 | +68% | 55.6% | 55.6% | 53.4% |
| **2022** | **−40%** | **45.4%** | **45.7%** | **52.6%** |
| 2023 | +61% | 56.0% | 56.0% | 51.5% |
| 2024 | +37% | 54.4% | 54.4% | 54.8% |
| 2025 | +64% | 56.0% | 56.0% | 54.9% |

The original v2's accuracy tracks the share of up days every year. That's what always
predicting "up" looks like. The tuned v2 is the only model above 50% in the 2022 crash, but one
year isn't enough to call that an edge.

### Original test: train 2012–2016, test January 2017 (20 days)

| Model | RMSE | MAE | MAPE (%) |
|---|---|---|---|
| LSTM v1 (price-level) | 20.10 | 17.98 | 2.21 |
| Naive persistence | 8.42 | 5.94 | 0.73 |
| LSTM v2 (returns-based, tuned) | 8.57 | 6.21 | 0.77 |

Tuned v2 directional accuracy: 10/20 (50%), p = 0.59. At n = 20, you'd need 15/20 for p < 0.05.

## The story

1. **Built a standard price-level LSTM (v1).** 4 stacked LSTM layers (50 units, dropout 0.2),
   120-day window, trained on Google `Open` prices, with no validation split: the setup most
   tutorials use.
2. **Benchmarked it against naive persistence.** v1 lost badly. On price levels, yesterday's
   price is the strongest predictor, and the deep stack adds error on top. Its result also varies
   a lot between seeds (RMSE of roughly 13–20 across runs).
3. **Reformulated around returns (v2)** to remove the "copy yesterday" shortcut.
4. **Caught the first false signal.** The first v2 (MinMax-scaled returns, 2×LSTM(32)) had a flat
   validation loss from epoch 1 and predicted "up" every day. It had collapsed to predicting the
   average return, and beat the baseline only because January 2017 was a rising month.
5. **Tuned v2 on validation data only.** Grid over scaler, window, units and learning rate (16
   configs × 3 seeds), scored on the last 10% of the training data, with the test set untouched.
   Best: StandardScaler, 60-day window, 2×LSTM(64), lr 3e-4. It stopped predicting "up" every day
   but didn't beat the baseline on the 20 test days.
6. **Tested on 20 years of data.** 20 test days can't separate an edge from luck, so both v2
   versions were retrained on 2005–2017 and tested on 2018–2025, including the 2022 bear market.
   The original v2's apparent edge disappeared once compared with always-up, and it fell apart in
   2022.

## Why this project is here

The point isn't "an LSTM was built". It's the checking: benchmarking against the right
baseline, spotting a model that has collapsed to a constant, tuning without touching the test
set, testing across a full market cycle, and using the right null hypothesis for significance.
Most LSTM stock-prediction projects stop at "53% accuracy" without asking what "always up" would
have scored.

## Structure

- `Stock_Price_Prediction.ipynb` — the full notebook: v1 → naive baseline → v2 returns
  reformulation → tuning → collapse checks → 20-day evaluation → 2005–2025 extended test.
- `tuning_results.csv` — cached v2 tuning grid (48 runs). Set `RUN_TUNING = True` to recompute
  (~15 min on CPU).
- `extended_results.csv` — cached extended-test results (6 models, overall and per year). Set
  `RUN_EXTENDED = True` to recompute (~15 min on CPU).
- `Google_Stock_Price_Train.csv` / `Google_Stock_Price_Test.csv` — original data: 2012–2016
  train, January 2017 test.
- `data/GOOGL_2005_2025.csv` — GOOGL daily prices (split-adjusted), January 2005 – December 2025,
  from Yahoo Finance via `yfinance`.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook Stock_Price_Prediction.ipynb
```

Tested with Python 3.12 and TensorFlow 2.22 / Keras 3.16 (versions pinned in
`requirements.txt`). Fixed seeds and deterministic TensorFlow ops make the results
reproducible.

## Caveats

- Only past `Open`-price returns are used as input. Adding volume, volatility or market-wide data
  is the natural next step.
- One stock. Results may differ for other stocks or indices.
- Tuning used the original 2012–2016 data; the extended test reuses those settings rather than
  re-tuning on 2005–2017.
- The original dataset and v1 architecture come from a well-known Deep Learning RNN course; the
  contributions here are the benchmarking, diagnostics, tuning and extended evaluation.
