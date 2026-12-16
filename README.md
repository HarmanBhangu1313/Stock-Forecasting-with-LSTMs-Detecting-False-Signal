# Financial Time-Series Forecasting — LSTM Stock Price Prediction

A stock forecasting project about checking whether an LSTM actually learns anything. A standard
price-level LSTM is benchmarked against a naive baseline and loses. The task is then reformulated
around returns, tuned on validation data, and tested honestly.

Started from the classic stacked-LSTM RNN course architecture (Google stock dataset); extended
with baseline benchmarking, a returns-based reformulation, hyperparameter tuning, collapse
diagnostics, and directional-accuracy significance testing.

## TL;DR

Price-level LSTM forecasts can look accurate purely because stock prices are highly
autocorrelated day-to-day — a naive "tomorrow = today" baseline is very hard to beat. This
project catches that trap, then shows that the obvious fix (predict returns instead) also
needs checking: the first returns model had quietly collapsed to predicting the average return.

| Model | RMSE | MAE | MAPE (%) |
|---|---|---|---|
| LSTM v1 (price-level) | 20.10 | 17.98 | 2.21 |
| **Naive persistence (baseline)** | **8.42** | **5.94** | **0.73** |
| LSTM v2 (returns-based, tuned) | 8.57 | 6.21 | 0.77 |

*Test set: 20 trading days (January 2017). All numbers come from the committed notebook with
fixed seeds (`SEED = 42`) and deterministic TensorFlow ops.*

- **v1 loses badly to the naive baseline**, with about 2.4× its RMSE.
- **Tuned v2 roughly ties the baseline but doesn't beat it.** It shows a small edge on
  validation data (+3.2% skill vs. predicting the mean return), but that doesn't carry over to
  the test set.
- **Directional accuracy (v2): 50% (10/20)**, one-sided binomial p = 0.59. At n = 20, you'd need
  15/20 correct to reach p < 0.05.
- **Conclusion:** with only past Open-price returns as input, the LSTM finds no usable next-day
  signal on this data.

## The story

1. **Built a standard price-level LSTM.** 4 stacked LSTM layers (50 units each, dropout 0.2),
   120-day lookback window, trained on Google stock `Open` prices for 100 epochs with no
   validation split — the setup most people reach for first.

2. **Benchmarked it against a naive persistence baseline** ("tomorrow's price = today's
   price") before trusting the error numbers.

3. **v1 lost to the baseline.** On price levels the model leans on yesterday's value as its main
   signal, and the deep stack with no validation adds error on top. Its result also varies a lot
   between random seeds (RMSE of roughly 13–20 across runs), another sign it isn't learning a
   stable pattern.

4. **Reformulated around returns:** predict the day-over-day return instead of the price level,
   so the "copy yesterday" shortcut is gone.

5. **Caught a second failure mode.** The first returns model (MinMax-scaled returns,
   2×LSTM(32)) had a flat validation loss from epoch 1 and predicted "up" on almost every day.
   It had collapsed to predicting the average return. Its slight edge over the baseline came
   from the stock's upward drift, not from any learned pattern.

6. **Tuned v2 on validation data only.** Grid over scaler (MinMax vs. Standard), window (20 vs.
   60), units (16 vs. 64) and learning rate (1e-3 vs. 3e-4), 3 seeds each, scored on the last 10%
   of the training data (chronological, test set untouched). The metric is skill vs. predicting
   the training-mean return. StandardScaler clearly beat MinMax. Best config: StandardScaler,
   60-day window, 2×LSTM(64), lr 3e-4.

7. **Evaluated once on the test set.** Rebuilt price predictions from the predicted returns
   (using each day's actual previous price), so all three models are scored on the same metrics.
   Checked directional accuracy with a binomial test.

## Why this project is here

The point isn't "an LSTM was built". It's the checking: benchmarking against the right
baseline, spotting a model that has collapsed to a constant, tuning without touching the test
set, and reporting a negative result as one.

## Structure

- `Stock_Price_Prediction.ipynb` — full notebook: data prep → v1 price-level LSTM → naive
  baseline → diagnosis → v2 returns reformulation → tuning → collapse check → directional
  accuracy and significance → final comparison.
- `tuning_results.csv` — cached results of the v2 tuning grid (48 runs). Set `RUN_TUNING = True`
  in the notebook to recompute (~15 min on CPU).
- `Google_Stock_Price_Train.csv` / `Google_Stock_Price_Test.csv` — 2012–2016 train, January 2017
  test.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook Stock_Price_Prediction.ipynb
```

Tested with Python 3.12 and TensorFlow 2.22 / Keras 3.16 (versions pinned in `requirements.txt`).

## Caveats

- Test set is 20 trading days, so even a real edge would be hard to detect; the results are one
  short window.
- The final v2 model is a single seeded run; tuning results are averaged over 3 seeds.
- Only the `Open` price is used as input.
- Dataset and base architecture originate from a well-known Deep Learning RNN course; the
  contributions here are the benchmarking, diagnostics, tuning, and evaluation built on top.
