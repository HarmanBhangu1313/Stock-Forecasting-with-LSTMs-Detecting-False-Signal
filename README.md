# Financial Time-Series Forecasting — LSTM Stock Price Prediction

A stock price forecasting project built around a diagnosis-and-fix narrative: a standard
price-level LSTM is benchmarked against a naive baseline, found to underperform it, and the
problem is then reformulated to recover real predictive signal.

Started from the classic stacked-LSTM RNN course architecture (Google stock dataset); extended
with baseline benchmarking, a returns-based reformulation, and directional-accuracy evaluation.

## TL;DR

Price-level LSTM forecasts can look accurate purely because stock prices are highly
autocorrelated day-to-day — a naive "tomorrow = today" baseline is deceptively hard to beat.
This project catches that trap with an explicit baseline comparison, diagnoses it, and fixes it
by reformulating the task around returns instead of raw price.

| Model | RMSE | MAE | MAPE (%) |
|---|---|---|---|
| LSTM v1 (price-level) | 13.47 | 11.07 | 1.36 |
| Naive Persistence (baseline) | 8.42 | 5.94 | 0.73 |
| **LSTM v2 (returns-based)** | **8.29** | **5.86** | **0.73** |

- **v1 loses to the naive baseline** — 60% worse RMSE, 85% worse MAPE. A clear, unambiguous
  case of the price-level persistence trap, not a marginal or ambiguous result.
- **v2 beats the naive baseline consistently**, across all three error metrics (~1.4–1.5%
  improvement) — modest, but consistent, which is what makes it look like signal rather than
  noise.
- **Directional accuracy (v2): 55%** vs. a 50% coin-flip reference — directionally positive,
  but **not statistically significant at n=20 test days** (roughly 14/20 correct would be needed
  to clear significance at this sample size). Reported honestly as encouraging, not proven.

## The story

1. **Built a standard price-level LSTM.** 4 stacked LSTM layers (50 units each, dropout 0.2),
   120-day lookback window, trained on Google stock `Open` prices — the architecture most people
   reach for first when learning LSTM forecasting.

2. **Benchmarked it against a naive persistence baseline** before trusting the accuracy numbers —
   literally "predict tomorrow's price = today's price." Most tutorial-style LSTM projects skip
   this check.

3. **Found the model lost to the baseline, badly.** 60% worse RMSE, 85% worse MAPE. Diagnosed as
   a near-persistence failure mode: on price levels, the model was leaning on yesterday's value
   as its dominant signal, and the deep 4-layer stack was overfitting on top of that with no
   validation split in place to catch it.

4. **Reformulated the problem** instead of tuning the same broken setup harder: predict
   day-over-day **returns** rather than absolute price. Returns don't carry the "yesterday's
   price" shortcut that made the naive baseline so hard to beat in the first place.

5. **Rebuilt the pipeline around returns:** new sliding windows over daily returns, a smaller
   2-layer LSTM(32) — a deep network on noisy, lower-signal returns data mostly buys overfitting,
   not accuracy — with `EarlyStopping(monitor='val_loss', restore_best_weights=True)` properly
   wired to a validation split this time.

6. **Reconstructed price-level predictions from the returns model** (using each day's actual
   previous price) to score it on the same RMSE/MAE/MAPE metrics as v1 and the baseline — a fair,
   apples-to-apples final comparison.

7. **Checked directional accuracy** — did the model call up/down moves correctly — since error
   magnitude alone doesn't tell you whether a model has real predictive skill. Reported the
   result (55% vs. 50%) alongside its limitation (not significant at this sample size) rather
   than overselling it.

## Why this project is here

The point isn't "an LSTM was built" — it's the diagnostic process: benchmarking against the
right baseline, recognizing a common trap that catches most people building this exact project,
reformulating rather than re-tuning, and being explicit about what the results do and don't
support statistically.

## Structure

- `Stock_Price_Prediction.ipynb` — full notebook: data prep → v1 price-level LSTM → naive
  baseline comparison → diagnosis → v2 returns-based reformulation → directional accuracy → final
  comparison table.

## Requirements

```
numpy
pandas
matplotlib
scikit-learn
keras / tensorflow
```

## Caveats

- Test set is 20 trading days — small enough that directional-accuracy results should be read as
  suggestive, not conclusive.
- Dataset and base architecture originate from a well-known Deep Learning RNN course; the
  contributions here are the baseline benchmarking, failure diagnosis, and returns-based
  reformulation built on top of it.
