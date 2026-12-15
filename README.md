# Forecasting Stock Volatility Across Market Sectors

Can a transformer beat the classic econometric models at forecasting next-week
stock volatility, and does the answer depend on the sector?

This project forecasts the **realized volatility over the next 5 trading days**
for 33 large-cap US stocks, three from each of the 11 GICS sectors, using only
free data. Classic baselines (EWMA, GARCH, HAR-RV), a gradient-boosted tree model
and (next) a time-series transformer are compared under a strict walk-forward
protocol, then turned into a volatility-targeting backtest and an interactive
dashboard.

> Why volatility and not price? Daily returns are close to unpredictable, but
> volatility clusters and mean-reverts, so it can genuinely be forecast. It also
> drives real decisions: position sizing, option pricing and risk limits.

## Status

| Step | What | State |
|---|---|---|
| 1 | Data pipeline, features, baseline models, walk-forward evaluation | ✅ done |
| 2 | Transformer model (PatchTST-style) vs. baselines | ⏳ next |
| 3 | Volatility-targeting backtest, statistical tests, write-up | planned |
| 4 | Streamlit dashboard | planned |

## Results so far (out of sample, 2016 to 2026)

Lower QLIKE is better. QLIKE is the standard loss for volatility forecasts
because it stays reliable when the "true" volatility is itself measured with noise.

| Model | QLIKE | RMSE (vol) | MAE (vol) | R² (log vol) |
|---|---|---|---|---|
| HAR-RV | **0.250** | **0.110** | **0.067** | **0.487** |
| LightGBM (pooled, 14 features + sector) | 0.259 | 0.115 | 0.070 | 0.451 |
| EWMA (RiskMetrics) | 0.281 | 0.118 | 0.072 | 0.440 |
| GARCH(1,1), Student-t | 0.285 | 0.114 | 0.069 | 0.450 |
| Naive (last week's vol) | 0.341 | 0.123 | 0.073 | 0.373 |

Per-sector scores are in `reports/baseline_scores_by_sector.csv`. Utilities and
Real Estate are the easiest sectors to forecast; Communication Services and
Information Technology are the hardest.

**Takeaway:** the simple HAR model, a linear regression on daily, weekly and
monthly realized volatility, is a very strong baseline. A pooled LightGBM with
extra features does not beat it overall, though it comes close and wins in a
couple of sectors. That sets a clear and honest bar for the transformer.

## Method

- **Data:** daily OHLCV from Yahoo Finance via `yfinance`, 2010 to present,
  split- and dividend-adjusted. SPY and the VIX are used as market context.
- **Volatility proxy:** overnight return squared plus the Garman-Klass range
  estimator, which uses the day's high, low, open and close and is much less
  noisy than squared close-to-close returns.
- **Target:** log of annualized realized volatility over days t+1 to t+5.
- **Features (all known at the close of day t):** realized volatility at 1, 5, 22
  and 66 days; weekly and monthly returns; negative and absolute daily returns
  (leverage effect); relative volume; SPY volatility and return; VIX level and
  weekly change; sector.
- **Validation:** expanding window, refit every January, test on the following
  year. The last 5 trading days before each test year are dropped from training
  so no training target overlaps the test period.
- **Log-bias correction:** models trained in log space underpredict on the
  original scale, so a smearing correction (Duan, 1983) is estimated on held-out
  training data.
- **Tests:** `tests/` checks that features never use future prices, that the
  target looks forward, and that the walk-forward purge works.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_baselines.py      # downloads data (cached in data/), about 1 minute
pytest -q
```

## Layout

```
src/volfc/universe.py   stocks and sectors
src/volfc/data.py       download and cache prices
src/volfc/features.py   volatility proxy, features, target
src/volfc/models.py     Naive, EWMA, HAR-RV, GARCH, LightGBM
src/volfc/evaluate.py   walk-forward splits, metrics
scripts/                runnable pipelines
reports/                scores (CSV)
```

## References

- Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility* (HAR-RV)
- Patton (2011), *Volatility forecast comparison using imperfect volatility proxies* (QLIKE)
- Garman & Klass (1980), *On the Estimation of Security Price Volatilities from Historical Data*
- Nie et al. (2023), *A Time Series is Worth 64 Words* (PatchTST)
