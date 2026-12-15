"""Walk-forward evaluation and forecast-error metrics."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd

from .features import HORIZON


def walk_forward_splits(
    df: pd.DataFrame, first_test_year: int = 2016, horizon: int = HORIZON
) -> Iterator[tuple[int, pd.Index, pd.Index]]:
    """Expanding-window splits, one test block per calendar year.

    Training rows whose target window would overlap the test year are purged
    (the last `horizon` trading days before the test year), so no future
    information leaks into training.
    """
    dates = np.sort(df["date"].unique())
    labeled = df.dropna(subset=["target"])
    for year in range(first_test_year, pd.Timestamp(dates[-1]).year + 1):
        test_start = pd.Timestamp(f"{year}-01-01")
        first_test_pos = np.searchsorted(dates, test_start)
        if first_test_pos >= len(dates):
            break
        purge_from = dates[max(first_test_pos - horizon, 0)]
        train_idx = labeled.index[labeled["date"] < purge_from]
        test_idx = labeled.index[
            (labeled["date"] >= test_start) & (labeled["date"] < pd.Timestamp(f"{year + 1}-01-01"))
        ]
        if len(test_idx):
            yield year, train_idx, test_idx


def metrics(target_logvol: np.ndarray, pred_logvol: np.ndarray) -> dict[str, float]:
    """Forecast accuracy, computed on volatility (not log) where that is the convention.

    QLIKE is the standard loss for variance forecasts: it is robust to noise in
    the realized-volatility proxy (Patton, 2011) and punishes under-prediction
    more than over-prediction. Lower is better.
    """
    y, p = np.asarray(target_logvol), np.asarray(pred_logvol)
    vol, vol_hat = np.exp(y), np.exp(p)
    ratio = vol**2 / vol_hat**2
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        "QLIKE": float(np.mean(ratio - np.log(ratio) - 1)),
        "RMSE_vol": float(np.sqrt(np.mean((vol - vol_hat) ** 2))),
        "MAE_vol": float(np.mean(np.abs(vol - vol_hat))),
        "R2_logvol": float(1 - ss_res / ss_tot),
    }


def run_walk_forward(
    df: pd.DataFrame, model_classes: list, first_test_year: int = 2016, verbose: bool = True
) -> pd.DataFrame:
    """Fit every model on each expanding window; return out-of-sample predictions.

    Output columns: date, ticker, sector, target, plus one column per model.
    """
    pieces = []
    for year, tr, te in walk_forward_splits(df, first_test_year):
        train, test = df.loc[tr], df.loc[te]
        block = test[["date", "ticker", "sector", "target"]].copy()
        for cls in model_classes:
            m = cls().fit(train, df)
            block[m.name] = m.predict(test)
        pieces.append(block)
        if verbose:
            print(f"  {year}: train={len(tr):,} rows, test={len(te):,} rows")
    return pd.concat(pieces).sort_values(["date", "ticker"]).reset_index(drop=True)


def score_table(preds: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Metrics for every model column, overall or grouped (e.g. by='sector')."""
    models = [c for c in preds.columns if c not in {"date", "ticker", "sector", "target", "year"}]
    groups = [("All", preds)] if by is None else list(preds.groupby(by))
    rows = []
    for key, g in groups:
        for m in models:
            rows.append({"group": key, "model": m, **metrics(g["target"], g[m])})
    return pd.DataFrame(rows)
