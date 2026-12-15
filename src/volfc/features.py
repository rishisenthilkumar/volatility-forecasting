"""Turn daily OHLCV into volatility features and the forecasting target.

Everything for row t uses only information available at the close of day t.
The target is the realized volatility over the *next* `horizon` trading days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .universe import TICKER_TO_SECTOR

TRADING_DAYS = 252
HORIZON = 5  # forecast next-week volatility


def daily_variance(df: pd.DataFrame) -> pd.Series:
    """Daily variance proxy: overnight jump squared plus the Garman-Klass range estimator.

    Range-based estimators are far less noisy than squared close-to-close returns
    while staying unbiased for a driftless diffusion.
    """
    o, h, l, c = (np.log(df[k]) for k in ("open", "high", "low", "close"))
    prev_c = c.groupby(df["ticker"]).shift(1)
    overnight = (o - prev_c) ** 2
    gk = 0.5 * (h - l) ** 2 - (2 * np.log(2) - 1) * (c - o) ** 2
    return (overnight + gk).clip(lower=1e-10)


def _ann_logvol(var: pd.Series) -> pd.Series:
    """Daily variance -> log of annualized volatility."""
    return 0.5 * np.log(var * TRADING_DAYS)


def build_features(prices: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Build the modeling table: one row per (ticker, date) for the stocks in the universe."""
    df = prices.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    g = df.groupby("ticker", group_keys=False)

    df["ret"] = g["close"].transform(lambda s: np.log(s).diff())
    df["var_d"] = daily_variance(df)
    g = df.groupby("ticker", group_keys=False)

    # HAR-style realized volatility at daily / weekly / monthly / quarterly scales.
    for name, w in [("d", 1), ("w", 5), ("m", 22), ("q", 66)]:
        df[f"lrv_{name}"] = _ann_logvol(g["var_d"].transform(lambda s: s.rolling(w).mean()))

    # Return features (leverage effect: falling prices raise volatility).
    df["ret_w"] = g["ret"].transform(lambda s: s.rolling(5).sum())
    df["ret_m"] = g["ret"].transform(lambda s: s.rolling(22).sum())
    df["neg_ret_d"] = df["ret"].clip(upper=0)
    df["abs_ret_d"] = df["ret"].abs()
    df["log_vol_ratio"] = np.log(
        (df["volume"] + 1) / (g["volume"].transform(lambda s: s.rolling(22).mean()) + 1)
    )

    # Target: log annualized realized vol over days t+1 .. t+horizon.
    fwd = g["var_d"].transform(lambda s: s.rolling(horizon).mean().shift(-horizon))
    df["target"] = _ann_logvol(fwd)

    # Market-wide context, joined by date.
    mkt = df[df["ticker"] == "SPY"].set_index("date")
    market = pd.DataFrame(
        {"spy_lrv_w": mkt["lrv_w"], "spy_lrv_m": mkt["lrv_m"], "spy_ret_w": mkt["ret_w"]}
    )
    vix = df[df["ticker"] == "^VIX"].set_index("date")["close"]
    market["log_vix"] = np.log(vix / 100)
    market["vix_chg_w"] = np.log(vix).diff(5)

    out = df[df["ticker"].isin(TICKER_TO_SECTOR)].merge(
        market, left_on="date", right_index=True, how="left"
    )
    out["sector"] = out["ticker"].map(TICKER_TO_SECTOR)
    keep = ["date", "ticker", "sector", "ret", "var_d", *FEATURES, "target"]
    out = out[keep].dropna(subset=FEATURES).reset_index(drop=True)
    return out


FEATURES = [
    "lrv_d", "lrv_w", "lrv_m", "lrv_q",
    "ret_w", "ret_m", "neg_ret_d", "abs_ret_d", "log_vol_ratio",
    "spy_lrv_w", "spy_lrv_m", "spy_ret_w", "log_vix", "vix_chg_w",
]  # fmt: skip
