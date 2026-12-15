"""Download and cache daily OHLCV data from Yahoo Finance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .universe import MARKET_TICKERS, STOCKS

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
START = "2010-01-01"


def download_prices(
    tickers: list[str] | None = None,
    start: str = START,
    end: str | None = None,
    cache: Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return a long DataFrame with columns date, ticker, open, high, low, close, volume.

    Prices are split- and dividend-adjusted. Results are cached as parquet so
    repeated runs don't hit the network.
    """
    tickers = tickers or STOCKS + MARKET_TICKERS
    cache = cache or DATA_DIR / "prices.parquet"
    if cache.exists() and not refresh:
        df = pd.read_parquet(cache)
        if set(tickers) <= set(df["ticker"].unique()):
            return df[df["ticker"].isin(tickers)].reset_index(drop=True)

    import yfinance as yf

    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False, group_by="ticker"
    )
    frames = []
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            raise RuntimeError(f"No data returned for {t}")
        sub = raw[t].dropna(how="all").rename(columns=str.lower)
        sub = sub[["open", "high", "low", "close", "volume"]].copy()
        sub["ticker"] = t
        frames.append(sub)
    df = pd.concat(frames).rename_axis("date").reset_index()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.dropna(subset=["close"]).sort_values(["ticker", "date"]).reset_index(drop=True)

    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df
