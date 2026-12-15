import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from volfc.evaluate import metrics, walk_forward_splits  # noqa: E402
from volfc.features import FEATURES, HORIZON, build_features  # noqa: E402


def fake_prices(n_days=400, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n_days)
    frames = []
    for t in ["AAPL", "XOM", "SPY", "^VIX"]:
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days)))
        open_ = close * np.exp(rng.normal(0, 0.003, n_days))
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, n_days)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, n_days)))
        frames.append(
            pd.DataFrame(
                {"date": dates, "ticker": t, "open": open_, "high": high, "low": low,
                 "close": close, "volume": rng.integers(1_000_000, 2_000_000, n_days)}
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_features_do_not_use_the_future():
    """Changing prices after day T must not change any feature on or before T."""
    p = fake_prices()
    cutoff = p["date"].unique()[300]
    p2 = p.copy()
    p2.loc[p2["date"] > cutoff, ["open", "high", "low", "close"]] *= 3.0
    f1 = build_features(p).set_index(["ticker", "date"])
    f2 = build_features(p2).set_index(["ticker", "date"])
    idx = f1.index[f1.index.get_level_values("date") <= cutoff]
    pd.testing.assert_frame_equal(f1.loc[idx, FEATURES], f2.loc[idx, FEATURES])


def test_target_is_forward_looking():
    f = build_features(fake_prices())
    assert f.groupby("ticker")["target"].apply(lambda s: s.tail(HORIZON).isna().all()).all()


def test_walk_forward_purges_overlap():
    df = build_features(fake_prices(n_days=900))
    all_dates = np.sort(df["date"].unique())
    for year, tr, te in walk_forward_splits(df, first_test_year=2015):
        last_train = df.loc[tr, "date"].max()
        first_test = df.loc[te, "date"].min()
        gap = np.searchsorted(all_dates, first_test) - np.searchsorted(all_dates, last_train)
        assert gap > HORIZON, f"{year}: only {gap} days between train and test"


def test_metrics_perfect_forecast():
    y = np.log(np.array([0.1, 0.2, 0.3]))
    m = metrics(y, y)
    assert m["QLIKE"] == 0 and m["RMSE_vol"] == 0 and m["R2_logvol"] == 1
