"""Baseline volatility forecasters.

Every model predicts the log of annualized realized volatility over the next
`HORIZON` days. `fit` sees only training rows; `predict` returns one value per
test row, aligned to the test frame's index.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .features import FEATURES, HORIZON, TRADING_DAYS


def smearing(target: np.ndarray, fitted: np.ndarray) -> float:
    """Log-space bias correction (Duan, 1983).

    exp(E[log vol]) understates E[vol^2]^0.5, and QLIKE punishes under-prediction,
    so models trained on log vol add half the log of the mean squared-residual factor.
    """
    resid = np.asarray(target) - np.asarray(fitted)
    return 0.5 * float(np.log(np.mean(np.exp(2 * resid))))


class Naive:
    """Tomorrow's week looks like last week: predict the trailing 5-day realized vol."""

    name = "Naive (last week)"

    def fit(self, train: pd.DataFrame, full: pd.DataFrame) -> "Naive":
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return test["lrv_w"].to_numpy()


class EWMA:
    """RiskMetrics exponentially weighted variance (lambda = 0.94)."""

    name = "EWMA (RiskMetrics)"

    def __init__(self, lam: float = 0.94):
        self.lam = lam

    def fit(self, train: pd.DataFrame, full: pd.DataFrame) -> "EWMA":
        ewm = full.groupby("ticker")["var_d"].transform(
            lambda s: s.ewm(alpha=1 - self.lam, adjust=False).mean()
        )
        self._pred = 0.5 * np.log(ewm * TRADING_DAYS)
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return self._pred.loc[test.index].to_numpy()


class HAR:
    """Heterogeneous Autoregressive model (Corsi, 2009), fit separately per stock.

    log RV(t+1..t+h) = b0 + b1 log RV_d + b2 log RV_w + b3 log RV_m
    """

    name = "HAR-RV"
    cols = ["lrv_d", "lrv_w", "lrv_m"]

    def fit(self, train: pd.DataFrame, full: pd.DataFrame) -> "HAR":
        self.coefs = {}
        for t, sub in train.groupby("ticker"):
            X = np.column_stack([np.ones(len(sub)), sub[self.cols].to_numpy()])
            self.coefs[t] = np.linalg.lstsq(X, sub["target"].to_numpy(), rcond=None)[0]
        self.bias = smearing(train["target"], self.predict(train, correct=False))
        return self

    def predict(self, test: pd.DataFrame, correct: bool = True) -> np.ndarray:
        out = np.empty(len(test))
        for t, idx in test.groupby("ticker").indices.items():
            sub = test.iloc[idx]
            X = np.column_stack([np.ones(len(sub)), sub[self.cols].to_numpy()])
            out[idx] = X @ self.coefs[t]
        return out + (self.bias if correct else 0.0)


class GARCH:
    """GARCH(1,1) with Student-t errors on daily returns, per stock.

    Parameters are estimated on the training window only, then held fixed while
    the filter runs through the test period to produce h-step forecasts.
    """

    name = "GARCH(1,1)"

    def fit(self, train: pd.DataFrame, full: pd.DataFrame) -> "GARCH":
        from arch import arch_model

        train_end = train["date"].max()
        preds = []
        for t, sub in full.groupby("ticker"):
            r = sub.set_index("date")["ret"].dropna() * 100
            am = arch_model(r, vol="GARCH", p=1, q=1, dist="t", mean="Constant")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = am.fit(last_obs=train_end, disp="off")
                fc = res.forecast(horizon=HORIZON, start=train_end, reindex=False)
            var = fc.variance.mean(axis=1) / 100**2
            s = pd.Series(0.5 * np.log(var.to_numpy() * TRADING_DAYS), index=var.index)
            preds.append(sub[["date"]].assign(p=sub["date"].map(s).to_numpy()))
        self._pred = pd.concat(preds)["p"]
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return self._pred.loc[test.index].to_numpy()


class LightGBM:
    """Gradient-boosted trees pooled across all 33 stocks, with sector as a categorical."""

    name = "LightGBM (pooled)"

    def __init__(self, **params):
        self.params = dict(
            n_estimators=600, learning_rate=0.02, num_leaves=31, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            verbose=-1, random_state=0,
        ) | params  # fmt: skip

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[FEATURES].copy()
        X["sector"] = pd.Categorical(df["sector"], categories=self.sectors)
        return X

    def fit(self, train: pd.DataFrame, full: pd.DataFrame) -> "LightGBM":
        import lightgbm as lgb

        self.sectors = sorted(full["sector"].unique())
        self.model = lgb.LGBMRegressor(**self.params)
        # Hold out the final year of the training window to estimate the log-bias
        # correction, since in-sample tree residuals are too optimistic.
        cut = train["date"].max() - pd.DateOffset(years=1)
        early, late = train[train["date"] <= cut], train[train["date"] > cut]
        self.model.fit(self._X(early), early["target"])
        self.bias = smearing(late["target"], self.model.predict(self._X(late)))
        self.model.fit(self._X(train), train["target"])
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._X(test)) + self.bias


BASELINES = [Naive, EWMA, HAR, GARCH, LightGBM]
