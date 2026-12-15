"""Step 1: download data, build features, run walk-forward baselines, save results.

Usage:  python scripts/run_baselines.py [--refresh]
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volfc.data import download_prices  # noqa: E402
from volfc.evaluate import run_walk_forward, score_table  # noqa: E402
from volfc.features import build_features  # noqa: E402
from volfc.models import BASELINES  # noqa: E402

REPORTS = ROOT / "reports"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download prices")
    ap.add_argument("--first-test-year", type=int, default=2016)
    args = ap.parse_args()

    t0 = time.time()
    prices = download_prices(refresh=args.refresh)
    print(f"Prices: {prices['ticker'].nunique()} tickers, "
          f"{prices['date'].min():%Y-%m-%d} to {prices['date'].max():%Y-%m-%d}")

    feats = build_features(prices)
    feats.to_parquet(ROOT / "data" / "features.parquet", index=False)
    print(f"Features: {len(feats):,} rows x {feats.shape[1]} cols")

    print("Walk-forward:")
    preds = run_walk_forward(feats, BASELINES, first_test_year=args.first_test_year)
    REPORTS.mkdir(exist_ok=True)
    preds.to_parquet(REPORTS / "baseline_predictions.parquet", index=False)

    overall = score_table(preds).drop(columns="group").sort_values("QLIKE")
    by_sector = score_table(preds, by="sector")
    overall.to_csv(REPORTS / "baseline_scores.csv", index=False)
    by_sector.to_csv(REPORTS / "baseline_scores_by_sector.csv", index=False)

    print("\nOut-of-sample scores (lower QLIKE / RMSE is better):")
    print(overall.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nQLIKE by sector:")
    print(by_sector.pivot(index="group", columns="model", values="QLIKE")
          .round(4).to_string())
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
