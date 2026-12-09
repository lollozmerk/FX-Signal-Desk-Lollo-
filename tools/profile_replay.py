"""Profile a short, representative slice of the exact scalp replay path.

This is diagnostic only: it does not produce or alter trading/backtest results.
"""
from __future__ import annotations

import argparse
import cProfile
import pstats
import time

from fxbot.analysis import analyze
from fxbot.data import load_csv, resample
from fxbot.modes import MODES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--bars", type=int, default=120)
    args = ap.parse_args()

    raw = load_csv(args.csv)
    mode = "scalp"
    cfg = MODES[mode]
    base = raw
    htf_full = resample(raw, cfg["htf"]) if cfg["htf"] else None
    htf_bar = {"4h": __import__("pandas").Timedelta(hours=4),
               "1h": __import__("pandas").Timedelta(hours=1),
               "1d": __import__("pandas").Timedelta(days=1)}.get(cfg["htf"])
    import pandas as pd

    count = min(args.bars, max(0, len(base) - 261))
    if count <= 0:
        raise SystemExit("Not enough candles for profiling")
    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    for k in range(260, 260 + count):
        now = base.index[k - 1] + pd.Timedelta(minutes=15)
        if htf_full is not None:
            end = htf_full.index.searchsorted(now - htf_bar, side="right")
            htf = htf_full.iloc[max(0, end - 600):end]
        else:
            htf = None
        analyze("EURUSD", mode, base.iloc[max(0, k - 1500):k], htf,
                cfg["htf_name"], strict=True, min_ratio=0.6, detail=False)
    profiler.disable()
    elapsed = time.perf_counter() - start
    print(f"PROFILED_BARS={count}")
    print(f"TOTAL_SECONDS={elapsed:.3f}")
    print(f"SECONDS_PER_BAR={elapsed / count:.4f}")
    print("\nTOP CUMULATIVE FUNCTIONS")
    pstats.Stats(profiler).strip_dirs().sort_stats("cumtime").print_stats(35)
    print("\nTOP SELF-TIME FUNCTIONS")
    pstats.Stats(profiler).strip_dirs().sort_stats("tottime").print_stats(25)


if __name__ == "__main__":
    main()

# Re-run profiling against the latest indicator and regime optimizations.

# Re-profile with cached NY session-hour conversion.
