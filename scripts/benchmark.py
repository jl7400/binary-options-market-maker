"""Runs many sessions and reports win rate, returns and bankruptcies."""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from binmm import random_params  # noqa: E402
from binmm.exchange import run_session  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", type=int, default=24)
    ap.add_argument("--days", type=int, default=40)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--capital", type=float, nargs="+", default=[10.0, 20.0, 40.0])
    ap.add_argument("--rivals", type=float, nargs="+", default=[0.05, 0.10, 0.25])
    ap.add_argument("--informed", type=float, default=0.35,
                    help="fraction of order flow that trades on the true fair value")
    args = ap.parse_args()

    returns: list[float] = []
    wins = bankrupt = total = 0

    for cash in args.capital:
        for i in range(args.sessions):
            seed = args.seed + i
            params = random_params(random.Random(seed))
            result = run_session(
                params, cash, args.rivals, seed=seed,
                days=args.days, informed_fraction=args.informed,
            )
            total += 1
            if result.bankrupt:
                bankrupt += 1
                continue
            returns.append(result.pnl / cash)
            if result.rank == 1:
                wins += 1

    print(f"sessions      : {total}")
    print(f"wins          : {wins} ({wins / total:.0%})")
    print(f"bankruptcies  : {bankrupt}")
    if returns:
        print(f"mean return   : {statistics.mean(returns):+.1%}")
        print(f"median return : {statistics.median(returns):+.1%}")
        print(f"worst return  : {min(returns):+.1%}")


if __name__ == "__main__":
    main()
