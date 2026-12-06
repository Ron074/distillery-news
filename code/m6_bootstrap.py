"""M6 step 4 - how sure is the gain from gating `high`? A ticker-clustered paired bootstrap.

    python code/m6_bootstrap.py --sample data/samples/fnspid_clean_48040_seed42.csv \
        --wrds-dir <your-wrds-pull>

Run m6_downstream.py first: this reads the gated labels it wrote (results/preds_m6_gated.csv) and
checks that its own full-sample fit reproduces m6_downstream.json before resampling anything.

M6 reported the gated student's high-vs-low effect as 73% of the teacher's, against 47% for the
plain student, but compared them through intervals computed separately. The two estimates use the
same headlines and the same prices, so their errors are correlated and separate intervals are the
wrong tool. Here all three label sources are refitted on each resample of *tickers* (whole
companies, with every headline of each, because rows sharing a ticker are correlated), and the
quantities of interest are computed within each resample:

  * gated minus student, in percentage points of |abnormal return|
  * each student arm's share of the teacher's effect
  * teacher minus gated

Null arm: the gated labels shuffled once across rows. Its share of the teacher's effect should have
an interval covering zero; if it does not, the resampling itself is biased.

Reference prices are academically licensed, read from --wrds-dir, never copied into this
repository, and used for validation only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from m1_reproduce import default_results_dir
from m5_downstream import build, design

ARMS = {"teacher": "teacher_materiality", "student": "student_materiality",
        "gated": "student_materiality_gated", "gated_shuffled": "gated_shuffled"}


def high_coef(y: np.ndarray, X: np.ndarray, high_col: int) -> float:
    """The `high` coefficient of an OLS fit; least squares so a rank-deficient resample cannot crash."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(beta[high_col])


def prepare(j: pd.DataFrame) -> dict:
    """Design matrices built once on the full sample; a resample then only picks rows."""
    out = {}
    for arm, col in ARMS.items():
        X, names = design(j, col)
        out[arm] = (X, names.index("high"))
    return out


def bootstrap(j: pd.DataFrame, n_boot: int, seed: int) -> dict:
    y = j["abs_ret"].to_numpy(float)
    mats = prepare(j)
    codes, tickers = pd.factorize(j["ticker"])
    rows_of = [np.flatnonzero(codes == g) for g in range(len(tickers))]
    rng = np.random.default_rng(seed)

    full = {arm: high_coef(y, X, k) for arm, (X, k) in mats.items()}
    draws = {arm: np.empty(n_boot) for arm in mats}
    for b in range(n_boot):
        pick = rng.integers(0, len(rows_of), len(rows_of))
        idx = np.concatenate([rows_of[g] for g in pick])
        for arm, (X, k) in mats.items():
            draws[arm][b] = high_coef(y[idx], X[idx], k)

    def summary(full_value: float, d: np.ndarray) -> dict:
        lo, hi = np.percentile(d, [2.5, 97.5])
        return {"estimate": round(full_value, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
                "boot_se": round(float(d.std(ddof=1)), 4)}

    t, s, g, z = (draws[a] for a in ("teacher", "student", "gated", "gated_shuffled"))
    return {
        "full_sample_high_coef": {a: round(v, 4) for a, v in full.items()},
        "gated_minus_student_pp": {**summary(full["gated"] - full["student"], g - s),
                                   "share_of_resamples_above_zero": round(float((g > s).mean()), 4)},
        "teacher_minus_gated_pp": {**summary(full["teacher"] - full["gated"], t - g),
                                   "share_of_resamples_above_zero": round(float((t > g).mean()), 4)},
        "share_of_teacher_effect": {
            "student": summary(full["student"] / full["teacher"], s / t),
            "gated": summary(full["gated"] / full["teacher"], g / t),
            "gated_shuffled_null": summary(full["gated_shuffled"] / full["teacher"], z / t),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--wrds-dir", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results-dir", type=Path, default=None)
    args = ap.parse_args()
    rd = args.results_dir or default_results_dir()

    gated_path = rd / "preds_m6_gated.csv"
    if not gated_path.exists():
        raise SystemExit(f"{gated_path} missing: run m6_downstream.py first")
    j = build(SimpleNamespace(preds=gated_path, sample=args.sample, wrds_dir=args.wrds_dir,
                              market_adjust=True))
    # The same shuffle as m6_downstream's null arm (fit(..., seed=args.seed)).
    j["gated_shuffled"] = np.random.default_rng(args.seed).permutation(
        j["student_materiality_gated"].to_numpy())

    # Refuse to resample anything unless the full-sample fit is M6's, number for number.
    m6 = json.loads((rd / "m6_downstream.json").read_text(encoding="utf-8"))
    if len(j) != m6["n_joined"] or j["ticker"].nunique() != m6["n_tickers"]:
        raise SystemExit(f"join differs from M6: {len(j):,} rows / {j['ticker'].nunique():,} tickers, "
                         f"M6 had {m6['n_joined']:,} / {m6['n_tickers']:,}")
    y = j["abs_ret"].to_numpy(float)
    check = {"teacher": "teacher", "student": "student", "gated": "student_gated",
             "gated_shuffled": "student_gated_shuffled"}
    for arm, (X, k) in prepare(j).items():
        ours, theirs = round(high_coef(y, X, k), 4), m6["runs"][check[arm]]["terms"]["high"]["coef"]
        if abs(ours - theirs) > 1e-4:
            raise SystemExit(f"{arm}: high coefficient {ours} differs from m6_downstream.json's {theirs}")
    print(f"full-sample fit matches m6_downstream.json ({len(j):,} headlines, "
          f"{j['ticker'].nunique():,} tickers); resampling tickers {args.n_boot:,} times")

    res = bootstrap(j, args.n_boot, args.seed)
    d, sh = res["gated_minus_student_pp"], res["share_of_teacher_effect"]
    print(f"\n  gated - student : {d['estimate']:+.2f} pp, 95% CI [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}], "
          f"above zero in {d['share_of_resamples_above_zero']:.1%} of resamples")
    for arm, r in sh.items():
        print(f"  share of teacher, {arm:20s}: {r['estimate']:.0%}  [{r['ci95'][0]:.0%}, {r['ci95'][1]:.0%}]")

    out = {"milestone": "M6 gated high, paired bootstrap", "measure": "|abnormal return| %, high vs low",
           "resampling": "tickers with replacement (all headlines of each), all arms refitted per resample",
           "interval": "percentile, 95%", "n_boot": args.n_boot, "seed": args.seed,
           "n_joined": int(len(j)), "n_tickers": int(j["ticker"].nunique()), **res}
    path = rd / "m6_bootstrap.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
