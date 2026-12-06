"""M3 seed variance - how much of the reported score is one random seed?

    python code/m3_seeds.py

Reads results/m3_3head.json (seed 42, the reported run) and every results/m3_3head_seed<N>.json
written by the seed cell in m3_colab.ipynb, checks they share one config and one test split, and
writes results/m3_seed_variance.md: per head, accuracy and macro-F1 for each seed, with the mean,
the standard deviation across seeds and the range, plus `high` recall and precision.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from m1_reproduce import default_results_dir

SAME = ("encoder", "labels_tag", "epochs", "n_train", "n_val", "n_test", "near_duplicates_dropped")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=None)
    rd = ap.parse_args().results_dir or default_results_dir()

    runs = {42: json.loads((rd / "m3_3head.json").read_text(encoding="utf-8"))}
    for f in sorted(rd.glob("m3_3head_seed*.json")):
        seed = int(re.search(r"seed(\d+)", f.name).group(1))
        runs[seed] = json.loads(f.read_text(encoding="utf-8"))
    if len(runs) < 2:
        raise SystemExit("no m3_3head_seed*.json in results/: run the seed cell in m3_colab.ipynb first")

    ref = runs[42]
    for seed, r in runs.items():
        if r["seed"] != seed:
            raise SystemExit(f"m3_3head_seed{seed}.json records seed {r['seed']}")
        bad = [k for k in SAME if r[k] != ref[k]]
        if bad or r.get("null_test") or r["heads"] != ref["heads"]:
            raise SystemExit(f"seed {seed} differs from the reported run in {bad or 'heads/null_test'}")

    seeds = sorted(runs)
    heads = ref["heads"]
    lines = ["# M3 - seed variance", "",
             f"The reported student (seed 42) retrained at the identical config with seeds "
             f"{', '.join(str(s) for s in seeds if s != 42)}: same {ref['n_train']:,} training rows, "
             f"same {ref['n_test']:,}-headline test split (2019 onward), same {ref['epochs']} epochs. "
             f"Only the random state changes (weight initialisation of the heads, batch order, dropout). "
             f"Standard deviation is across seeds (n - 1).", "",
             "| head | metric | " + " | ".join(f"seed {s}" for s in seeds) + " | mean | sd | range |",
             "|---|---|" + "---|" * (len(seeds) + 3)]

    def row(name: str, metric: str, vals: list[float]) -> str:
        v = np.array(vals)
        return (f"| {name} | {metric} | " + " | ".join(f"{x:.4f}" for x in v) +
                f" | **{v.mean():.4f}** | {v.std(ddof=1):.4f} | {v.max() - v.min():.4f} |")

    for h in heads:
        lines.append(row(f"`{h}`", "accuracy", [runs[s]["test"][h]["accuracy"] for s in seeds]))
        lines.append(row(f"`{h}`", "macro-F1", [runs[s]["test"][h]["macro_f1"] for s in seeds]))
    hi = [runs[s]["test"]["materiality"]["per_class"]["high"] for s in seeds]
    lines.append(row("`high` tier", "recall", [c["recall"] for c in hi]))
    lines.append(row("`high` tier", "precision", [c["precision"] for c in hi]))

    cat = np.array([runs[s]["test"]["category"]["accuracy"] for s in seeds])
    lines += ["", f"Category accuracy across seeds: mean {cat.mean():.3f}, sd {cat.std(ddof=1):.3f}. "
              f"The reported 0.861 is seed 42's value, "
              f"{(cat[seeds.index(42)] - cat.mean()) / cat.std(ddof=1):+.1f} sd from the mean. "
              f"With only {len(seeds)} seeds the sd itself is rough; read it as the scale of run-to-run "
              f"variation, not a precise figure.", ""]
    out = rd / "m3_seed_variance.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
