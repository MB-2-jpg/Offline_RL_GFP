from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

SUPPORT_TOL = 0.02


def summarize(path):
    df = pd.DataFrame(json.loads(pathlib.Path(path).read_text()))
    agg = df.groupby(["layout", "alpha", "variant"]).agg(
        q=("q_actor", "mean"), q_sd=("q_actor", "std"),
        qB=("q_actor_B", "mean"),
        along=("B_along", "mean"), across=("B_across", "mean"),
        supp=("support", "mean"), supp_sd=("support", "std"),
    ).reset_index()
    return df, agg


def beats(agg, cand, layout, alpha):
    sub = agg[(agg.layout == layout) & (agg.alpha == alpha)].set_index("variant")
    c = sub.loc[cand]
    ok = True
    for ref in ("V0", "V1d"):
        r = sub.loc[ref]
        noise = max(c.q_sd, r.q_sd)
        ok &= bool(c.q - r.q > noise)
        ok &= bool(c.supp >= r.supp - SUPPORT_TOL)
    return ok


def verdict(agg):
    cands = sorted(v for v in agg.variant.unique() if v.startswith("Vloc") or v == "Vker")
    rows = []
    for alpha in sorted(agg.alpha.unique()):
        for cand in cands:
            per = {lay: beats(agg, cand, lay, alpha) for lay in sorted(agg.layout.unique())}
            rows.append(dict(alpha=alpha, candidate=cand, **per, all_layouts=all(per.values())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "kalman_metric/results/toy/toy_metrics.json"
    df, agg = summarize(path)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 500)
    print(agg.round(3).to_string(index=False))
    print()
    print(verdict(agg).to_string(index=False))
