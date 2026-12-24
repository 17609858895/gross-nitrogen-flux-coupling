# -*- coding: utf-8 -*-
"""Mean number of training studies at each point of the learning curve -> results/curve_sizes.json"""
import json

import numpy as np

from common import RESULTS, build
from s01_fit_folds import designs

if __name__ == "__main__":
    df, _, _ = build(); s = df.study.values
    n = {}
    for name, _, tr, te in designs(df, ["main", "curve"]):
        n.setdefault("100" if name.startswith("main") else name.split("_")[1], []).append(len(np.unique(s[tr])))
    out = {k: float(np.mean(n[k])) for k in ("25", "50", "75", "100")}
    json.dump(out, open(RESULTS / "curve_sizes.json", "w")); print(out)
