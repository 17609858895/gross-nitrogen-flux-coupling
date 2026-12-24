# -*- coding: utf-8 -*-
"""Which covariates the boosted trees use: share of mean |SHAP| by predictor group (three seeds, all quantified records)."""
import model as M
import numpy as np
import pandas as pd

from common import CAT_FEATS, FLUXES, RESULTS, build, targets

GROUPS = {"Climate": ["KC18_MAT", "log_KC18_MAP", "KC18_main", "abs_lat", "log_Elevation"], "Ecosystem": ["Ecosystem", "Biome", "Leaf_grow", "Leaf_long"],
          "Soil C and N": ["log_TOC", "log_TN", "log_C_N"], "Mineral N": ["log_Ammonium", "log_Nitrate"], "Soil pH": ["Soil_pH"],
          "Texture and water": ["Clay_perc", "Silt_perc", "Sand_perc", "Soil_texture_class", "WHC", "WFPS"], "Soil type and depth": ["WRB_rsg", "Soil_horiz", "Bottom_cm", "depth_mid"],
          "Microbial biomass": ["log_MBC", "log_MBN", "log_MBC_N"], "N fertilization": ["N_fertilized"], "Method": ["Study_type", "Approach"]}


def main():
    from catboost import Pool
    df, X, D = build(); Y = targets(df); cols = list(D.columns); Dv = D.values.astype(float)
    base = [c if c in X.columns and c not in CAT_FEATS else next(k for k in CAT_FEATS if c.startswith(k + "_")) for c in cols]
    grp = {v: g for g, vs in GROUPS.items() for v in vs}
    out = {}
    for j, f in enumerate(FLUXES):
        ok = np.isfinite(Y[:, j]); sv = 0
        for s in range(3):
            sv = sv + M.catboost(s).fit(Dv[ok], Y[ok, j]).get_feature_importance(Pool(Dv[ok], Y[ok, j]), type="ShapValues")[:, :-1] / 3
        t = pd.DataFrame(sv, columns=base).T.groupby(level=0).sum().T.abs().mean()
        out[f] = t / t.sum()
    P = pd.DataFrame(out); P.to_csv(RESULTS / "shap_predictors.csv")
    G = P.groupby(grp).sum().loc[list(GROUPS)]; G.to_csv(RESULTS / "shap_groups.csv"); print((100 * G).round(0).to_string())


if __name__ == "__main__":
    main()
