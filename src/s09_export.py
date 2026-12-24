# -*- coding: utf-8 -*-
"""Coupling model in a form that needs neither covariates nor the original table -> results/coupling_global_mean.csv

One mean per flux replaces the covariate prediction; the two covariance matrices are refitted to the deviations from it.
"""
import model as M
import numpy as np
import pandas as pd

from common import FLUXES, RESULTS, build, targets

if __name__ == "__main__":
    df, _, _ = build(); Y = targets(df); g = df.study.values
    gm = np.nanmean(Y, 0)
    Sb, Se = M.max_likelihood(Y - gm, g, 150)
    d = pd.concat([pd.DataFrame([gm], index=["mean"], columns=FLUXES), pd.DataFrame(Sb, index=["between " + f for f in FLUXES], columns=FLUXES),
                   pd.DataFrame(Se, index=["within " + f for f in FLUXES], columns=FLUXES)])
    d.to_csv(RESULTS / "coupling_global_mean.csv"); print(d.round(3).to_string())
