# -*- coding: utf-8 -*-
"""Reference comparisons.

algorithms  twenty regressors and a stacked ensemble on the environmental covariates, for new studies (site-clustered
            folds) and for random rows; the average over algorithms is kept beside the best one
imputers    generic imputation with the other fluxes visible: k nearest neighbours, linear chained equations and chained
            random forests on the raw and on the log scale, same folds as the main design
Usage: python s03_benchmark.py algorithms | imputers | imputers random
"""
import os
import sys
import time

THREADS = int(os.environ.get("GROSSN_THREADS", "1"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import CAT_FEATS, FLUXES, K, RESULTS, build, grouped_folds, r2, random_folds, targets, visible

JOBS = int(os.environ.get("GROSSN_JOBS", "4"))
STACK = ["Ridge", "SVR", "Random forest", "CatBoost"]


def zoo(seed):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor,
                                  RandomForestRegressor)
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Lasso, Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor
    from xgboost import XGBRegressor
    s = seed
    return {
        "Ridge": ("dense", Ridge(alpha=10.0)), "Lasso": ("dense", Lasso(alpha=0.005, max_iter=20000)),
        "Elastic net": ("dense", ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000)), "Bayesian ridge": ("dense", BayesianRidge()),
        "Huber": ("dense", HuberRegressor(alpha=1.0, max_iter=2000)), "PLS": ("dense", PLSRegression(n_components=8)),
        "KNN": ("dense", KNeighborsRegressor(n_neighbors=10, weights="distance")), "SVR": ("dense", SVR(C=3.0, epsilon=0.1)),
        "Kernel ridge": ("dense", KernelRidge(kernel="rbf", alpha=1.0, gamma=0.01)),
        "Gaussian process": ("dense", GaussianProcessRegressor(ConstantKernel(1.0) * RBF(5.0) + WhiteKernel(0.5), normalize_y=True, random_state=s)),
        "MLP": ("dense", MLPRegressor((128, 64), alpha=1e-2, learning_rate_init=2e-3, max_iter=800, early_stopping=True, n_iter_no_change=30, random_state=s)),
        "Decision tree": ("imp", DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=s)),
        "Random forest": ("imp", RandomForestRegressor(500, min_samples_leaf=2, max_features=0.4, n_jobs=THREADS, random_state=s)),
        "Extra trees": ("imp", ExtraTreesRegressor(500, min_samples_leaf=2, max_features=0.5, n_jobs=THREADS, random_state=s)),
        "AdaBoost": ("imp", AdaBoostRegressor(DecisionTreeRegressor(max_depth=5), n_estimators=200, learning_rate=0.5, random_state=s)),
        "GBDT": ("imp", GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, min_samples_leaf=5, random_state=s)),
        "HistGB": ("nan", HistGradientBoostingRegressor(max_iter=400, learning_rate=0.03, max_depth=5, min_samples_leaf=10, l2_regularization=1.0, random_state=s)),
        "XGBoost": ("nan", XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.6, min_child_weight=3,
                                        reg_lambda=2.0, n_jobs=THREADS, random_state=s, verbosity=0)),
        "LightGBM": ("nan", LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=10, subsample=0.8, subsample_freq=1,
                                          colsample_bytree=0.6, reg_lambda=2.0, n_jobs=THREADS, random_state=s, verbose=-1)),
        "CatBoost": ("nan", CatBoostRegressor(iterations=800, learning_rate=0.04, depth=6, l2_leaf_reg=3.0, random_seed=s, thread_count=THREADS, verbose=0,
                                              allow_writing_files=False))}


def fit_predict(X, y, a, b, names, seed):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = [c for c in X if c not in CAT_FEATS]
    cat = ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=5), CAT_FEATS)
    im = lambda: SimpleImputer(strategy="median", add_indicator=True)
    pre = {"dense": ColumnTransformer([("num", Pipeline([("i", im()), ("s", StandardScaler())]), num), cat]),
           "imp": ColumnTransformer([("num", im(), num), cat]), "nan": ColumnTransformer([("num", "passthrough", num), cat])}
    A, B, models, out = {}, {}, zoo(seed), {}
    for n in names:
        kind, est = models[n]
        if kind not in A:
            A[kind] = pre[kind].fit_transform(X.iloc[a]); B[kind] = pre[kind].transform(X.iloc[b])
        out[n] = np.ravel(est.fit(A[kind], y[a]).predict(B[kind]))
    return out


def algorithm_task(j, scheme, rep, fold, tr, te, X, y, g):
    from sklearn.linear_model import LinearRegression
    warn = __import__("warnings"); warn.filterwarnings("ignore")
    seed = 100 * rep + fold
    p = fit_predict(X, y, tr, te, list(zoo(0)), seed)
    Z = np.full((len(tr), len(STACK)), np.nan)
    for _, a, b in (grouped_folds(g[tr], 4, seed) if scheme == "new study" else random_folds(len(tr), 4, seed)):
        q = fit_predict(X.iloc[tr], y[tr], a, b, STACK, seed)
        Z[b] = np.column_stack([q[n] for n in STACK])
    p["Stacking"] = LinearRegression(positive=True).fit(Z, y[tr]).predict(np.column_stack([p[n] for n in STACK]))
    return pd.concat([pd.DataFrame(dict(flux=FLUXES[j], scheme=scheme, rep=rep, model=n, row=te, y=y[te], pred=v)) for n, v in p.items()])


def algorithms():
    df, X, _ = build()
    Y = targets(df)
    tasks = []
    for rep in range(3):
        for j in range(K):
            ok = np.where(np.isfinite(Y[:, j]))[0]
            Xj, y, g = X.iloc[ok].reset_index(drop=True), Y[ok, j], df.cluster.values[ok]
            tasks += [(j, "new study", rep, k, a, b, Xj, y, g) for k, a, b in grouped_folds(g, 5, rep)]
            tasks += [(j, "random rows", rep, k, a, b, Xj, y, g) for k, a, b in random_folds(len(y), 5, rep)]
    if os.environ.get("GROSSN_REVERSE"):          # a second process can start from the end of the list
        tasks = tasks[::-1]
    part = RESULTS / "cache" / "bench"; part.mkdir(exist_ok=True)

    def go(t):
        f = part / f"{FLUXES[t[0]]}_{t[1][:3]}_{t[2]}{t[3]}.parquet"
        if not f.exists():
            algorithm_task(*t).to_parquet(f)
        return f
    t0 = time.time()
    fs = Parallel(JOBS)(delayed(go)(t) for t in tasks)
    d = pd.concat([pd.read_parquet(f) for f in fs])
    # pooled out-of-fold R2 per repeat, then averaged over repeats
    s = d.groupby(["scheme", "model", "flux", "rep"]).apply(lambda v: pd.Series(dict(R2=r2(v.y, v.pred), RMSE=np.sqrt(np.mean((v.y - v.pred) ** 2)))), include_groups=False)
    s = s.groupby(["scheme", "model", "flux"]).mean().reset_index()
    s.to_csv(RESULTS / "benchmark_algorithms.csv", index=False)
    print(s.pivot_table(index="model", columns=["scheme", "flux"], values="R2").round(2).to_string())
    print(s.groupby(["scheme", "model"]).R2.mean().unstack(0).sort_values("new study").round(3).to_string(), round((time.time() - t0) / 60), "min")


def imputer_task(rep, fold, tr, te, D, Y, raw):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.experimental import enable_iterative_imputer  # noqa
    from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
    from sklearn.linear_model import BayesianRidge
    from sklearn.preprocessing import StandardScaler
    seed = 100 * rep + fold
    si = SimpleImputer(strategy="median").fit(D[tr]); A, B = si.transform(D[tr]), si.transform(D[te])
    sc = StandardScaler().fit(A); As, Bs = sc.transform(A), sc.transform(B)
    m, s = np.nanmean(Y[tr], 0), np.nanstd(Y[tr], 0); q = np.sqrt(A.shape[1]); n = A.shape[1]
    rf = lambda: IterativeImputer(RandomForestRegressor(100, min_samples_leaf=3, max_features=0.33, n_jobs=THREADS, random_state=seed), max_iter=4,
                                  random_state=seed, skip_complete=True, tol=1e-2)
    fit = {"Chained random forest, raw scale": (rf().fit(np.hstack([A, raw[tr]])), B, raw[te], lambda v, j: np.log10(np.clip(v, 1e-3, None))),
           "Chained random forest, log scale": (rf().fit(np.hstack([A, Y[tr]])), B, Y[te], lambda v, j: v),
           "Linear chained equations": (IterativeImputer(BayesianRidge(), max_iter=10, random_state=seed, skip_complete=True).fit(np.hstack([As, Y[tr]])), Bs, Y[te], lambda v, j: v),
           "K nearest neighbours": (KNNImputer(n_neighbors=10, weights="distance").fit(np.hstack([As / q, (Y[tr] - m) / s])), Bs / q, (Y[te] - m) / s,
                                    lambda v, j: v * s[j] + m[j])}
    out = []
    for j, f in enumerate(FLUXES):
        ok = np.isfinite(Y[te, j])
        for nm, (est, Bx, Fx, back) in fit.items():
            Z = np.hstack([Bx, Fx]); Z[:, n + np.where(~visible(f))[0]] = np.nan
            out.append(pd.DataFrame(dict(method=nm, flux=f, rep=rep, row=te[ok], y=Y[te][ok, j], pred=back(est.transform(Z)[ok, n + j], j))))
    return pd.concat(out)


def imputers():
    df, _, D = build()
    Y, raw = targets(df), df[FLUXES].values.astype(float)
    D = D.values.astype(float)
    if len(sys.argv) > 2:                         # the same methods on random rows, one repeat
        d = pd.concat(Parallel(JOBS)(delayed(imputer_task)(0, k, a, b, D, Y, raw) for k, a, b in random_folds(len(Y), 5, 0)))
        s = d.groupby(["method", "flux"]).apply(lambda v: r2(v.y, v.pred), include_groups=False).rename("R2").reset_index()
        s.to_csv(RESULTS / "benchmark_imputers_random.csv", index=False)
        print(s.pivot(index="method", columns="flux", values="R2")[FLUXES].assign(mean=lambda t: t.mean(axis=1)).round(3).to_string())
        return
    d = pd.concat(Parallel(JOBS)(delayed(imputer_task)(r, k, a, b, D, Y, raw) for r in range(3) for k, a, b in grouped_folds(df.cluster.values, 5, r)))
    s = d.groupby(["method", "flux", "rep"]).apply(lambda v: r2(v.y, v.pred), include_groups=False).groupby(["method", "flux"]).mean().rename("R2").reset_index()
    s.to_csv(RESULTS / "benchmark_imputers.csv", index=False)
    print(s.pivot(index="method", columns="flux", values="R2")[FLUXES].assign(mean=lambda t: t.mean(axis=1)).round(3).to_string())


if __name__ == "__main__":
    dict(algorithms=algorithms, imputers=imputers)[sys.argv[1]]()
