# -*- coding: utf-8 -*-
"""Two-level coupling model of the gross N flux vector.

    y_ijk = mu_k(x_ij) + b_jk + e_ijk,   b_j ~ N(0, S_b),   e_ij ~ N(0, S_e)

mu_k : covariate prediction, average of per-flux learners (CatBoost, random forest) and one CatBoost trained on all fluxes
S_b  : 7 x 7 covariance of study effects;  S_e : 7 x 7 covariance among samples of one study
Both covariances are maximum-likelihood estimates from out-of-fold residuals with arbitrary missing entries.
Prediction is the conditional expectation given whatever the new study measured.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from common import K

EYE = np.eye(K)
THREADS = int(os.environ.get("GROSSN_THREADS", "3"))
TRIL = np.tril_indices(K)


def catboost(seed, iters=700, lr=0.04, depth=6):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=3.0, random_seed=seed, thread_count=THREADS,
                             verbose=0, allow_writing_files=False)


def fit_means(D, Y, idx, seed):
    """Train on rows idx; returns predict(D_new) -> dict of n x K matrices."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(D[idx])
    Di = imp.transform(D[idx])
    cbs, rfs, rows, fid, yy = [], [], [], [], []
    for j in range(K):
        ok = np.isfinite(Y[idx, j])
        cbs.append(catboost(seed).fit(D[idx][ok], Y[idx, j][ok]))
        rfs.append(RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.4, n_jobs=THREADS, random_state=seed).fit(Di[ok], Y[idx, j][ok]))
        rows.append(idx[ok]); fid.append(np.full(ok.sum(), j)); yy.append(Y[idx, j][ok])
    rows, fid, yy = map(np.concatenate, (rows, fid, yy))
    pooled = catboost(seed, 1200, 0.05).fit(np.hstack([D[rows], EYE[fid]]), yy)

    def predict(Dn):
        Dni = imp.transform(Dn)
        direct = np.column_stack([0.5 * (cbs[j].predict(Dn) + rfs[j].predict(Dni)) for j in range(K)])
        pool = np.column_stack([pooled.predict(np.hstack([Dn, np.tile(EYE[j], (len(Dn), 1))])) for j in range(K)])
        return dict(direct=direct, pooled=pool, blend=0.5 * (direct + pool))
    return predict


def psd(S, floor=1e-5):
    w, V = np.linalg.eigh((S + S.T) / 2)
    return (V * np.clip(w, floor, None)) @ V.T


def moments(E, g):
    """Method-of-moments start for the two covariances."""
    nb, db, nt, dt = (np.zeros((K, K)) for _ in range(4))
    for s in np.unique(g):
        Eg = E[g == s]
        M = np.isfinite(Eg).astype(float); Z = np.where(M > 0, Eg, 0.0)
        same, ns = Z.T @ Z, M.T @ M
        cross, nc = np.outer(Z.sum(0), Z.sum(0)) - same, np.outer(M.sum(0), M.sum(0)) - ns
        w = np.divide(np.minimum(ns, nc), nc, out=np.zeros((K, K)), where=nc > 0)
        nt += same; dt += ns; nb += cross * w; db += nc * w
    St = np.where(dt > 20, nt / np.maximum(dt, 1), 0.0)
    Sb = psd(np.where(db > 20, nb / np.maximum(db, 1), 0.0), 1e-4)
    return Sb, psd(St - Sb, 1e-4)


def max_likelihood(E, g, iters=80, start=None):
    """ML estimate of (S_b, S_e) from residuals E (n x K, NaN = missing) grouped by study g."""
    Sb, Se = start if start is not None else moments(E, g)
    blocks = []
    for s in np.unique(g):
        Eg = E[g == s]
        i, k = np.where(np.isfinite(Eg))
        if len(i):
            blocks.append((k, (i[:, None] == i[None, :]).astype(float), Eg[i, k], EYE[k]))

    def unpack(t):
        Lb, Le = np.zeros((K, K)), np.zeros((K, K))
        n = len(TRIL[0]); Lb[TRIL] = t[:n]; Le[TRIL] = t[n:]
        return Lb, Le

    def f(t):
        Lb, Le = unpack(t)
        Vb, Ve = Lb @ Lb.T + 1e-5 * EYE, Le @ Le.T + 1e-5 * EYE
        val, Gb, Ge = 0.0, np.zeros((K, K)), np.zeros((K, K))
        for k, same, e, Z in blocks:
            C = Vb[k][:, k] + same * Ve[k][:, k]
            c = cho_factor(C, lower=True, check_finite=False)
            Ci = cho_solve(c, np.eye(len(e)), check_finite=False)
            a = Ci @ e
            val += 0.5 * e @ a + np.log(np.diag(c[0])).sum()
            G = 0.5 * (Ci - np.outer(a, a))
            Gb += Z.T @ G @ Z; Ge += Z.T @ (G * same) @ Z
        return val, np.concatenate([(2 * Gb @ Lb)[TRIL], (2 * Ge @ Le)[TRIL]])

    t0 = np.concatenate([np.linalg.cholesky(Sb + 1e-3 * EYE)[TRIL], np.linalg.cholesky(Se + 1e-3 * EYE)[TRIL]])
    res = minimize(f, t0, jac=True, method="L-BFGS-B", options=dict(maxiter=iters, ftol=1e-9))
    Lb, Le = unpack(res.x)
    return psd(Lb @ Lb.T), psd(Le @ Le.T)


def condition(Sb, Se, E, obs, tgt):
    """Conditional mean and variance of the target residuals of one study given its observed residuals."""
    oi, ok = np.where(obs); ti, tk = np.where(tgt)
    prior = Sb[tk, tk] + Se[tk, tk]
    if len(ti) == 0 or len(oi) == 0:
        return np.zeros(len(ti)), prior
    Coo = Sb[np.ix_(ok, ok)] + (oi[:, None] == oi[None, :]) * Se[np.ix_(ok, ok)]
    Cto = Sb[np.ix_(tk, ok)] + (ti[:, None] == oi[None, :]) * Se[np.ix_(tk, ok)]
    Coo[np.diag_indices_from(Coo)] += 1e-6
    sol = np.linalg.solve(Coo, np.column_stack([E[oi, ok], Cto.T]))
    return Cto @ sol[:, 0], np.clip(prior - np.einsum("ij,ji->i", Cto, sol[:, 1:]), 1e-6, None)


def corr(S):
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)
