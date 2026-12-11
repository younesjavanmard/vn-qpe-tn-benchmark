"""Estimators of the ground-state energy from the time-resolved pointer distribution P(x;t).

single : the paper's estimator; per row x, one-parameter fit of |f(E,x;t)|^2, median over rows.
multi  : joint fit of all rows to a K-component mixture sum_j w_j |f(E_j,x;t)|^2 (referee 1, comment 4):
         (1) non-negative least squares on a coarse energy grid -> candidate peaks,
         (2) non-linear least squares of energies and weights of the K strongest candidates, all rows at once.
         Returns the lowest energy with weight above w_min.
"""
import numpy as np
from scipy.optimize import nnls, least_squares
import vnqpe_tn as V


def design(ts, Es, r):
    nx = 2 ** r
    return np.stack([np.concatenate([V.fejer(ts, E, x, r) for x in range(nx)]) for E in Es], axis=1)


def single(ts, P, r, lo, hi):
    rows = V.estimate_energy(ts, P, r, lo, hi)
    return float(np.median(rows)), rows


def multi(ts, P, r, lo, hi, K=4, w_min=0.02, n_grid=None, sub=4):
    nx = 2 ** r
    tsub, Psub = ts[::sub], P[::sub]
    y = Psub.T.reshape(-1)
    dE = np.pi / ts[-1] / 2
    grid = np.arange(lo, hi + dE, dE) if n_grid is None else np.linspace(lo, hi, n_grid)
    A = design(tsub, grid, r)
    w, _ = nnls(A, y)
    # cluster grid weights into peaks
    idx = np.where(w > 1e-4)[0]
    peaks = []
    for i in idx:
        if peaks and i - peaks[-1][-1] <= 2: peaks[-1].append(i)
        else: peaks.append([i])
    cand = sorted([(w[p].sum(), np.average(grid[p], weights=w[p])) for p in peaks], reverse=True)[:K]
    if not cand:
        return np.nan, dict()
    E0 = np.array([c[1] for c in cand]); w0 = np.array([c[0] for c in cand]); w0 = w0 / w0.sum()
    y_full = P.T.reshape(-1)
    def resid(th):
        k = len(E0); Es, a = th[:k], th[k:]
        ww = np.exp(a) / np.exp(a).sum()
        return design(ts, Es, r) @ ww - y_full
    th0 = np.concatenate([E0, np.log(w0 + 1e-6)])
    res = least_squares(resid, th0, method="trf", x_scale="jac")
    k = len(E0); Es = res.x[:k]; ww = np.exp(res.x[k:]) / np.exp(res.x[k:]).sum()
    order = np.argsort(Es); Es, ww = Es[order], ww[order]
    sig = ww > w_min
    return float(Es[sig][0]), dict(E=Es.tolist(), w=ww.tolist(), cost=float(res.cost))
