"""Pointer readout, energy estimates and system-pointer entanglement from a stored autocorrelation function.

Input: npz from hchain_ct.py / mol_ct.py (taus, C_shift, E_shift) + its json (E_ref, E_in, overlap).
C(tau) = exp(-i E_shift tau) C_shift(tau); C_shift is smooth and is interpolated by cubic splines between steps
(the same device as scripts/revision/autocorr_tdvp.py).
For pointer sizes r: rho_p[z,z'](t) = 2^-r C(t(z-z')/2^r), P(x;t) = diag(QFT^dag rho QFT), S_r(t) = -Tr rho ln rho.
Needs C up to tau = t (1 - 2^-r), so t_max(r) = T 2^r / (2^r - 1).
Outputs <name>_analysis.json and <name>_readout.npz next to the input.

usage: python analyze_ct.py RUN.npz [--rs 4,6] [--sr 1,2,3,4,5,6,7,8] [--dt_read 0.05]
"""
import os, sys, json, argparse
import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.join(HERE, "..")
sys.path[:0] = [REV, os.path.join(REV, "revision")]
import vnqpe_tn as V            # noqa: E402
import spectral_fit as SF       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("--rs", default="4,6"); ap.add_argument("--sr", default="1,2,3,4,5,6,7,8")
ap.add_argument("--dt_read", type=float, default=0.05); ap.add_argument("--window", type=float, default=1.0)
a = ap.parse_args()
d = np.load(a.npz)
meta = json.load(open(a.npz[:-4] + ".json"))
taus, Cs, Es = d["taus"], d["C_shift"], float(d["E_shift"])
T = taus[-1]
sr, si = CubicSpline(taus, Cs.real), CubicSpline(taus, Cs.imag)


def C(tau):
    tau = np.asarray(tau, float); s = np.sign(tau); u = np.abs(tau)
    c = (sr(u) + 1j * si(u)) * np.exp(-1j * Es * u)
    return np.where(s < 0, np.conj(c), c)


def rho_p(t, r):
    z = np.arange(2 ** r)
    return C(t * (z[:, None] - z[None, :]) / 2 ** r) / 2 ** r


E_ref, E_in = meta["E_ref"], meta["E_in"]
out = dict(meta, T=float(T), readout={}, entropy={})
save = {}
for r in [int(x) for x in a.rs.split(",")]:
    tmax = T * 2 ** r / (2 ** r - 1)
    ts = a.dt_read * np.arange(1, int(np.floor(tmax / a.dt_read + 1e-9)) + 1)
    P = np.array([V.pointer_distribution(rho_p(t, r), r) for t in ts])
    lo, hi = E_in - a.window, E_in
    e1, rows = SF.single(ts, P, r, lo, hi)
    try:
        em, info = SF.multi(ts, P, r, lo, hi + a.window)
    except (IndexError, ValueError) as err:
        em, info = np.nan, dict(error=str(err))
    out["readout"][str(r)] = dict(t_max=float(ts[-1]), E_single=e1, err_single=e1 - E_ref, spread_single=float(np.ptp(rows)),
                                  E_multi=em, err_multi=em - E_ref, multi=info)
    save[f"ts_r{r}"], save[f"P_r{r}"] = ts, P
    print(f"r={r}: t<={ts[-1]:.2f}  single {1e3 * (e1 - E_ref):+9.3f} m  multi {1e3 * (em - E_ref):+9.3f} m  "
          f"(input {1e3 * (E_in - E_ref):.2f} m, overlap {meta['overlap_gs']:.4f}, w0 fit "
          f"{info.get('w', [np.nan])[0] if info.get('w') else np.nan})", flush=True)
# entanglement S_r(t) on a coarse grid, for every r with full support of the needed tau range
tgrid = np.linspace(0, T, 201)[1:]
for r in [int(x) for x in a.sr.split(",")]:
    S = np.array([V.pointer_entropy(rho_p(t, r)) for t in tgrid])
    out["entropy"][str(r)] = dict(S_final=float(S[-1]), S_max=float(S.max()), S_mean_last_quarter=float(S[-50:].mean()),
                                  bound=float(r * np.log(2)))
    save[f"S_r{r}"] = S
save["tgrid"] = tgrid
print("S_r(T):", {r: round(v["S_final"], 4) for r, v in out["entropy"].items()})
json.dump(out, open(a.npz[:-4] + "_analysis.json", "w"), indent=1, default=float)
np.savez(a.npz[:-4] + "_readout.npz", **save)
