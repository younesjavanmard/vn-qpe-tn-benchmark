"""J1-J2 chain (L=40, 44 qubits with the pointer): energy estimates from the composite TDVP run and the
system-only autocorrelation runs, agreement between the routes, cost.  -> results/revision/j1j2_summary.json

usage: python analyze_j1j2.py [tmax]   (tmax: optional truncation of the time window, e.g. for partial checkpoints)
"""
import os, sys, json
import numpy as np
from common import *
import spectral_fit as SF

RES = os.path.join(os.path.dirname(__file__), "../../results/revision")
NAME = "j1j2_L40_J0.3"
ref = json.load(open(os.path.join(RES, f"chain_reference_{NAME}.json")))
E_ref, E_in = ref["E_ref"], ref["E_in"]
tmax = float(sys.argv[1]) if len(sys.argv) > 1 else np.inf

runs = {"composite chi=128": f"tdvp_{NAME}_chi128_dt0.05_presat.npz",
        "autocorr chi=64": f"autocorr_{NAME}_chi64_dt0.05.npz",
        "autocorr chi=128": f"autocorr_{NAME}_chi128_dt0.05.npz"}
out = dict(E_ref=E_ref, E_in=E_in, dE_in=E_in - E_ref, overlap_in=ref["overlap_gs"], wall_ref=ref["wall_ref"],
           statevector_bytes_44q=16 * 2.0 ** 44, statevector_bytes_40q=16 * 2.0 ** 40, runs={})
data = {}
for lab, f in runs.items():
    p = os.path.join(RES, f)
    if not os.path.exists(p):
        print(f"{lab}: missing"); continue
    d = np.load(p, allow_pickle=True)
    ts, P = d["ts"], d["P"]
    m = ts <= tmax + 1e-9
    ts, P = ts[m], P[m]
    data[lab] = (ts, P)
    lo, hi = E_in - 1.0, E_in
    e1, _ = SF.single(ts, P, 4, lo, hi)
    em, info = SF.multi(ts, P, 4, lo, hi + 1.0)
    r = dict(t_max=float(ts[-1]), E_single=e1, err_single=e1 - E_ref, E_multi=em, err_multi=em - E_ref,
             multi=info, S_final=float(d["S"][m][-1]), wall_s=float(d["wall"]), maxrss_gb=float(d["maxrss_gb"]),
             chi_max=int(np.max(d["chi"])))
    out["runs"][lab] = r
    print(f"{lab:18s} t<={ts[-1]:5.2f}  single {e1:.5f} ({e1 - E_ref:+.2e})  multi {em:.5f} ({em - E_ref:+.2e})  "
          f"S={r['S_final']:.3f}  chi={r['chi_max']}  wall={r['wall_s']:.0f}s  mem={r['maxrss_gb']:.2f}GB")

labs = list(data)
for i in range(len(labs)):
    for j in range(i + 1, len(labs)):
        (ta, Pa), (tb, Pb) = data[labs[i]], data[labs[j]]
        # grids may be offset (presaturation step): spline b onto the common range of a
        from scipy.interpolate import CubicSpline
        m = (ta >= tb[0]) & (ta <= tb[-1])
        Pb_i = CubicSpline(tb, Pb, axis=0)(ta[m])
        dP = float(np.max(np.abs(Pa[m] - Pb_i)))
        out[f"maxdP {labs[i]} vs {labs[j]}"] = dP
        print(f"max|dP| {labs[i]} vs {labs[j]} (t<={ta[m][-1]:.2f}): {dP:.2e}")

if np.isinf(tmax):
    json.dump(out, open(os.path.join(RES, "j1j2_summary.json"), "w"), indent=1)
