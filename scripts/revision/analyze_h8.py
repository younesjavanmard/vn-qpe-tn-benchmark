"""H8 (ring segment, chi_DMRG=4 input): coupled TDVP (chi=100, presat) and system-only route vs the exact ideal readout.
-> results/revision/h8_summary.json"""
import os, json, numpy as np
from common import *
import spectral_fit as SF

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results/revision")
ex = json.load(open(os.path.join(RES, "exact_reference.json")))["H8"]
ref = np.load(os.path.join(RES, "exact_H8.npz")); lev, lw = ref["levels"], ref["weights"]; sig = lw > 1e-12
E0, Ei = float(lev[0]), ex["E_init"]
Pex = lambda ts: np.array([[np.sum(lw[sig] * V.fejer(t, lev[sig], x, R)) for x in range(2 ** R)] for t in ts])
out = dict(E0=E0, E_init=Ei, overlap=ex["overlap_gs"], runs={})
for lab, f in [("coupled chi=100", "tdvp_H8_chi100_dt0.05_presat.npz"), ("system chi=64", "autocorr_H8_chi64_dt0.05.npz")]:
    d = np.load(os.path.join(RES, f)); ts, P = d["ts"], d["P"]; Pe = Pex(ts)
    assert abs(float(d["E_init"]) - Ei) < 1e-8, (float(d["E_init"]), Ei)
    lo, hi = Ei - 1.0, Ei
    s_tn, s_ex = SF.single(ts, P, R, lo, hi)[0], SF.single(ts, Pe, R, lo, hi)[0]
    m_tn, m_ex = SF.multi(ts, P, R, lo, hi + 1.0), SF.multi(ts, Pe, R, lo, hi + 1.0)
    r = dict(t_max=float(ts[-1]), max_dP=float(np.abs(P - Pe).max()),
             single_tn=s_tn - E0, single_exact=s_ex - E0, single_tdvp_part=s_tn - s_ex,
             multi_tn=m_tn[0] - E0, multi_exact=m_ex[0] - E0, multi_tdvp_part=m_tn[0] - m_ex[0], multi_w=m_tn[1].get("w"),
             S_final=float(d["S"][-1]), wall_s=float(d["wall"]), maxrss_gb=float(d["maxrss_gb"]))
    out["runs"][lab] = r
    print(lab, {k: (f"{v:.2e}" if isinstance(v, float) else v) for k, v in r.items()})
json.dump(out, open(os.path.join(RES, "h8_summary.json"), "w"), indent=1)
