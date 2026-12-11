"""Time-resolved pointer distributions in the waterfall style of the 2026-05 version (figstyle.waterfall).
usage: python make_stack_figs.py OUTDIR [names...]  (heisenberg, pyridine, BH3, H8, j1j2)"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from figstyle import waterfall
OUT = sys.argv[1]; names = sys.argv[2:] or ["heisenberg", "pyridine", "BH3"]
num = json.load(open(os.path.join(ROOT, "results", "figure_numbers.json")))

def head(Ei, Em, lab, Eref, unit):
    u = "J" if unit == "J" else r"{\rm Ha}"
    return (rf"$E^{{\rm init}}_{{\rm DMRG}}={Ei:.4f}$; $E_{{\rm estimated}}={Em:.4f}$; ${lab}={Eref:.4f}$ [${u}$]")

for name in names:
    if name in ("heisenberg", "pyridine"):
        f = {"heisenberg": "Ps_Heisenberg_triangular_4_3.npy", "pyridine": "Ps_pyridine_stgo3g.npy"}[name]
        P = np.load(os.path.join(ROOT, "data", f)); ts = 0.05 * np.arange(1, len(P) + 1); b = num[name]
        rows = np.array(b["rows"]); unit = "J" if name == "heisenberg" else "Ha"
        lab = r"E_{\rm exact}" if name == "heisenberg" else r"E_{\rm ref}"
        waterfall(ts, P, rows, head(b["E_init"], b["E_median"], lab, b["E_ref"], unit), os.path.join(OUT, f"fig_{name}_stack.pdf"),
                  unit=unit, t_show=6.0 if name == "pyridine" else None, trotter_dt=None if name == "heisenberg" else 0.05,
                  fit_on_data=(name == "pyridine"))
    elif name == "BH3":
        P = np.load(os.path.join(ROOT, "data", "Ps_BH3_sto3g.npy")); ts = 0.05 * np.arange(1, len(P) + 1); Ei = -32.48516
        rows = V.estimate_energy(ts, P, R, Ei - 1, Ei)
        waterfall(ts, P, rows, head(Ei, np.median(rows), r"E_{\rm FCI}", -32.50497, "Ha"), os.path.join(OUT, "fig_BH3_stack.pdf"),
                  unit="Ha", t_show=10.0, trotter_dt=0.05, fit_on_data=True)
    elif name == "H8":
        d = np.load(os.path.join(RES, "tdvp_H8_chi100_dt0.05_presat.npz")); ts, P, Ei = d["ts"], d["P"], float(d["E_init"])
        rows = V.estimate_energy(ts, P, R, Ei - 1, Ei)
        E0 = json.load(open(os.path.join(RES, "exact_reference.json")))["H8"]["E0"]
        waterfall(ts, P, rows, head(Ei, np.median(rows), r"E_{\rm FCI}", E0, "Ha"), os.path.join(OUT, "fig_H8_stack.pdf"),
                  unit="Ha", trotter_dt=0.05)
    elif name == "j1j2":
        nm = "j1j2_L40_J0.3"
        d = np.load(os.path.join(RES, f"tdvp_{nm}_chi128_dt0.05_presat.npz")); ts, P, Ei = d["ts"], d["P"], float(d["E_init"])
        a = np.load(os.path.join(RES, f"autocorr_{nm}_chi128_dt0.05.npz"))
        Eref = json.load(open(os.path.join(RES, f"chain_reference_{nm}.json")))["E_ref"]
        rows = V.estimate_energy(ts, P, R, Ei - 1, Ei)
        waterfall(ts, P, rows, head(Ei, np.median(rows), r"E_{\rm DMRG}^{\chi=256}", Eref, "J"),
                  os.path.join(OUT, "fig_j1j2_stack.pdf"), unit="J", overlay=(a["ts"], a["P"]))
    print("done", name, flush=True)
