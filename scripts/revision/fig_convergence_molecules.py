"""Fig. (convergence with the fitted window) for H8 (rerun: chi_DMRG=4 regenerated input, coupled TDVP chi=100 presat)
and pyridine (published data). Same layout as scripts/make_figures.py.  usage: python fig_convergence_molecules.py OUTDIR"""
import os, sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10})
CHEM = 1.5936e-3
OUT = sys.argv[1]
d = np.load(os.path.join(RES, "tdvp_H8_chi100_dt0.05_presat.npz"))
Pp = np.load(os.path.join(ROOT, "data", "Ps_pyridine_stgo3g.npy"))
sets = {"H8": (d["ts"], d["P"], float(d["E_init"]), json.load(open(os.path.join(RES, "exact_reference.json")))["H8"]["E0"],
               [0.5, 1.5, 2.5, 3.75, 5, 7.5, 10, 12.5, 15, 17.5, 20, 25, 30], "C0"),
        "pyridine": (0.05 * np.arange(1, len(Pp) + 1), Pp, -243.66072968, -243.6967896844996,
                     [2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30], "C1")}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0)); res = {}
for key, (ts, P, Ei, Eref, T_list, c) in sets.items():
    est = np.array([np.median(V.estimate_energy(ts[ts <= T + 1e-9], P[ts <= T + 1e-9], R, Ei - 1.0, Ei)) for T in T_list])
    res[key] = dict(t=T_list, err_mHa=(1e3 * (est - Eref)).tolist())
    lab = r"H$_8$" if key == "H8" else "pyridine"
    axs[0].plot(T_list, est - Eref, "o-", color=c, ms=3.5, label=lab)
    axs[1].semilogy(T_list, np.abs(est - Eref), "o-", color=c, ms=3.5, label=lab)
    print(key, [f"{T}:{e:.2f}" for T, e in zip(T_list, res[key]["err_mHa"])])
axs[0].axhline(0, color="k", lw=0.6)
axs[0].set(xlabel=r"$t$ [1/Ha]", ylabel=r"$E_{\rm estimated}(t)-E_{\rm ref}$ [Ha]")
axs[1].axhspan(1e-4, CHEM, color="purple", alpha=0.12); axs[1].axhline(CHEM, color="purple", lw=0.6, ls="--")
axs[1].text(0.5, CHEM * 1.15, "chemical accuracy", color="purple", fontsize=7)
axs[1].set(xlabel=r"$t$ [1/Ha]", ylabel=r"$|\Delta E|$ [Ha]", ylim=(3e-4, 0.15))
for a in axs:
    a.legend(fontsize=8); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_convergence_molecules.pdf")); plt.close(fig)
json.dump(res, open(os.path.join(RES, "convergence_molecules.json"), "w"), indent=1)
