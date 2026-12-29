"""Fig. 11 (system-pointer entanglement, Heisenberg 4x3): exact S(t) of the ideal protocol (solid) and the coupled
TDVP simulation (dashed) for DMRG inputs chi_DMRG = 2, 20, 32. Same fonts as the stack figures.
usage: python fig_entanglement.py OUT.pdf"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 11,
                     "axes.linewidth": 0.8, "savefig.bbox": "tight"})
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "large")
fig, ax = plt.subplots(figsize=(5.2, 3.3))
for c, col in ((2, "#2ca02c"), (20, "#ff7f0e"), (32, "#1f77b4")):
    d = np.load(f"{R}/heis_chi{c}.npz"); ov = json.load(open(f"{R}/heis_chi{c}.json"))["overlap_gs"]
    ax.plot(d["ts"], d["Sex"], color=col, lw=1.6,
            label=rf"$\chi_{{\rm DMRG}}={c}$, $|\langle\Omega|\psi\rangle|^2={ov:.2f}$" if ov > 1e-3 else
            rf"$\chi_{{\rm DMRG}}={c}$, $|\langle\Omega|\psi\rangle|^2<10^{{-4}}$")
    ax.plot(d["ts"], d["ST"], color=col, lw=1.0, ls=(0, (4, 2)))
ax.axhline(4 * np.log(2), color="0.4", lw=0.7, ls=":")
ax.text(0.15, 4 * np.log(2) - 0.17, r"$r\ln 2$", color="0.3", fontsize=10)
ax.plot([], [], color="k", lw=1.6, label="exact"); ax.plot([], [], color="k", lw=1.0, ls=(0, (4, 2)), label=r"TDVP, $\chi^{\max}_{\rm TDVP}=128$")
ax.set_xlabel(r"evolution time $t$ [$1/J$]"); ax.set_ylabel(r"$S(t)$")
ax.set_xlim(0, 10); ax.set_ylim(0, 3.0)
ax.legend(fontsize=8.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=1.2, handlelength=2.2)
fig.savefig(sys.argv[1])
