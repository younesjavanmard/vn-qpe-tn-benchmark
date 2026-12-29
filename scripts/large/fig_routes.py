"""Autocorrelation route vs coupled system-pointer simulation, Heisenberg 4x3, inputs chi_DMRG = 32, 20, 2.
(a) |C(tau)|: exact (solid) vs system-only TDVP (dashed), one color per input;
(b) max_x |P - P_exact|(t): from C(tau) (solid) vs coupled TDVP (dashed), same colors.
usage: python fig_routes.py OUT.pdf"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 10,
                     "axes.linewidth": 0.8, "savefig.bbox": "tight"})
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "large")
cols = {32: "#1f77b4", 20: "#ff7f0e", 2: "#d62728"}
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
hc = []
for c in (32, 20, 2):
    d = np.load(f"{R}/heis_chi{c}.npz"); js = json.load(open(f"{R}/heis_chi{c}.json"))
    ov = js["overlap_gs"]; dtau = js["ct_route"]["dtau"]; tau = dtau * np.arange(len(d["C"]))
    ax[0].plot(tau, np.abs(d["C_ex"]), color=cols[c], lw=1.6, alpha=0.6)
    ax[0].plot(tau, np.abs(d["C"]), color=cols[c], lw=0.9, ls=(0, (3, 2)))
    ts = d["ts"]
    ax[1].semilogy(ts, np.abs(d["PC"] - d["Pex"]).max(1) + 1e-16, color=cols[c], lw=1.1)
    ax[1].semilogy(ts, np.abs(d["PT"] - d["Pex"]).max(1) + 1e-16, color=cols[c], lw=1.1, ls=(0, (3, 2)))
    w = (f"={ov:.2f}" if ov > 1e-3 else r"<10^{-4}")
    hc.append(Line2D([], [], color=cols[c], lw=1.4, label=rf"$\chi_{{\rm DMRG}}={c}$, $|\langle\Omega|\psi\rangle|^2{w}$"))
ax[0].set_xlabel(r"$\tau$ [$1/J$]"); ax[0].set_ylabel(r"$|C(\tau)|$"); ax[0].set_ylim(0, 1.5); ax[0].set_xlim(0, 10)
ax[1].set_xlabel(r"$t$ [$1/J$]"); ax[1].set_ylabel(r"$\max_x|P-P_{\rm exact}|$"); ax[1].set_ylim(1e-15, 1e2); ax[1].set_xlim(0, 10)
ax[0].legend(handles=hc, fontsize=7, frameon=False, loc="upper right", handlelength=1.6)
ax[0].legend(handles=hc + [Line2D([], [], color="0.3", lw=1.6, alpha=0.6, label="exact"),
                           Line2D([], [], color="0.3", lw=0.9, ls=(0, (3, 2)), label="system-only TDVP")],
             fontsize=6.5, frameon=False, loc="upper right", ncol=2, handlelength=1.6, columnspacing=0.8)
ax[1].legend(handles=[Line2D([], [], color="0.3", lw=1.1, label=r"from $C(\tau)$"),
                      Line2D([], [], color="0.3", lw=1.1, ls=(0, (3, 2)), label=r"coupled, $\chi_{\rm TDVP}^{\max}=128$")],
             fontsize=7, frameon=False, loc="upper right", ncol=2, handlelength=1.8)
for a, l in zip(ax, "ab"):
    a.text(0.03, 0.05 if l == "a" else 0.9, f"({l})", transform=a.transAxes, fontsize=10)
fig.tight_layout(w_pad=1.5)
fig.savefig(sys.argv[1])
