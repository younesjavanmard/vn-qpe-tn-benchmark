"""Head-to-head on H16 (32 system qubits + r = 4 pointer qubits): pointer distribution from the coupled system-pointer
MPS versus the autocorrelation route, for inputs of different DMRG bond dimension (block2, chi_TDVP = 250, dt = 0.05).
(a) P(x; t = 10) for both routes; (b) S_4(t) for both routes; (c) max_x |P_C - P_coupled|(t).
usage: python fig_h2h.py OUT.pdf"""
import sys, os, glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 10,
                     "axes.linewidth": 0.8, "savefig.bbox": "tight"})
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "large", "coupled")
r = 4; D = 2 ** r
F = np.exp(2j * np.pi * np.outer(np.arange(D), np.arange(D)) / D) / np.sqrt(D)


def readout(rho):
    P = np.real(np.diag(F.conj().T @ rho @ F)); w = np.clip(np.linalg.eigvalsh(rho), 1e-16, None)
    return P, float(-(w * np.log(w)).sum())


runs = []
for m in (4, 8, 16):
    f = f"{R}/H16_R1.50_r4_fr_Min{m}_Mte250.npz" if m == 8 else f"{R}/H16_R1.50_r4_Min{m}_Mte250.npz"
    js = f"{R}/H16_R1.50_r4_fr.json" if m == 8 else f"{R}/H16_R1.50_r4.json"
    if os.path.exists(f):
        runs.append((m, np.load(f), json.load(open(js))["inputs"][str(m)]))
cols = {4: "#d62728", 8: "#ff7f0e", 16: "#1f77b4"}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
x = np.arange(D)
for i, (m, d, inp) in enumerate(runs):
    C = d["C_C"]; dt = float(d["dt"]); taus = dt * np.arange(len(C))

    def Cat(t):
        v = np.interp(abs(t), taus, C.real) + 1j * np.interp(abs(t), taus, C.imag)
        return v if t >= 0 else np.conj(v)
    ts = d["coupled_ts"]; PC, SC = [], []
    for t in ts:
        P, S = readout(np.array([[Cat(t * (z - zp) / D) / D for zp in range(D)] for z in range(D)]))
        PC.append(P); SC.append(S)
    PC = np.array(PC); SC = np.array(SC); PT = d["coupled_P"]; ST = d["coupled_S"]
    lab = rf"$\chi_{{\rm DMRG}}={m}$ ($|\langle\Omega|\psi\rangle|^2={inp['overlap_gs']:.2f}$)"
    if m == min(r_[0] for r_ in runs):          # poorest input: time traces of three outcomes, both routes
        for xo, cx in ((0, "0.2"), (1, "#2ca02c"), (D - 1, "#9467bd")):
            ax[0].semilogy(ts, np.clip(PC[:, xo], 1e-7, None), color=cx, lw=2.4, alpha=0.4)
            ax[0].semilogy(ts, np.clip(PT[:, xo], 1e-7, None), color=cx, lw=0.9, ls=(0, (3, 2)))
            ax[0].text(9.8, max(PC[-1, xo], 1e-7) * 2.2, rf"$x={xo}$", color=cx, fontsize=7.5, va="bottom", ha="right")
        ax[0].set_title(rf"$\chi_{{\rm DMRG}}={m}$: $P(x;t)$", fontsize=8.5)
    ax[1].plot(ts, SC, color=cols[m], lw=1.6, alpha=0.5)
    ax[1].plot(ts, ST, color=cols[m], lw=0.9, ls=(0, (3, 2)))
    ax[1].plot([], [], color=cols[m], lw=1.6, label=lab)
    ax[2].semilogy(ts[1:], np.abs(PC - PT).max(1)[1:] + 1e-16, color=cols[m], lw=1.0)
    print("maxdiff", m, np.abs(PC - PT).max(), "S_end", SC[-1], ST[-1], "dS", np.abs(SC - ST).max())
ax[0].set_ylim(1e-6, 20); ax[0].set_xlim(0, 10); ax[0].set_xlabel(r"$t$ [Ha$^{-1}$]"); ax[0].set_ylabel(r"$P(x;t)$")
ax[1].set_xlabel(r"$t$ [Ha$^{-1}$]"); ax[1].set_ylabel(r"$S_4(t)$")
ax[1].legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0.1, 1.0), handlelength=1.6)
ax[2].set_xlabel(r"$t$ [Ha$^{-1}$]"); ax[2].set_ylabel(r"$\max_x|P_C-P_{\rm coupled}|$"); ax[2].set_ylim(1e-9, 1e-3)
for a, l in zip(ax, "abc"):
    a.text(0.04, 0.06 if l == "a" else 0.9, f"({l})", transform=a.transAxes, fontsize=10)
ax[0].text(0.96, 0.3, "thick: from $C(\\tau)$\ndashed: coupled", transform=ax[0].transAxes, fontsize=7, ha="right", va="bottom")
ax[1].set_ylim(0, 1.45 * max(1e-9, ax[1].get_ylim()[1])); ax[1].set_xlim(0, 10); ax[2].set_xlim(0, 10)
fig.tight_layout(w_pad=0.8)
fig.savefig(sys.argv[1])
for m, d, inp in runs:
    print(m, inp["dE_in"], inp["overlap_gs"], "secs coupled %.0f C %.0f" % (d["coupled_secs"].sum(), d["C_secs"].sum()))
