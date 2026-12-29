"""Pointer distribution at the end of the window on the energy axis, for inputs of decreasing quality, one system per
panel (H24, H32 and the 16x4 cylinder). Markers: r = 6 pointer P(x; T), each bin x placed at E = E_shift - 2 pi x / T;
lines: r -> infinity envelope (2 pi/T) A_T(E) (Fejer-smoothed spectral density) that the bins sample. Log scale, so
that the weight a poor input spreads over excited levels is visible next to the ground-state peak.
usage: python fig_quality.py OUT.pdf"""
import sys, os, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "large")
SYS = [("hchain/H24_R1.50_Min{}_Mte250_dt0.05_half", (16, 8, 4), r"H$_{24}$ (48 qubits)", "Ha", (-0.6, 1.6)),
       ("hchain/H32_R1.50_Min{}_Mte250_dt0.05_half", (32, 8, 4), r"H$_{32}$ (64 qubits)", "Ha", (-0.6, 1.6)),
       ("spin/tri_cyl_16x4_J20.000_Min{}_Mte500_dt0.05_half", (64, 32, 16), r"$16\times4$ cylinder (64 qubits)", "J",
        (-2.0, 5.0))]
cols = ["#1b6ca8", "#3fa37c", "#e07b39"]
r = 6; D = 2 ** r
F = np.exp(2j * np.pi * np.outer(np.arange(D), np.arange(D)) / D) / np.sqrt(D)
fig, axs = plt.subplots(1, 3, figsize=(7.06, 2.7), sharey=True)
for ax, (pat, ms, title, unit, win) in zip(axs, SYS):
    for c, m in zip(cols, ms):
        f = os.path.join(R, pat.format(m)); d = np.load(f + ".npz"); js = json.load(open(f + ".json"))
        taus, Cs, Es = d["taus"], d["C_shift"], float(d["E_shift"]); t = float(taus[-1]); E_ref = js["E_ref"]

        def C(tau):
            u = np.abs(tau); v = np.interp(u, taus, Cs.real) + 1j * np.interp(u, taus, Cs.imag)
            return np.where(tau < 0, np.conj(v), v)
        z = np.arange(D)
        P = np.real(np.diag(F.conj().T @ (C(t * (z[:, None] - z[None, :]) / D) / D) @ F))
        xs = np.where(z < D // 2, z, z - D); Ex = Es - 2 * np.pi * xs / t - E_ref
        Eg = np.linspace(win[0], win[1], 2000)
        tt = np.concatenate([-taus[:0:-1], taus]); wF = 1 - np.abs(tt) / t
        A = np.real(np.exp(1j * np.outer(Eg + E_ref - Es, tt)) @ (wF * C(tt))) * (tt[1] - tt[0]) / (2 * np.pi)
        ax.semilogy(Eg, np.clip(A * 2 * np.pi / t, 1e-6, None), color=c, lw=1.0)
        sel = (Ex > win[0]) & (Ex < win[1])
        ax.semilogy(Ex[sel], np.clip(P[sel], 1e-6, None), ls="none", marker="o", ms=3.5, color=c,
                    label=rf"{m} ({js['overlap_gs']:.2f})")
        ax.axvline(js["E_in"] - E_ref, color=c, ls=":", lw=0.9)
    ax.axvline(0, color="k", ls=(0, (4, 2)), lw=0.8)
    ax.set_xlim(*win); ax.set_ylim(1e-4, 3)
    ax.set_xlabel(rf"$E-E_{{\rm ref}}$ [{unit}]"); ax.set_title(title)
    ax.legend(frameon=False, loc="upper right", title=r"$\chi_{\rm DMRG}$ (weight)", fontsize=7, title_fontsize=7, handletextpad=0.2, borderaxespad=0.2)
axs[0].set_ylabel(r"$P(x;T)$")
for a, l in zip(axs, "abc"):
    a.text(0.03, 0.92, f"({l})", transform=a.transAxes)
fig.tight_layout(w_pad=0.8)
fig.savefig(sys.argv[1])
