"""System-pointer entanglement beyond state-vector size, as a function of the quality of the DMRG input.
One panel per system: S_4(t) for inputs of increasing chi_DMRG (dark = poorest). Last panel: S_r(T) against the
pointer size r for every input of every system, showing the saturation in r (S_r <= Shannon entropy of the weights).
Data: *_readout.npz written by analyze_ct.py (tgrid, S_r1..S_r8). Systems without results are left empty.
usage: python fig_ent_large.py OUT.pdf"""
import sys, os, glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 10,
                     "axes.linewidth": 0.8, "savefig.bbox": "tight"})
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "large")
SYS = [("hchain/H16_R1.50_Min*_Mte250_dt0.05_half", r"H$_{16}$ (32 qubits)", r"$t$ [Ha$^{-1}$]", "o"),
       ("hchain/H24_R1.50_Min*_Mte250_dt0.05_half", r"H$_{24}$ (48 qubits)", r"$t$ [Ha$^{-1}$]", "s"),
       ("hchain/H32_R1.50_Min*_Mte250_dt0.05_half", r"H$_{32}$ (64 qubits)", r"$t$ [Ha$^{-1}$]", "^"),
       ("spin/tri_cyl_8x4_J20.000_Min*_Mte500_dt0.05_half", r"$8\times4$ cylinder (32)", r"$t$ [$1/J$]", "o"),
       ("spin/tri_cyl_12x4_J20.000_Min*_Mte500_dt0.05_half", r"$12\times4$ cylinder (48)", r"$t$ [$1/J$]", "s"),
       ("spin/tri_cyl_16x4_J20.000_Min*_Mte500_dt0.05_half", r"$16\times4$ cylinder (64)", r"$t$ [$1/J$]", "^")]
cmap = plt.get_cmap("viridis")
fig, axs = plt.subplots(2, 4, figsize=(7.4, 3.9), sharey=True)
for k, (pat, title, xl, mk) in enumerate(SYS):
    ax = axs[k // 3, k % 3]; ax_r = axs[k // 3, 3]
    files = sorted(glob.glob(os.path.join(R, pat + "_readout.npz")),
                   key=lambda f: json.load(open(f.replace("_readout.npz", ".json")))["m_in"])
    for i, f in enumerate(files):
        d = np.load(f); js = json.load(open(f.replace("_readout.npz", ".json")))
        col = cmap(0.1 + 0.75 * i / max(1, len(files) - 1))
        ax.semilogy(d["tgrid"], np.clip(d["S_r4"], 1e-4, None), color=col, lw=1.2,
                    label=rf"{js['m_in']} ({js['overlap_gs']:.2f})")
        Sr = [float(d[f"S_r{r}"][-1]) for r in range(1, 9)]
        ax_r.semilogy(range(1, 9), np.clip(Sr, 1e-4, None), color=col, lw=0.7, marker=mk, ms=3,
                      mfc=col)
    ax.set_title(title, fontsize=8.5)
    ax.set_xlabel(xl, fontsize=9)
    if files:
        ax.legend(fontsize=6, frameon=False, loc="lower right", handlelength=1.2, title=r"$\chi_{\rm DMRG}$ (weight)",
                  title_fontsize=6, labelspacing=0.2)
        ax.set_xlim(0, d["tgrid"][-1])
    else:
        ax.text(0.5, 0.5, "running", transform=ax.transAxes, ha="center", va="center", fontsize=8, color="0.5")
        ax.set_xticks([])
for ax_r, lab in ((axs[0, 3], "hydrogen chains"), (axs[1, 3], "cylinders")):
    ax_r.plot(range(1, 9), np.arange(1, 9) * np.log(2), color="k", ls=":", lw=0.8)
    ax_r.text(2.2, 2.6, r"$r\ln2$", fontsize=8)
    ax_r.set_xlabel(r"pointer qubits $r$", fontsize=9); ax_r.set_title(rf"$S_r(T)$, {lab}", fontsize=8.5)
    ax_r.set_xticks([1, 2, 4, 6, 8]); ax_r.set_xlim(0.7, 8.3)
axs[0, 0].set_ylim(3e-3, 6)
axs[0, 0].set_ylabel(r"$S_4(t)$"); axs[1, 0].set_ylabel(r"$S_4(t)$")
for a, l in zip(axs.flat, "abcdefgh"):
    a.text(0.05, 0.88, f"({l})", transform=a.transAxes, fontsize=9)
fig.tight_layout(h_pad=0.8, w_pad=0.4)
fig.savefig(sys.argv[1])
