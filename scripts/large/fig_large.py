"""Beyond state-vector size: bond-dimension scans of the ideal pointer readout (autocorrelation route).
(a) hydrogen chains and pyridine: |E - E_ref| of the DMRG input and of the readout (r = 4, multi-component fit)
    against chi_DMRG; (b) the same for the triangular Heisenberg cylinders; (c) pointer entanglement S_4(T)
    against the ground-state infidelity 1 - |<ref|psi>|^2 of the input, all systems.
Systems without results are skipped, so the script can be rerun as runs finish.
usage: python fig_large.py OUT.pdf [--table]"""
import sys, os, json, glob
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 10,
                     "axes.linewidth": 0.8, "savefig.bbox": "tight"})
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "large")
MOL = [("H16", "hchain/H16_R1.50_Min*_Mte250_dt0.05_half", r"H$_{16}$ (32)", "#1f77b4", "o"),
       ("H24", "hchain/H24_R1.50_Min*_Mte250_dt0.05_half", r"H$_{24}$ (48)", "#ff7f0e", "s"),
       ("H32", "hchain/H32_R1.50_Min*_Mte250_dt0.05_half", r"H$_{32}$ (64)", "#2ca02c", "^")]
SPIN = [("8x4", "spin/tri_cyl_8x4_J20.000_Min*_Mte500_dt0.05_half", r"$8\times4$ (32)", "#9467bd", "o"),
        ("12x4", "spin/tri_cyl_12x4_J20.000_Min*_Mte500_dt0.05_half", r"$12\times4$ (48)", "#8c564b", "s"),
        ("16x4", "spin/tri_cyl_16x4_J20.000_Min*_Mte500_dt0.05_half", r"$16\times4$ (64)", "#e377c2", "^")]


def load(pattern):
    rows = []
    for f in glob.glob(os.path.join(R, pattern + "_analysis.json")):
        a = json.load(open(f)); r4 = a["readout"]["4"]
        rows.append(dict(m=a["m_in"], dE=a["dE"], ov=a["overlap_gs"], e1=r4["err_single"], em=r4["err_multi"],
                         w0=(r4["multi"].get("w") or [np.nan])[0], S=a["entropy"]["4"]["S_final"],
                         e1_6=a["readout"]["6"]["err_single"], em_6=a["readout"]["6"]["err_multi"]))
    return sorted(rows, key=lambda x: x["m"])


fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0))
ax = axs.flat
table = []
for k, (systems, unit, scale) in enumerate(((MOL, "mHa", 1e3), (SPIN, "J", 1.0))):
    for key, pat, lab, col, mk in systems:
        rows = load(pat)
        if not rows:
            continue
        m = np.array([x["m"] for x in rows]); dE = scale * np.abs([x["dE"] for x in rows])
        em = scale * np.abs([x["em"] for x in rows])
        ax[k].loglog(m, dE, ls=(0, (3, 2)), color=col, lw=0.9, marker=mk, mfc="white", ms=5)
        ax[k].loglog(m, em, ls="-", color=col, lw=1.1, marker=mk, ms=5, label=lab)
        fill = col if k == 0 else "white"
        ax[2].loglog(m, [max(x["S"], 1e-3) for x in rows], ls="-" if k == 0 else (0, (3, 2)), lw=0.9, color=col,
                     marker=mk, ms=5, mfc=fill, label=lab)
        ax[3].loglog(m, np.clip(1 - np.array([x["ov"] for x in rows]), 1e-4, None), ls="-" if k == 0 else (0, (3, 2)),
                     lw=0.9, color=col, marker=mk, ms=5, mfc=fill)
        table += [(key, x["m"], scale * x["dE"], x["ov"], scale * x["e1"], scale * x["em"], x["w0"],
                   scale * x["e1_6"], scale * x["em_6"], x["S"]) for x in rows]
    ax[k].set_ylabel(r"$|E-E_{\rm ref}|$ [" + unit + "]")
    ax[k].legend(fontsize=7.5, frameon=False, loc="upper right", handlelength=1.8,
                 title="open: input, filled: pointer", title_fontsize=7)
for a in ax:
    a.set_xscale("log"); a.set_xlim(3, 320)
    a.set_xticks([4, 8, 16, 32, 64, 128, 256]); a.set_xticklabels(["4", "8", "16", "32", "64", "128", "256"])
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_xlabel(r"$\chi_{\rm DMRG}$")
ax[0].axhspan(1e-3, 1.6, color="0.9", zorder=0)
ax[0].text(300, 0.5, "chemical accuracy", ha="right", fontsize=7, color="0.4")
ax[0].set_ylim(3e-2, 1e4); ax[1].set_ylim(2e-5, 10)
ax[2].set_ylabel(r"pointer entanglement $S_4(T)$"); ax[2].set_ylim(5e-3, 6)
ax[3].set_ylabel(r"$1-|\langle\Omega|\psi\rangle|^2$"); ax[3].set_ylim(5e-4, 8)
for a, l in zip(ax, "abcd"):
    a.text(0.04, 0.9, f"({l})", transform=a.transAxes, fontsize=10)
fig.tight_layout(h_pad=1.0, w_pad=1.2)
fig.savefig(sys.argv[1])
if "--table" in sys.argv:
    print("system M dE ov err1_r4 errM_r4 w0 err1_r6 errM_r6 S4")
    for t in table:
        print("%-5s %4d %10.4g %6.3f %10.3g %10.3g %5.2f %10.3g %10.3g %5.2f" % t)
