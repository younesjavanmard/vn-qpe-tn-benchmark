"""Time-resolved pointer figures in one common style (that of the pyridine figure, Fig. 7 of the revision), with taller
rows that do not overlap and a y axis (0 and 1) for every row. Computer Modern fonts throughout (mathtext, no TeX).

usage: python stack_figs.py OUTDIR [heisenberg H8 pyridine BH3 j1j2]
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

REV = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(REV, "scripts"), os.path.join(REV, "scripts", "revision")]
import vnqpe_tn as V   # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 11,
                     "axes.linewidth": 0.8, "savefig.bbox": "tight", "savefig.dpi": 300})
DATA, RES = os.path.join(REV, "data"), os.path.join(REV, "results", "revision")
NUM = json.load(open(os.path.join(REV, "results", "figure_numbers.json")))


def waterfall(ts, P, rows, header, fname, unit="Ha", t_show=None, trotter_dt=None, gap=None, row_in=None,
              fit_on_data=False, overlay=None):
    tall = os.environ.get("STACK_TALL") == "1"      # taller rows for the full-page molecular stacks
    gap = gap or (1.05 if tall else 1.25); row_in = row_in or (0.56 if tall else 0.5)
    nx = P.shape[1]; r = int(np.log2(nx))
    m = ts <= (t_show if t_show else ts[-1]) + 1e-9
    t, Pm = ts[m], P[m]
    tt = t if fit_on_data else np.linspace(t[0], t[-1], 8000)
    cols = sns.color_palette("husl", nx)
    narrow = os.environ.get("STACK_NARROW") == "1"   # one-third-width panels: no per-row estimates, no top axis
    if narrow:
        trotter_dt = None
    fig, ax = plt.subplots(figsize=(3.0, 4.4) if narrow else (6.6, 1.3 + row_in * nx))
    for x in range(nx):
        y0 = -x * gap
        ax.fill_between(t, y0, y0 + Pm[:, x], color=cols[x], alpha=0.55, lw=0)
        ax.plot(tt, y0 + V.fejer(tt, rows[x], x, r), color="k", lw=0.6)
        ax.plot([t[0], t[-1]], [y0, y0], color=cols[x], lw=0.5)
        if overlay is not None:
            t2, P2 = overlay; m2 = t2 <= t[-1] + 1e-9
            ax.plot(t2[m2], y0 + P2[m2, x], color="0.15", lw=0.9, ls=(0, (3, 2)))
        ax.text(1.015, y0 + 0.3, rf"$|{x}\rangle$", color=cols[x], transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=7 if narrow else 11)
        if not narrow: ax.text(1.10, y0 + 0.3, rf"$E_{{\rm es}}={rows[x]:.4f}$", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=9.5)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["0", "1"], fontsize=9)   # axis on the top row only
    ax.tick_params(axis="y", length=3, pad=2)
    ax.set_ylim(-(nx - 1) * gap - 0.1, 1.1)
    ax.set_ylabel(r"$P(x;t)$"); ax.yaxis.set_label_coords(-0.13 if narrow else -0.05, 1 - 0.5 / (nx * gap))
    ax.spines["left"].set_bounds(0, 1)
    ax.set_xlim(0, t[-1])
    ax.grid(axis="x", ls=":", color="0.5", lw=0.7, zorder=-1)
    u = "J" if unit == "J" else r"{\rm Ha}"
    ax.set_xlabel(rf"{'' if narrow else 'total evolution '}time $t$ [$1/{u}$]")
    if trotter_dt:
        top = ax.secondary_xaxis("top", functions=(lambda s: s / trotter_dt, lambda n: n * trotter_dt))
        top.set_xlabel(r"Trotter steps $n=t/\delta t$")
        ax.set_title(header, fontsize=11, pad=10)
    else:
        ax.set_title(header, fontsize=11)
    fig.savefig(fname); plt.close(fig)


def head(Ei, Em, lab, Eref, unit):
    u = "J" if unit == "J" else r"{\rm Ha}"
    if os.environ.get("STACK_NARROW") == "1":
        return rf"$E^{{\rm init}}_{{\rm DMRG}}={Ei:.4f}$" + "\n" + rf"$E_{{\rm estimated}}={Em:.4f}$" + "\n" + rf"${lab}={Eref:.4f}$ [${u}$]"
    return rf"$E^{{\rm init}}_{{\rm DMRG}}={Ei:.4f}$;  $E_{{\rm estimated}}={Em:.4f}$;  ${lab}={Eref:.4f}$ [${u}$]"


OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
for name in sys.argv[2:] or ["heisenberg", "H8", "pyridine", "BH3", "j1j2"]:
    if name in ("heisenberg", "H8", "pyridine"):          # published data and published row estimates
        f = {"heisenberg": "Ps_Heisenberg_triangular_4_3.npy", "H8": "Ps_H8_stgo3g.npy",
             "pyridine": "Ps_pyridine_stgo3g.npy"}[name]
        P = np.load(os.path.join(DATA, f)); ts = 0.05 * np.arange(1, len(P) + 1); b = NUM[name]
        unit = "J" if name == "heisenberg" else "Ha"
        lab = {"heisenberg": r"E_{\rm exact}", "H8": r"E_{\rm FCI}", "pyridine": r"E_{\rm ref}"}[name]
        waterfall(ts, P, np.array(b["rows"]), head(b["E_init"], b["E_median"], lab, b["E_ref"], unit),
                  os.path.join(OUT, f"fig_{name}_stack.pdf"), unit=unit, t_show=6.0 if name == "pyridine" else None,
                  trotter_dt=None if name == "heisenberg" else 0.05, fit_on_data=(name == "pyridine"))
    elif name == "BH3":
        P = np.load(os.path.join(DATA, "Ps_BH3_sto3g.npy")); ts = 0.05 * np.arange(1, len(P) + 1); Ei = -32.48516
        rows = V.estimate_energy(ts, P, 4, Ei - 1, Ei)
        waterfall(ts, P, rows, head(Ei, np.median(rows), r"E_{\rm FCI}", -32.50497, "Ha"),
                  os.path.join(OUT, "fig_BH3_stack.pdf"), unit="Ha", t_show=10.0, trotter_dt=0.05, fit_on_data=True)
    elif name == "j1j2":
        nm = "j1j2_L40_J0.3"
        d = np.load(os.path.join(RES, f"tdvp_{nm}_chi128_dt0.05_presat.npz")); ts, P, Ei = d["ts"], d["P"], float(d["E_init"])
        a = np.load(os.path.join(RES, f"autocorr_{nm}_chi128_dt0.05.npz"))
        Eref = json.load(open(os.path.join(RES, f"chain_reference_{nm}.json")))["E_ref"]
        rows = V.estimate_energy(ts, P, 4, Ei - 1, Ei)
        waterfall(ts, P, rows, head(Ei, np.median(rows), r"E_{\rm DMRG}^{\chi=256}", Eref, "J"),
                  os.path.join(OUT, "fig_j1j2_stack.pdf"), unit="J", overlay=(a["ts"], a["P"]))
    print("done", name, flush=True)
