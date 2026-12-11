"""Waterfall ('ridge') style of the time-resolved pointer distribution, as in the 2026-05 version of the paper:
overlapping rows, one husl colour per outcome |x>, black one-parameter fits, E_es(x) on the right."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                     "font.size": 11, "axes.linewidth": 0.8, "savefig.bbox": "tight", "savefig.dpi": 300})


def fejer(t, E, x, r):
    a = x + E * t / (2 * np.pi)
    num, den = np.sin(np.pi * a) ** 2, np.sin(np.pi * a / 2 ** r) ** 2
    small = den < 1e-14
    return np.where(small, 1.0, num / (4 ** r * np.where(small, 1.0, den)))


def waterfall(ts, P, rows, header, fname, unit="Ha", t_show=None, trotter_dt=None, offset=0.5,
              figsize=(6.2, 6.4), ndigits=4, E_fmt=None, fit_on_data=False, overlay=None):
    """ts: (T,), P: (T, 2^r), rows: (2^r,) fitted energies. Row |0> on top."""
    nx = P.shape[1]; r = int(np.log2(nx))
    m = ts <= (t_show if t_show else ts[-1]) + 1e-9
    t, Pm = ts[m], P[m]
    tt = t if fit_on_data else np.linspace(t[0], t[-1], 8000)
    cols = sns.color_palette("husl", nx)
    fig, ax = plt.subplots(figsize=figsize)
    for x in range(nx):
        y0 = -x * offset                                  # |0> on top
        z = 2 * x
        ax.fill_between(t, y0, y0 + Pm[:, x], color="white", lw=0, zorder=z)            # occlude rows above
        ax.fill_between(t, y0, y0 + Pm[:, x], color=cols[x], alpha=0.55, lw=0, zorder=z + 0.5)
        ax.plot(tt, y0 + fejer(tt, rows[x], x, r), color="k", lw=0.6, zorder=z + 1)
        ax.plot([t[0], t[-1]], [y0, y0], color=cols[x], lw=0.5, zorder=z + 1)
        if overlay is not None:                           # (ts2, P2): second route, dashed
            t2, P2 = overlay; m2 = t2 <= t[-1] + 1e-9
            ax.plot(t2[m2], y0 + P2[m2, x], color="0.15", lw=0.9, ls=(0, (3, 2)), zorder=z + 1.2)
        ax.text(1.015, y0 + 0.05, rf"$|{x}\rangle$", color=cols[x], transform=ax.get_yaxis_transform(),
                va="bottom", ha="left", fontsize=10)
        lab = (E_fmt or f"{{:.{ndigits}f}}").format(rows[x])
        ax.text(1.10, y0 + 0.05, rf"$E_{{\rm es}}={lab}$", transform=ax.get_yaxis_transform(),
                va="bottom", ha="left", fontsize=9)
    ax.set_xlim(t[0] if t[0] < 0.1 * t[-1] else 0, t[-1])
    ax.set_xlim(0, t[-1])
    ax.set_ylim(-(nx - 1) * offset - 0.05, 1.08)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["0", "1"])
    ax.set_ylabel(r"$P(x)$"); ax.yaxis.set_label_coords(-0.06, 0.93)
    ax.grid(axis="x", ls=":", color="0.5", lw=0.7, zorder=-1)
    u = "J" if unit == "J" else r"{\rm Ha}"
    ax.set_xlabel(rf"total evolution time $t$ [$1/{u}$]")
    if trotter_dt:
        top = ax.secondary_xaxis("top", functions=(lambda s: s / trotter_dt, lambda n: n * trotter_dt))
        top.set_xlabel(r"Trotter steps $n=t/\delta t$")
        ax.set_title(header, fontsize=11, pad=10)
    else:
        ax.set_title(header, fontsize=11)
    fig.savefig(fname); plt.close(fig)
