"""Stretched N2 (52 qubits) beyond state-vector size (block2, half-time C route, Sec. sec:large).
(a) |E - E_ref| of the DMRG input (open, dashed) and of the pointer readout (filled, solid; r = 4, single-peak fit,
    longest window) against chi_DMRG, at TD-DMRG bond dimension 500; stars: chi_DMRG = 200 at 1000.
    Dotted: |CCSD(T) - E_ref|. Shaded: chemical accuracy.
(b) Readout error against the window T for chi_DMRG = 200 at TD-DMRG bond dimension 500 and 1000
    (C truncated at T and re-analysed with analyze_ct.py).
(c) Pointer distribution P(x;t), r = 4, for chi_DMRG = 50.
Data: results/large/n2_220/whole_qpe, reference results/large/n2_220/whole_ref.json.
usage: python fig_n2.py OUT.pdf [--redo]"""
import sys, os, json, glob, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 10,
                     "axes.linewidth": 0.8, "savefig.bbox": "tight"})
HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.normpath(os.path.join(HERE, "..", "..", "results", "large"))
AN = os.path.join(HERE, "analyze_ct.py")
PY = sys.executable
SYS = [("n2_220", "whole_ref.json", r"N$_2$, 2.2 \AA{} (52)", "#1f77b4", "o"),
]
SYS = [(k, f, l.replace(r"\AA{}", r"$\mathrm{\AA}$"), c, m) for k, f, l, c, m in SYS]


def ana(npz):
    return json.load(open(npz[:-4] + "_analysis.json"))


def truncated(src, T):
    """Copy of run src (npz + json) with C cut at T; analysed once."""
    d = np.load(src); meta = json.load(open(src[:-4] + ".json"))
    n = int(round(T / (d["taus"][1] - d["taus"][0])))
    if n >= len(d["taus"]):
        return None
    os.makedirs(os.path.join(B, "trunc"), exist_ok=True)
    out = os.path.join(B, "trunc", os.path.relpath(src, B).replace("/whole_qpe/", "_")[:-4] + f"_T{T:g}.npz")
    if "--redo" in sys.argv or not os.path.exists(out[:-4] + "_analysis.json"):
        np.savez(out, taus=d["taus"][:n + 1], C_shift=d["C_shift"][:n + 1], E_shift=d["E_shift"])
        meta["T"] = float(d["taus"][n]); json.dump(meta, open(out[:-4] + ".json", "w"))
        subprocess.run([PY, AN, out, "--rs", "4", "--sr", "4"], env=dict(os.environ, OMP_NUM_THREADS="1"),
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out


fig = plt.figure(figsize=(7.06, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.36)
ax = [fig.add_subplot(gs[0, i]) for i in range(2)]
TS = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]
table = []
for key, rf, lab, col, mk in SYS:
    ref = json.load(open(os.path.join(B, key, rf))); Er = ref["E_extrap"]
    runs = {}
    for f in glob.glob(os.path.join(B, key, "whole_qpe", "*_half.npz")):
        a = ana(f); runs[(a["m_in"], a["mte"])] = (f, a)
    m5 = sorted(m for m, te in runs if te == 500)
    dE = [1e3 * abs(runs[(m, 500)][1]["E_in"] - Er) for m in m5]
    e1 = [1e3 * abs(runs[(m, 500)][1]["readout"]["4"]["E_single"] - Er) for m in m5]
    ax[0].semilogy(m5, dE, ls=(0, (3, 2)), color=col, lw=0.9, marker=mk, mfc="white", ms=5)
    ax[0].semilogy(m5, e1, ls="-", color=col, lw=1.1, marker=mk, ms=5, label=lab)
    ax[0].axhline(1e3 * abs(ref["E_ccsd_t"] - Er), color=col, ls=":", lw=0.9)
    for (m, te), (f, a) in sorted(runs.items()):
        table.append((key, m, te, a["T"], a["norm_last"], 1e3 * (a["E_in"] - Er),
                      1e3 * (a["readout"]["4"]["E_single"] - Er), 1e3 * (a["readout"]["6"]["E_single"] - Er)))
        if te == 1000:
            ax[0].semilogy([m], [1e3 * abs(a["readout"]["4"]["E_single"] - Er)], ls="none", marker="*", ms=9,
                           color=col, mec="k", mew=0.4)
    for te, ls in ((500, "-"), (1000, (0, (1, 1)))):
        if (200, te) not in runs:
            continue
        src = runs[(200, te)][0]
        with ThreadPoolExecutor(16) as ex:
            outs = list(ex.map(lambda T: truncated(src, T), TS))
        pts = [(ana(o)["T"], 1e3 * abs(ana(o)["readout"]["4"]["E_single"] - Er)) for o in outs if o]
        pts.append((runs[(200, te)][1]["T"], 1e3 * abs(runs[(200, te)][1]["readout"]["4"]["E_single"] - Er)))
        pts = sorted(set(pts))
        ax[1].semilogy(*zip(*pts), ls=ls, color=col, lw=1.1, marker=mk if te == 500 else "*", ms=4 if te == 500 else 6,
                       label=r"$\chi_{\rm TE}=$" + f"{te}")
    ax[1].axhline(1e3 * abs(runs[(200, 500)][1]["E_in"] - Er), color=col, ls=(0, (3, 2)), lw=0.7)
for a in ax[:2]:
    a.axhspan(1e-2, 1.6, color="0.9", zorder=0)
ax[0].set_xscale("log"); ax[0].set_xlim(40, 250); ax[0].set_xticks([50, 100, 200])
ax[0].set_xticklabels(["50", "100", "200"]); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].set_xlabel(r"$\chi_{\rm DMRG}$"); ax[0].set_ylabel(r"$|E-E_{\rm ref}|$ [mHa]")
ax[0].set_ylim(1, 8000); ax[1].set_ylim(1, 8000)
ax[0].text(240, 165, "CCSD(T)", fontsize=7, color="#1f77b4", ha="right")
ax[0].text(240, 1.15, "chemical accuracy", ha="right", fontsize=7, color="0.4")
from matplotlib.lines import Line2D
ax[0].legend([Line2D([], [], color="#1f77b4", ls=(0, (3, 2)), marker="o", mfc="white", ms=4, lw=0.9),
              Line2D([], [], color="#1f77b4", ls="-", marker="o", ms=4, lw=1.1),
              Line2D([], [], color="#1f77b4", ls="none", marker="*", ms=8, mec="k", mew=0.4)],
             ["DMRG input", r"pointer, $\chi_{\rm TE}=500$", r"pointer, $\chi_{\rm TE}=1000$"],
             fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.02), handlelength=2.0)
ax[1].set_xlabel(r"$T$ [Ha$^{-1}$]"); ax[1].set_xlim(0, 31)
ax[1].legend(fontsize=7, frameon=False, loc="upper right", handlelength=2.2, ncol=1)
for a, l in zip(ax[:2], "ab"):
    a.text(0.04, 0.91, f"({l})", transform=a.transAxes, fontsize=10)
# (c) r = 4 time-resolved pointer distribution for chi_DMRG = 50 (chi_TE = 500), as in Fig. 3
from scipy.interpolate import CubicSpline
import seaborn as sns
sys.path[:0] = [os.path.join(HERE, "..")]
import vnqpe_tn as V  # noqa: E402
axc = fig.add_subplot(gs[0, 2])
ref = json.load(open(os.path.join(B, "n2_220", "whole_ref.json"))); E_REF = ref["E_extrap"]
f = os.path.join(B, "n2_220", "whole_qpe", "whole_Min50_Mte500_dt0.05_half")
d = np.load(f + ".npz"); js = json.load(open(f + ".json"))
r = 4; nx = 2 ** r; gap = 1.25; cols = sns.color_palette("husl", nx)
taus, Cs, Es = d["taus"], d["C_shift"], float(d["E_shift"]); T = float(taus[-1]); E_in = js["E_in"]
E_target = -2 * np.pi * nx * 2.5 / T; E_off = E_in - E_target
sr, si = CubicSpline(taus, Cs.real), CubicSpline(taus, Cs.imag)
def Cf(tau):
    u = np.abs(tau); c = (sr(u) + 1j * si(u)) * np.exp(-1j * (Es - E_off) * u)
    return np.where(tau < 0, np.conj(c), c)
Tp = T * nx / (nx - 1)  # window of analyze_ct.py (E_single)
ts = 0.05 * np.arange(1, int(np.floor(Tp / 0.05 + 1e-9)) + 1); z = np.arange(nx)
P = np.array([V.pointer_distribution(Cf(t * (z[:, None] - z[None, :]) / nx) / nx, r) for t in ts])
rows = V.estimate_energy(ts, P, r, E_target - 1.0, E_target)
tt = np.linspace(ts[0], ts[-1], 6000)
for x in range(nx):
    y0 = -x * gap
    axc.fill_between(ts, y0, y0 + P[:, x], color=cols[x], alpha=0.55, lw=0)
    axc.plot(tt, y0 + V.fejer(tt, rows[x], x, r), color="k", lw=0.35)
    axc.plot([0, Tp], [y0, y0], color=cols[x], lw=0.35)
    if x % 3 == 0:
        axc.text(1.02, y0 + 0.3, rf"$|{x}\rangle$", color=cols[x], transform=axc.get_yaxis_transform(),
                 va="center", ha="left", fontsize=6)
Em = float(np.median(rows)) + E_off
axc.set_yticks([]); axc.spines["left"].set_visible(False)
axc.set_ylim(-(nx - 1) * gap - 0.1, 1.1); axc.set_xlim(0, Tp)
axc.spines["top"].set_visible(False); axc.spines["right"].set_visible(False)
axc.set_xlabel(r"$t$ [Ha$^{-1}$]"); axc.set_ylabel(r"$P(x;t)$", labelpad=2)
E_ro = ana(f + ".npz")["readout"]["4"]["E_single"]  # value of panel (a) and of the text
axc.text(0.5, 1.02, rf"$E^{{\rm init}}_{{\rm DMRG}}={E_in:.4f}$" + "\n" + rf"$E_{{\rm estimated}}={E_ro:.4f}$" + "\n"
         + rf"$E_{{\rm ref}}={E_REF:.4f}$ [Ha]", transform=axc.transAxes, fontsize=7, ha="center", va="bottom",
         linespacing=1.3)
print(f"(c) header {E_in:.5f} {E_ro:.5f} {E_REF:.5f}")
ax[0].text(55, 1e3 * (E_in - E_REF) * 1.03, rf"${1e3 * (E_in - E_REF):.0f}$ mHa", fontsize=7, ha="left", va="bottom")
ax[0].text(54, 1e3 * (E_ro - E_REF) * 0.78, rf"${1e3 * (E_ro - E_REF):.1f}$ mHa", fontsize=7, ha="left", va="top")
axc.text(-0.16, 1.02, "(c)", transform=axc.transAxes, fontsize=10, va="bottom", ha="left")
print(f"(c) median rows {1e3*(Em-E_REF):.2f} mHa, spread {1e3*np.ptp(rows):.2f}")
fig.savefig(sys.argv[1])
print("system chi_in chi_te T norm dE_in[mHa] err_r4[mHa] err_r6[mHa]")
for t in table:
    print("%-6s %4d %5d %5.1f %.4f %9.2f %9.2f %9.2f" % t)
