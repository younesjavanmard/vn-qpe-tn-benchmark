"""Figure: product-formula bias of the energy recovered from the Trotterized von Neumann circuit.
(a) |E_Trotter - E_ideal| vs delta t (Heisenberg 4x3, first and second order; molecules at delta t=0.05).
(b) one pointer row, ideal protocol vs Trotterized circuit (Heisenberg)."""
import glob, re, json
import numpy as np
from common import *
import figstyle as FS
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "fig_trotter.pdf")
ex = json.load(open(os.path.join(RES, "exact_reference.json")))
import pickle
CACHE = os.path.join(RES, "trotter_figdata.pkl")
data = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
for f in ([] if data else sorted(glob.glob(os.path.join(RES, "trotter_*.npz")))):
    m = re.match(r"trotter_(\w+?)_dt([\d.]+)_o(\d)\.npz", os.path.basename(f)); name, dt, o = m.group(1), float(m.group(2)), int(m.group(3))
    d = np.load(f); Ei = float(d["E_init"])
    ref = np.load(os.path.join(RES, f"exact_{name}.npz")); lev, lw = ref["levels"], ref["weights"]; sig = lw > 1e-12
    Pe = np.array([[np.sum(lw[sig] * V.fejer(t, lev[sig], x, R)) for x in range(16)] for t in d["ts"]])
    Et = np.median(V.estimate_energy(d["ts"], d["P"], R, Ei - 1.0, Ei))
    Ee = np.median(V.estimate_energy(d["ts"], Pe, R, Ei - 1.0, Ei))
    data[(name, dt, o)] = dict(shift=Et - Ee, ts=d["ts"], P=d["P"], Pe=Pe, err_exact=Ee - ex[name]["E0"])
pickle.dump(data, open(CACHE, "wb"))
json.dump({f"{k[0]}_dt{k[1]}_o{k[2]}": dict(shift=v["shift"], err_exact=v["err_exact"]) for k, v in data.items()},
          open(os.path.join(RES, "trotter_summary.json"), "w"), indent=1)

fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 4.0), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.28))
mk = {1: ("o", "C0", "first order"), 2: ("s", "C3", "second order")}
for o in (1, 2):
    pts = sorted((k[1], abs(v["shift"])) for k, v in data.items() if k[0] == "heisenberg" and k[2] == o)
    x, y = np.array(pts).T
    a.loglog(x, y, marker=mk[o][0], color=mk[o][1], lw=1.2, ms=5, label=rf"Heisenberg $4\times3$, {mk[o][2]}")
xs = np.array([0.005, 0.08]); a.loglog(xs, 0.074 * (xs / 0.05) ** 2 * 0.45, "k--", lw=0.8, label=r"$\propto\delta t^2$")
a.axhline(abs(data[("heisenberg", 0.05, 1)]["err_exact"]), color="0.4", ls=":", lw=1.0)
a.text(0.24, abs(data[("heisenberg", 0.05, 1)]["err_exact"]) * 0.55, r"ideal-protocol error (Heisenberg)", fontsize=8, color="0.3", ha="right", va="top")
for (name, lab, c) in (("H8", r"$\mathrm{H}_8$", "C2"), ("pyridine", r"pyridine", "C1")):
    for o in (1, 2):
        if (name, 0.05, o) in data:
            a.loglog([0.05 * (0.93 if o == 1 else 1.07)], [abs(data[(name, 0.05, o)]["shift"])], marker=mk[o][0], color=c, ls="",
                     ms=6, mfc="none" if o == 2 else c, label=f"{lab} (Ha), order {o}" if True else None)
a.set_xlabel(r"Trotter step $\delta t$"); a.set_ylabel(r"$|E_{\rm Trotter}-E_{\rm ideal}|$")
a.set_xlim(0.005, 0.25); a.set_ylim(3e-7, 30)
a.legend(fontsize=7.5, loc="upper left", frameon=False, ncol=2); a.set_title(r"(a) product-formula bias of the recovered energy", fontsize=11)

x0 = 3; win = (7.65, 8.2)
dI = data[("heisenberg", 0.00625, 2)]; tI = dI["ts"]; m = (tI >= win[0]) & (tI <= win[1])
b.plot(tI[m], dI["Pe"][m, x0], color="k", lw=1.6, label="ideal protocol")
for (dt, o, c, ls) in ((0.05, 1, "C0", "-"), (0.05, 2, "C3", "-"), (0.0125, 2, "C3", "--")):
    d = data[("heisenberg", dt, o)]; m = (d["ts"] >= win[0]) & (d["ts"] <= win[1])
    b.plot(d["ts"][m], d["P"][m, x0], color=c, ls=ls, lw=1.0, label=rf"$\delta t={dt}$, order {o}")
b.set_xlim(*win); b.set_xlabel(r"total evolution time $t$ [$1/J$]"); b.set_ylabel(rf"$P(x={x0};t)$")
b.legend(fontsize=8, loc="upper right", frameon=False); b.set_ylim(0, 1.05)
b.set_title(rf"(b) pointer row $|{x0}\rangle$ near $t=8/J$, Heisenberg $4\times3$", fontsize=11)
fig.savefig(OUT); print("wrote", OUT)
for k, v in sorted(data.items()): print(k, f"shift={v['shift']:+.2e}")
