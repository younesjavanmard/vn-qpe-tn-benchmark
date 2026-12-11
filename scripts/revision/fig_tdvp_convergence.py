"""TDVP convergence for the Heisenberg 4x3 benchmark against the exact ideal-protocol distribution.
(a) max_x |P_TN(x;t) - P_exact(x;t)| vs t; (b) TDVP part of the energy error vs chi_max."""
import json, numpy as np
from common import *
import figstyle as FS
import matplotlib.pyplot as plt
OUT = sys.argv[1]
ex = json.load(open(os.path.join(RES, "exact_reference.json")))["heisenberg"]; E0 = ex["E0"]
ref = np.load(os.path.join(RES, "exact_heisenberg.npz")); lev, lw = ref["levels"], ref["weights"]; sig = lw > 1e-12
runs = [("64", os.path.join(RES, "tdvp_heisenberg_chi64_dt0.05_presat.npz"), "C0", "-"),
        ("128", os.path.join(ROOT, "results", "heisenberg_presaturated.npz"), "C3", "-"),
        ("256", os.path.join(RES, "tdvp_heisenberg_chi256_dt0.05_presat.npz"), "C2", "-"),
        ("128 std", os.path.join(ROOT, "results", "heisenberg_standard.npz"), "C3", "--")]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.8), gridspec_kw=dict(width_ratios=[1.4, 1], wspace=0.3))
res = {}
for lab, f, c, ls in runs:
    d = np.load(f, allow_pickle=True); ts, P = d["ts"], d["P"]
    Pe = np.array([[np.sum(lw[sig] * V.fejer(t, lev[sig], x, 4)) for x in range(16)] for t in ts])
    Ei = ex["E_init"]
    e_tn = np.median(V.estimate_energy(ts, P, 4, Ei - 1, Ei)); e_ex = np.median(V.estimate_energy(ts, Pe, 4, Ei - 1, Ei))
    res[lab] = dict(tdvp_part=float(e_tn - e_ex), total=float(e_tn - E0), maxdP=float(np.abs(P - Pe).max()))
    txt = rf"$\chi^{{\max}}={lab.split()[0]}$" + (" (no saturation)" if "std" in lab else "")
    a.semilogy(ts, np.maximum(np.abs(P - Pe).max(1), 1e-7), color=c, ls=ls, lw=1.1, label=txt)
a.set_xlabel(r"evolution time $t$ [$1/J$]"); a.set_ylabel(r"$\max_x|P_{\rm TN}(x;t)-P_{\rm exact}(x;t)|$")
a.set_xlim(0, 10); a.set_ylim(1e-7, 1); a.legend(fontsize=8.5, frameon=False, loc="lower right", ncol=2)
a.set_title(r"(a) pointer distribution, Heisenberg $4\times3$", fontsize=11)
chis = [64, 128, 256]; y = [abs(res[str(c)]["tdvp_part"]) for c in chis]
b.loglog(chis, y, "o-", color="k", ms=5, label="TDVP part of the error")
b.axhline(abs(ex["exact_protocol"]["err"]) if isinstance(ex.get("exact_protocol"), dict) and "err" in ex["exact_protocol"] else 2.88e-3,
          color="0.4", ls=":", lw=1.0)
b.text(150, 2.88e-3 * 0.7, "ideal-protocol error", fontsize=8.5, color="0.3", va="top")
b.plot([128], [abs(res["128 std"]["tdvp_part"])], "s", mfc="none", color="C3", ms=6, label="no saturation")
b.set_xticks(chis); b.set_xticklabels([str(c) for c in chis]); b.minorticks_off()
b.set_xlabel(r"$\chi^{\max}_{\rm TDVP}$"); b.set_ylabel(r"$|E_{\rm TN}-E_{\rm exact\ protocol}|$ [$J$]")
b.legend(fontsize=8.5, frameon=False, loc="lower left"); b.set_title(r"(b) recovered energy", fontsize=11)
fig.savefig(OUT); json.dump(res, open(os.path.join(RES, "tdvp_convergence.json"), "w"), indent=1); print(res)
