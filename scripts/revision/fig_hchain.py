"""Linear H8 (STO-3G, FCI, tapered to 13 qubits), bond-length scan; exact ideal protocol, t <= 30 Ha^-1, r = 4.
(a) ground-state weight of the DMRG inputs; (b) energy error of single- and multi-component estimators vs CCSD(T)."""
import json, numpy as np
from common import *
import figstyle as FS
import matplotlib.pyplot as plt
OUT = sys.argv[1]
sc = json.load(open(os.path.join(RES, "hchain_scan.json")))
mc = json.load(open(os.path.join(RES, "molecule_character.json")))
Rs = sorted(v["R"] for v in sc.values())
get = lambda R: sc[f"H8chain_R{R}"]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw=dict(wspace=0.28))
cols = {1: "k", 2: "C0", 4: "C2", 8: "C3"}
OUTS = 1e-3   # inputs with no ground-state weight (left the target S_z sector)
for chi in (1, 2, 4, 8):
    y = np.array([get(R)["inputs"][str(chi)]["overlap"] for R in Rs]); ok = y > OUTS
    a.plot(np.array(Rs)[ok], y[ok], "o-", color=cols[chi], ms=4, lw=1.1, label=("Hartree--Fock" if chi == 1 else rf"DMRG $\chi={chi}$"))
    a.plot(np.array(Rs)[~ok], y[~ok], "x", color=cols[chi], ms=6, mew=1.3)
a.set_xlabel(r"H--H distance $R$ [\AA]"); a.set_ylabel(r"$|\langle\Omega|\psi\rangle|^2$"); a.set_ylim(0, 1.02)
a.legend(fontsize=8.5, frameon=False, loc="lower left"); a.set_title(r"(a) ground-state weight of the input", fontsize=11)
b.axhspan(1e-3, 1.59, color="0.88", lw=0, zorder=-2); b.text(2.45, 0.012, "chemical accuracy", fontsize=8, color="0.35", va="bottom", ha="right")
for chi in (1, 8):
    ok = np.array([get(R)["inputs"][str(chi)]["overlap"] > OUTS for R in Rs]); Ra = np.array(Rs)
    es = np.array([abs(get(R)["inputs"][str(chi)]["err_single"]) * 1e3 for R in Rs])
    em = np.array([abs(get(R)["inputs"][str(chi)]["err_multi"]) * 1e3 for R in Rs])
    b.semilogy(Ra[~ok], em[~ok], "x", color=cols[chi], ms=6, mew=1.3)
    Rs_, es, em = Ra[ok], es[ok], em[ok]
    lab = "HF" if chi == 1 else rf"$\chi={chi}$"
    b.semilogy(Rs_, es, "o--", color=cols[chi], mfc="none", ms=5, lw=0.9, label=f"{lab}, single-eigenvalue fit")
    b.semilogy(Rs_, em, "o-", color=cols[chi], ms=5, lw=1.2, label=f"{lab}, multi-component fit")
cc = [(R, abs(mc[f"Hchain8_{R}"]["dE_CCSD_T_mHa"])) for R in Rs if f"Hchain8_{R}" in mc]
b.semilogy(*zip(*cc), "s:", color="C1", ms=5, lw=1.0, label=r"CCSD(T)")
b.set_xlabel(r"H--H distance $R$ [\AA]"); b.set_ylabel(r"$|E-E_{\rm FCI}|$ [mHa]"); b.set_ylim(5e-3, 1e3)
b.legend(fontsize=7.5, frameon=False, loc="upper left"); b.set_title(r"(b) energy error", fontsize=11)
fig.savefig(OUT); print("wrote", OUT)
