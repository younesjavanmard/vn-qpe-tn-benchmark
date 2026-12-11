"""Exact (state-vector / spectral) reference for the ideal protocol, per benchmark.

For an input |psi> = sum_j a_j |E_j>, the ideal pointer distribution is P(x;t) = sum_j |a_j|^2 |f(E_j,x;t)|^2
(paper Eq. 9). With the full spectrum of the 12/13-qubit Hamiltonians we obtain
  * the spectral weights |a_j|^2 of the DMRG input (ground-state overlap, excited-state weight, gaps),
  * the Hartree-Fock overlap with the exact ground state (molecules),
  * the exact P(x;t) on the time grid of the TDVP data, and the energy fitted from it with the paper's estimator
    -> protocol error (no tensor-network error),
  * the deviation of the TDVP data from the exact distribution -> simulation error.
usage: python exact_reference.py   -> results/revision/exact_reference.json, exact_<name>.npz
"""
import time, json, pickle
import numpy as np
from common import *

CASES = {
    # name: (chi_DMRG, tdvp data file(s), E_init of the data)
    "heisenberg": dict(chi=20, input="paperprotocol",
                       tdvp={"standard": ("results/heisenberg_standard.npz", "P", "ts"),
                             "presaturated": ("results/heisenberg_presaturated.npz", "P", "ts")}),
    "pyridine": dict(chi=2, input="hf", tdvp={"published": ("data/Ps_pyridine_stgo3g.npy", None, None)}),
    "H8": dict(chi=4, input="hf", tdvp={}),
}


def load_tdvp(spec):
    f, kP, kt = spec
    path = os.path.join(ROOT, f)
    if kP is None:
        P = np.load(path); return 0.05 * np.arange(1, len(P) + 1), P
    d = np.load(path); return d[kt], d[kP]


def main(names):
    out = json.load(open(os.path.join(RES, "exact_reference.json"))) if os.path.exists(os.path.join(RES, "exact_reference.json")) else {}
    for name in names:
        c = CASES[name]; t0 = time.time()
        n, terms = pauli_dict(name)
        H = to_hm(n, terms); w, sm = V.system_mpo(H)
        if c["input"] == "paperprotocol":
            psi, E_init = pickle.load(open(os.path.join(ROOT, "results", "dmrg_heisenberg_paperprotocol_chi20.pkl"), "rb"))
            bits = None
        else:
            bits, E_hf = hf_bits(n, terms)
            psi, E_init = dmrg_from_product(sm, w, bits, c["chi"])
        v = V.mps_to_vector(psi); v = v / np.linalg.norm(v)
        M = sparse_from_paulis(n, terms)
        Hd = M.toarray()
        E, U = np.linalg.eigh(Hd); del Hd
        a = U.T.conj() @ v if np.iscomplexobj(U) else U.T @ v
        wts = np.abs(a) ** 2
        # group (near-)degenerate levels
        lev, lw = [], []
        for e, x in zip(E, wts):
            if lev and abs(e - lev[-1]) < 1e-8: lw[-1] += x
            else: lev.append(e); lw.append(x)
        lev, lw = np.array(lev), np.array(lw)
        res = dict(n=n, K=len(terms), D_H=int(max(w.bonds)), chi_DMRG=c["chi"], E_init=float(E_init),
                   E0=float(lev[0]), E1=float(lev[1]), gap=float(lev[1] - lev[0]), deg0=int(np.sum(np.abs(E - E[0]) < 1e-8)),
                   overlap_gs=float(lw[0]), weight_excited=float(1 - lw[0]),
                   top_levels=[(float(e), float(x)) for e, x in sorted(zip(lev, lw), key=lambda z: -z[1])[:8]],
                   mean_energy_check=float(np.sum(wts * E)))
        if bits is not None:
            hf = np.zeros(2 ** n); hf[int("".join(map(str, bits)), 2)] = 1.0
            res["E_HF"] = float(E_hf)
            res["overlap_HF_gs"] = float(np.sum(np.abs(U[int("".join(map(str, bits)), 2), np.abs(E - E[0]) < 1e-8]) ** 2))
        # exact P(x;t) and fitted energy (same estimator / window as the paper), on a 0.05 grid up to t_max
        tmax = 10.0 if name == "heisenberg" else 30.0
        ts = 0.05 * np.arange(1, int(round(tmax / 0.05)) + 1)
        sig = lw > 1e-12
        Pex = np.array([[np.sum(lw[sig] * V.fejer(t, lev[sig], x, R)) for x in range(2 ** R)] for t in ts])
        rows_ex = V.estimate_energy(ts, Pex, R, E_init - 1.0, E_init)
        res["exact_protocol"] = dict(t_max=tmax, E_est=float(np.median(rows_ex)), dE=float(abs(np.median(rows_ex) - lev[0])),
                                     spread=float(np.ptp(rows_ex)), rows=rows_ex.tolist())
        # finer time grid (removes the dt sampling of the narrow pyridine peaks)
        res["tdvp"] = {}
        for key, spec in c["tdvp"].items():
            tt, P = load_tdvp(spec)
            Pe = np.array([[np.sum(lw[sig] * V.fejer(t, lev[sig], x, R)) for x in range(2 ** R)] for t in tt])
            rows_tn = V.estimate_energy(tt, P, R, E_init - 1.0, E_init)
            rows_e = V.estimate_energy(tt, Pe, R, E_init - 1.0, E_init)
            dP = np.abs(P - Pe).max(axis=1)
            res["tdvp"][key] = dict(max_dP=float(dP.max()), dP_at=[(float(tt[i]), float(dP[i])) for i in
                                                                    np.linspace(0, len(tt) - 1, 11).astype(int)],
                                    E_tn=float(np.median(rows_tn)), E_exact_same_grid=float(np.median(rows_e)),
                                    dE_tn_vs_E0=float(abs(np.median(rows_tn) - lev[0])),
                                    dE_exact_vs_E0=float(abs(np.median(rows_e) - lev[0])),
                                    dE_tn_vs_exact=float(abs(np.median(rows_tn) - np.median(rows_e))))
        np.savez(os.path.join(RES, f"exact_{name}.npz"), levels=lev, weights=lw, ts=ts, P_exact=Pex, psi=v)
        out[name] = res
        json.dump(out, open(os.path.join(RES, "exact_reference.json"), "w"), indent=1)
        print(json.dumps({k: v_ for k, v_ in res.items() if k not in ("top_levels",)}, indent=1)[:3000])
        print("top levels:", [(round(e, 5), round(x, 5)) for e, x in res["top_levels"]], f"({time.time()-t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CASES))
