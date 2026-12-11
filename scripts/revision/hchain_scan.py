"""Linear H8 (STO-3G, FCI space, Z2-tapered to 13 qubits) at several bond lengths R; DMRG inputs of bond dimension
chi in CHIS. For each input: spectral weights from exact diagonalization, ground-state overlap, energy error of the
input, exact ideal-protocol P(x;t) up to T_MAX, and the energies from the single-eigenvalue estimator (paper) and
the multi-component estimator. -> results/revision/hchain_scan.json"""
import time
import numpy as np
from common import *
import spectral_fit as SF

CHIS, T_MAX = (1, 2, 4, 8), 30.0


def main(Rs):
    path = os.path.join(RES, "hchain_scan.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    for R_ in Rs:
        name = f"H8chain_R{R_}"; t0 = time.time()
        n, terms = pauli_dict(name); H = to_hm(n, terms); w, sm = V.system_mpo(H)
        E, U = np.linalg.eigh(sparse_from_paulis(n, terms).toarray())
        bits, E_hf = hf_bits(n, terms, support=np.abs(U[:, 0]) ** 2 > 1e-3)
        res = dict(R=R_, E0=float(E[0]), gap=float(E[1] - E[0]), D_H=int(max(w.bonds)), E_HF=E_hf, inputs={})
        ts = 0.05 * np.arange(1, int(round(T_MAX / 0.05)) + 1)
        for chi in CHIS:
            if chi == 1:
                v = np.zeros(2 ** n); v[int("".join(map(str, bits)), 2)] = 1; E_init = E_hf
            else:
                psi, E_init = dmrg_from_product(sm, w, bits, chi)
                v = V.mps_to_vector(psi); v /= np.linalg.norm(v)
            a2 = np.abs(U.T @ v) ** 2 if not np.iscomplexobj(v) else np.abs(U.T @ v) ** 2
            sig = a2 > 1e-10
            P = np.array([[np.sum(a2[sig] * V.fejer(t, E[sig], x, 4)) for x in range(16)] for t in ts])
            lo, hi = E_init - 2.0, E_init
            E_single, rows = SF.single(ts, P, 4, lo, hi)
            E_multi, info = SF.multi(ts, P, 4, E[0] - 0.5 if False else lo, hi + 1.0)
            top = sorted(zip(E[sig], a2[sig]), key=lambda z: -z[1])[:5]
            res["inputs"][str(chi)] = dict(E_init=float(E_init), dE_init=float(E_init - E[0]), overlap=float(a2[0]),
                                           E_single=E_single, err_single=float(E_single - E[0]), spread_single=float(np.ptp(rows)),
                                           E_multi=E_multi, err_multi=float(E_multi - E[0]), multi=info,
                                           top=[(float(e), float(x)) for e, x in top])
            print(f"R={R_} chi={chi}: dE_init={1e3*(E_init-E[0]):8.2f} mHa  |<O|psi>|^2={a2[0]:.3f}  "
                  f"err single={1e3*(E_single-E[0]):+8.3f} mHa  err multi={1e3*(E_multi-E[0]):+8.3f} mHa", flush=True)
        out[name] = res
        json.dump(out, open(path, "w"), indent=1)
        print(f"  ({time.time()-t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main([float(x) for x in sys.argv[1:]] or [0.74, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5])
