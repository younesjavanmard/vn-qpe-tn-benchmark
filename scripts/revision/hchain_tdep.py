"""Dependence of the single- and multi-component estimates on the time window for stretched linear H8 (exact ideal
protocol). -> results/revision/hchain_tdep.json"""
import numpy as np
from common import *
import spectral_fit as SF
TW = (15.0, 30.0, 60.0, 120.0)

def main(Rs, chis):
    path = os.path.join(RES, "hchain_tdep.json"); out = json.load(open(path)) if os.path.exists(path) else {}
    for R_ in Rs:
        name = f"H8chain_R{R_}"; n, terms = pauli_dict(name); H = to_hm(n, terms); w, sm = V.system_mpo(H)
        E, U = np.linalg.eigh(sparse_from_paulis(n, terms).toarray())
        bits, E_hf = hf_bits(n, terms, support=np.abs(U[:, 0]) ** 2 > 1e-3)
        for chi in chis:
            if chi == 1:
                v = np.zeros(2 ** n); v[int("".join(map(str, bits)), 2)] = 1; E_init = E_hf
            else:
                psi, E_init = dmrg_from_product(sm, w, bits, chi); v = V.mps_to_vector(psi); v /= np.linalg.norm(v)
            a2 = np.abs(U.T @ v) ** 2; sig = a2 > 1e-10
            rec = {}
            for T in TW:
                ts = 0.05 * np.arange(1, int(round(T / 0.05)) + 1)
                P = np.array([[np.sum(a2[sig] * V.fejer(t, E[sig], x, 4)) for x in range(16)] for t in ts])
                lo, hi = E_init - 2.0, E_init
                Es, _ = SF.single(ts, P, 4, lo, hi); Em, info = SF.multi(ts, P, 4, lo, hi + 1.0)
                rec[str(T)] = dict(err_single=Es - E[0], err_multi=Em - E[0], w=info.get("w"), E=info.get("E"))
                print(f"R={R_} chi={chi} T={T}: single {1e3*(Es-E[0]):+9.3f}  multi {1e3*(Em-E[0]):+8.3f} mHa  ov={a2[0]:.3f}", flush=True)
            out[f"{name}_chi{chi}"] = dict(overlap=float(a2[0]), levels_gap=float(E[1] - E[0]), t=rec)
            json.dump(out, open(path, "w"), indent=1)

if __name__ == "__main__":
    main([1.5, 2.0], [1, 4, 8])
