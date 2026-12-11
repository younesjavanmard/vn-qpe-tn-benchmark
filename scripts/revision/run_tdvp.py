"""TDVP of H (x) p for a benchmark with given chi_max / dt, optional bond-dimension pre-saturation.

usage: python run_tdvp.py NAME CHI_MAX DT TMAX [presat] -> results/revision/tdvp_NAME_chiX_dtY[_presat].npz
Records P(x;t), S(t), max bond dimension, discarded weight per step, drift of <H(x)p>, wall time and peak memory.
"""
import time, resource, pickle
import numpy as np
from common import *
from qu_alg_qu_sim_tensor_networks.tdvp import TDVPIntegrator
from qu_alg_qu_sim_tensor_networks import mpo_builder as qmpo

N_PRE, DT_PRE = 8, 1e-4
CHI_IN = {"heisenberg": 20, "H8": 4, "pyridine": 2}
CHI_IN.update({k: int(v) for k, v in (s.split("=") for s in os.environ.get("CHI_IN", "").split(",") if s)})


def get_input(name, sm, w, n, terms):
    if name == "heisenberg":
        return pickle.load(open(os.path.join(ROOT, "results", "dmrg_heisenberg_paperprotocol_chi20.pkl"), "rb"))
    if name.startswith("j1j2"):
        f = os.path.join(RES, f"dmrg_{name}_chi{CHI_IN.get(name, 4)}.pkl")
        if not os.path.exists(f):
            pickle.dump(V.run_dmrg(sm, w, CHI_IN.get(name, 4), sweeps=10), open(f, "wb"))
        return pickle.load(open(f, "rb"))
    bits, _ = hf_bits(n, terms)
    return dmrg_from_product(sm, w, bits, CHI_IN[name])


def main(name, chi_max, dt, tmax, presat):
    n, terms = pauli_dict(name); H = to_hm(n, terms); w, sm = V.system_mpo(H)
    psi, E_init = get_input(name, sm, w, n, terms)
    model = V.coupled_model(sm, R)
    Hmpo = qmpo.MPO([np.transpose(np.asarray(W), (2, 3, 0, 1)) for W in model.H_mpo])
    p = V.attach_pointer(psi, R)
    E_start = float(np.real(mps_helper.expectation_value(Hmpo, p)))
    eng = TDVPIntegrator(p, model, chi_max=chi_max, eps=1e-10 if presat else 1e-6)
    t0 = 0.0
    if presat:
        for _ in range(N_PRE):
            p = eng.step_two_site(DT_PRE); t0 += DT_PRE
    tag = f"tdvp_{name}_chi{chi_max}_dt{dt}" + ("_presat" if presat else "")
    ts, P, S, chis, DW, EG = [], [], [], [], [], []
    V.TRUNC["step"] = 0.0; tic = time.time(); nsteps = int(round(tmax / dt))
    for k in range(1, nsteps + 1):
        p = eng.step_two_site(dt)
        DW.append(V.TRUNC["step"]); V.TRUNC["step"] = 0.0
        rho = V.pointer_rdm(p, n, R)
        ts.append(t0 + k * dt); P.append(V.pointer_distribution(rho, R)); S.append(V.pointer_entropy(rho))
        chis.append(max(p.bond_dimensions()))
        if k % max(1, int(round(0.5 / dt))) == 0 or k == nsteps:
            EG.append((ts[-1], float(np.real(mps_helper.expectation_value(Hmpo, p))) - E_start))
            print(f"{tag} t={ts[-1]:7.3f} chi={chis[-1]:4d} S={S[-1]:.3f} sum_dw={sum(DW):.2e} dE_gen={EG[-1][1]:.2e} "
                  f"({time.time()-tic:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB)", flush=True)
            np.savez(os.path.join(RES, tag + ".npz"), ts=ts, P=P, S=S, chi=chis, dw=DW, dE_gen=EG, E_init=E_init,
                     wall=time.time() - tic, maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                     chi_max=chi_max, dt=dt, presat=presat, bonds=p.bond_dimensions())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), float(a[2]), float(a[3]), len(a) > 4 and a[4] == "presat")
