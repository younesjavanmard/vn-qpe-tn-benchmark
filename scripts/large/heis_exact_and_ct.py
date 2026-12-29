"""Heisenberg 4x3 triangular torus, r = 4 pointer.

For DMRG inputs chi_DMRG = 2, 20, 32 (paper protocol, seed 0):
  1. exact spectral weights |a_j|^2 = |<psi_j|psi>|^2 (dense diagonalisation, 4096 states), ground-state overlap;
  2. exact pointer distribution P_ex(x;t) and exact S(t) on the paper grid (t = 0.05 ... 10);
  3. the paper's estimator (one-parameter fit per row, median) applied to P_ex  -> error of the fit alone;
  4. the autocorrelation route: C(tau) = <psi|exp(-i H tau)|psi> from a TDVP run of the SYSTEM ONLY with step
     dtau = dt / 2^r, and the pointer density matrix rho_p[z, z'] = 2^-r C(t (z - z') / 2^r)  ->  P_C(x;t), S_C(t);
  5. the coupled (system + pointer) TDVP of the paper for the same input  ->  P_TN(x;t), with timing and bond dims.
Everything is compared against P_ex.

usage: python heis_exact_and_ct.py CHI [--coupled]     -> results/large/heis_chi{CHI}.npz / .json
"""
import os, sys, json, time, copy, pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import vnqpe_tn as V                                                     # noqa: E402
from qu_alg_qu_sim_tensor_networks.tdvp import TDVPIntegrator          # noqa: E402
from qu_alg_qu_sim_tensor_networks.backend import to_numpy             # noqa: E402
from sample_pointer import heisenberg_torus_4x3, E_EXACT               # noqa: E402
from entanglement_vs_chi import dmrg_paper_protocol                   # noqa: E402

OUT = os.path.join(HERE, "..", "..", "results", "large")
os.makedirs(OUT, exist_ok=True)
R, DT, T_MAX, CHI_MAX, EPS = 4, 0.05, 10.0, 128, 1e-6
chi = int(sys.argv[1])
do_coupled = "--coupled" in sys.argv
T0 = time.time()


def log(*s):
    print(f"[{time.time() - T0:7.1f}s]", *s, flush=True)


def overlap(a, b):
    """<a|b> for two finite MPS with tensors (chi_l, d, chi_r)."""
    E = np.ones((1, 1), dtype=complex)
    for A, B in zip(a.tensors, b.tensors):
        A, B = to_numpy(A), to_numpy(B)
        E = np.tensordot(E, A.conj(), axes=(0, 0))                      # (b_l, d, a_r)
        E = np.tensordot(E, B, axes=([0, 1], [0, 1]))                   # (a_r, b_r)
    return complex(E[0, 0])


def pointer_from_C(Cgrid, n, r):
    """rho_p[z, z'] = 2^-r C(n (z - z') dtau), C(-tau) = conj C(tau); returns P(x), S."""
    z = np.arange(2 ** r)
    k = n * (z[:, None] - z[None, :])
    rho = np.where(k >= 0, Cgrid[np.abs(k)], np.conj(Cgrid[np.abs(k)])) / 2 ** r
    return V.pointer_distribution(rho, r), V.pointer_entropy(rho)


H = heisenberg_torus_4x3(); n_sys = H.n
w, sm = V.system_mpo(H)
cache = os.path.join(OUT, f"dmrg_heis_chi{chi}_seed0.pkl")
if os.path.exists(cache):
    psi, E_init = pickle.load(open(cache, "rb"))
else:
    psi, E_init = dmrg_paper_protocol(sm, w, chi, seed=0)
    pickle.dump((psi, E_init), open(cache, "wb"))
vec = V.mps_to_vector(psi)
vec = vec / np.linalg.norm(vec)
Hd = H.to_dense()
Ev, Vv = np.linalg.eigh(Hd)
a2 = np.abs(Vv.conj().T @ vec) ** 2
log(f"chi_DMRG = {chi}: E_init = {E_init:.6f}, <H> from vector = {float(np.real(vec.conj() @ Hd @ vec)):.6f}, "
    f"E0 = {Ev[0]:.6f}, |<Omega|psi>|^2 = {a2[0]:.6f}, gap E1 - E0 = {Ev[1] - Ev[0]:.4f}")
# weights grouped by (degenerate) energy level
lev = np.round(Ev, 8)
uE, inv = np.unique(lev, return_inverse=True)
wl = np.bincount(inv, weights=a2)
top = np.argsort(-wl)[:8]
levels = [dict(E=float(uE[i]), weight=float(wl[i]), degeneracy=int((inv == i).sum())) for i in top]
log("largest spectral weights: " + ", ".join(f"E={l['E']:.4f} (x{l['degeneracy']}): {l['weight']:.4f}" for l in levels))

ts = DT * np.arange(1, int(round(T_MAX / DT)) + 1)
Pex = V.exact_pointer_distribution(H, vec, R, ts)
# exact entropy
z = np.arange(2 ** R)
Sex = []
for t in ts:
    ph = np.exp(-1j * np.outer(Ev, z) * t / 2 ** R)                      # (levels, z)
    rho = (ph.T * a2) @ ph.conj() / 2 ** R
    Sex.append(V.pointer_entropy(rho))
Sex = np.array(Sex)
rows_ex = V.estimate_energy(ts, Pex, R, E_init - 1.0, E_init)
log(f"paper estimator on the EXACT P: E = {np.median(rows_ex):.6f}, |E - E0| = {abs(np.median(rows_ex) - Ev[0]):.2e}, "
    f"spread {np.ptp(rows_ex):.4f}; weighted mean energy of the input {float(a2 @ Ev):.4f}")
rec = dict(chi=chi, E_init=E_init, E0=float(Ev[0]), overlap_gs=float(a2[0]), levels=levels, gap=float(Ev[1] - Ev[0]),
           exact_fit=dict(E_median=float(np.median(rows_ex)), dE=float(abs(np.median(rows_ex) - Ev[0])),
                          rows=rows_ex.tolist(), spread=float(np.ptp(rows_ex))), S_exact_max=float(Sex.max()))

# ---------------------------------------------------------------- autocorrelation route (system only)
dtau = DT / 2 ** R
n_tau = int(round(ts[-1] * (2 ** R - 1) / 2 ** R / dtau))
p = copy.deepcopy(psi)
p.tensors = [np.asarray(B, dtype=complex) for B in p.tensors]
ref = copy.deepcopy(p)
eng = TDVPIntegrator(p, sm, chi_max=CHI_MAX, eps=EPS)
C = np.empty(n_tau + 1, dtype=complex)
C[0] = overlap(ref, p)
chis_C = [max(p.bond_dimensions())]
t1 = time.time()
for k in range(1, n_tau + 1):
    p = eng.step_two_site(dtau)
    C[k] = overlap(ref, p)
    chis_C.append(max(p.bond_dimensions()))
    if k % 500 == 0:
        log(f"  C(tau): tau = {k * dtau:.3f}, chi = {chis_C[-1]}, |C| = {abs(C[k]):.4f}")
t_C = time.time() - t1
C_ex = (np.exp(-1j * np.outer(dtau * np.arange(n_tau + 1), Ev)) * a2).sum(1)
PC, SC = map(np.array, zip(*[pointer_from_C(C, i + 1, R) for i in range(len(ts))]))
rows_C = V.estimate_energy(ts, PC, R, E_init - 1.0, E_init)
log(f"C(t) route: {n_tau} system-only TDVP steps in {t_C:.0f} s, max chi {max(chis_C)}; max|C - C_ex| = "
    f"{np.abs(C - C_ex).max():.2e}; max|P_C - P_ex| = {np.abs(PC - Pex).max():.2e}; E = {np.median(rows_C):.6f} "
    f"(|E - E0| = {abs(np.median(rows_C) - Ev[0]):.2e})")
rec["ct_route"] = dict(seconds=t_C, steps=n_tau, dtau=dtau, max_chi=int(max(chis_C)), max_dC=float(np.abs(C - C_ex).max()),
                       max_dP=float(np.abs(PC - Pex).max()), max_dS=float(np.abs(SC - Sex).max()),
                       E_median=float(np.median(rows_C)), dE=float(abs(np.median(rows_C) - Ev[0])))
save = dict(ts=ts, Pex=Pex, Sex=Sex, PC=PC, SC=SC, C=C, C_ex=C_ex, Ev=Ev, a2=a2, chis_C=np.array(chis_C))

# ---------------------------------------------------------------- coupled system + pointer TDVP (paper method)
if do_coupled:
    t1 = time.time()
    tsT, PT, ST, chisT = V.evolve(V.attach_pointer(psi, R), V.coupled_model(sm, R), n_sys, R, T_MAX, dt=DT,
                                  chi_max=CHI_MAX, eps=EPS, verbose=True)
    t_T = time.time() - t1
    rows_T = V.estimate_energy(tsT, PT, R, E_init - 1.0, E_init)
    log(f"coupled TDVP: {len(tsT)} steps in {t_T:.0f} s, max chi {chisT.max()}; max|P_TN - P_ex| = "
        f"{np.abs(PT - Pex).max():.2e}; E = {np.median(rows_T):.6f} (|E - E0| = {abs(np.median(rows_T) - Ev[0]):.2e})")
    rec["coupled"] = dict(seconds=t_T, max_chi=int(chisT.max()), max_dP=float(np.abs(PT - Pex).max()),
                          max_dS=float(np.abs(ST - Sex).max()), E_median=float(np.median(rows_T)),
                          dE=float(abs(np.median(rows_T) - Ev[0])), sum_dw=float(V.evolve.last_errors["dw"].sum()))
    save.update(PT=PT, ST=ST, chisT=chisT)
np.savez(os.path.join(OUT, f"heis_chi{chi}.npz"), **save)
json.dump(rec, open(os.path.join(OUT, f"heis_chi{chi}.json"), "w"), indent=1)
log("done")
