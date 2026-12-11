"""Pointer readout of the ideal protocol from the autocorrelation function of the system alone.

For |Psi(t)> = 2^{-r/2} sum_z e^{-iHtz/2^r}|psi>|z>, the reduced density matrix of the pointer is the Toeplitz matrix
rho_{zz'} = 2^{-r} C(t(z-z')/2^r), C(tau) = <psi|e^{-iH tau}|psi>, so that (inverse-QFT convention of the paper)
   P(x;t) = 4^{-r} sum_{k=-(2^r-1)}^{2^r-1} (2^r-|k|) C(kt/2^r) e^{-2 pi i x k / 2^r},
and S(t) is the entropy of rho. C(tau) is obtained by two-site TDVP of the N-qubit system MPS under H alone.
C(-tau) = C(tau)^*. C is interpolated between TDVP steps after removing the fast phase e^{-i E_s tau}
(E_s = <H>), which is exact in the limit of a smooth envelope.

usage: python autocorr_tdvp.py NAME CHI_MAX DT TMAX -> results/revision/autocorr_NAME_chiX_dtY.npz
"""
import time, resource, pickle
import numpy as np
from scipy.interpolate import CubicSpline
from common import *
from run_tdvp import get_input
from qu_alg_qu_sim_tensor_networks.tdvp import TDVPIntegrator


def overlap(bra, ket):
    E = np.ones((1, 1), dtype=complex)
    for A, B in zip(bra, ket):
        E = np.einsum("ab,asc,bsd->cd", E, np.asarray(A).conj(), np.asarray(B), optimize=True)
    return complex(E[0, 0])


def pointer_from_C(Cfun, t, r=R):
    """P(x;t) and rho_p(t) from a callable C(tau) (tau >= 0)."""
    nz = 2 ** r
    k = np.arange(nz)
    c = np.array([Cfun(kk * t / nz) for kk in k])                          # C(k t / 2^r), k >= 0
    rho = np.empty((nz, nz), dtype=complex)
    for z in range(nz):
        for zp in range(nz):
            d = z - zp
            rho[z, zp] = (c[d] if d >= 0 else np.conj(c[-d])) / nz
    # paper convention: rho_{zz'} = <z|rho|z'> with |Psi> = sum_z e^{-iHtz/2^r}|psi>|z>
    #   -> rho_{zz'} = 2^{-r} <psi| e^{iHtz'/2^r} e^{-iHtz/2^r} |psi> = 2^{-r} C(t(z-z')/2^r)
    P = V.pointer_distribution(rho, r)
    return P, rho


def main(name, chi_max, dt, tmax):
    n, terms = pauli_dict(name); H = to_hm(n, terms); w, sm = V.system_mpo(H)
    psi, E_init = get_input(name, sm, w, n, terms)
    psi0 = [np.asarray(B, dtype=complex).copy() for B in psi.tensors]
    p = mps.MPS([np.asarray(B, dtype=complex) for B in psi.tensors], [np.asarray(S) for S in psi.singular_values])
    eng = TDVPIntegrator(p, sm, chi_max=chi_max, eps=1e-10)
    taus, C, chis = [0.0], [overlap(psi0, p.tensors)], [max(p.bond_dimensions())]
    V.TRUNC["step"] = 0.0; DW = []
    tic = time.time(); nsteps = int(np.ceil(tmax * (2 ** R - 1) / 2 ** R / dt)) + 2
    for k in range(1, nsteps + 1):
        p = eng.step_two_site(dt)
        DW.append(V.TRUNC["step"]); V.TRUNC["step"] = 0.0
        taus.append(k * dt); C.append(overlap(psi0, p.tensors)); chis.append(max(p.bond_dimensions()))
        if k % int(os.environ.get("PRINT_EVERY", 50)) == 0 or k == nsteps:
            print(f"autocorr {name} tau={taus[-1]:.2f} chi={chis[-1]} |C|={abs(C[-1]):.4f} sum_dw={sum(DW):.1e} "
                  f"({time.time()-tic:.0f} s)", flush=True)
    wall = time.time() - tic
    taus, C = np.array(taus), np.array(C)
    Es = E_init
    env = C * np.exp(1j * Es * taus)
    sr, si = CubicSpline(taus, env.real), CubicSpline(taus, env.imag)
    Cfun = lambda tau: (sr(tau) + 1j * si(tau)) * np.exp(-1j * Es * tau)
    ts = 0.05 * np.arange(1, int(round(tmax / 0.05)) + 1)
    P, S = [], []
    for t in ts:
        Pt, rho = pointer_from_C(Cfun, t); P.append(Pt); S.append(V.pointer_entropy(rho))
    np.savez(os.path.join(RES, f"autocorr_{name}_chi{chi_max}_dt{dt}.npz"), taus=taus, C=C, chi=chis, dw=DW,
             ts=ts, P=np.array(P), S=np.array(S), E_init=E_init, wall=wall,
             maxrss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    print(f"done: wall {wall:.0f} s, max chi {max(chis)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), float(a[2]), float(a[3]))
