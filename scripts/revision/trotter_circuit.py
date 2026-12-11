"""Exact simulation of the Trotterized circuit of the protocol (referee 1, comment 6).

One first-order step of exp(-i dt H (x) p) = prod_i prod_j exp(-i c_i h_i p_j dt) acts on pointer basis state |z> as
S(z dt / 2^r), S(tau) = prod_i exp(-i c_i h_i tau)  (the factors with equal i commute and combine). The circuit
therefore evolves 2^r branches |psi_z(n)> = S(z dt/2^r)^n |psi> and the pointer state is
rho_{zz'} = 2^{-r} <psi_z'(n)|psi_z(n)>. Unlike the ideal protocol, rho is no longer a function of z-z' only.
Second order: S2(tau) = prod_i exp(-i c_i h_i tau/2) prod_reversed exp(-i c_i h_i tau/2).

usage: python trotter_circuit.py NAME DT ORDER TMAX -> results/revision/trotter_NAME_dtX_oY.npz
"""
import time
import numpy as np
from common import *
from run_tdvp import get_input


def pauli_tables(n, terms):
    idx = np.arange(2 ** n, dtype=np.int64)
    tab = []
    for s, c in terms.items():
        xm = zm = 0; ny = 0
        for i, a in enumerate(s):
            bit = 1 << (n - 1 - i)
            if a in "XY": xm |= bit
            if a in "ZY": zm |= bit
            if a == "Y": ny += 1
        par = np.zeros(2 ** n, dtype=np.int8); v = idx & zm
        while np.any(v):
            par ^= (v & 1).astype(np.int8); v >>= 1
        ph = (1j ** ny) * (1 - 2 * par.astype(float))          # P|b> = ph[b] |b ^ xm>
        tab.append((float(c), xm, ph.astype(complex)))
    return idx, tab


def apply_rot(Vb, idx, xm, ph, ang):
    """Vb: (2^n, B) branches; exp(-i ang_b P) for each branch b (ang: (B,))."""
    if xm == 0:
        return Vb * np.exp(-1j * np.outer(ph.real if np.allclose(ph.imag, 0) else ph, ang)) if np.allclose(np.abs(ph), 1) and False else \
               np.cos(ang)[None, :] * Vb - 1j * np.sin(ang)[None, :] * (ph[:, None] * Vb)
    PV = ph[idx ^ xm][:, None] * Vb[idx ^ xm]      # (P v)[b] = ph[b^xm] v[b^xm]
    return np.cos(ang)[None, :] * Vb - 1j * np.sin(ang)[None, :] * PV


def main(name, dt, order, tmax, r=R):
    n, terms = pauli_dict(name); H = to_hm(n, terms); w, sm = V.system_mpo(H)
    psi, E_init = get_input(name, sm, w, n, terms)
    v = V.mps_to_vector(psi); v = v / np.linalg.norm(v)
    idx, tab = pauli_tables(n, terms)
    nz = 2 ** r; zs = np.arange(nz); taus = zs * dt / nz
    Vb = np.repeat(v[:, None], nz, axis=1).astype(complex)
    seq = tab if order == 1 else tab + tab[::-1]
    fac = 1.0 if order == 1 else 0.5
    F = V.qft_matrix(r)
    ts, P, S = [], [], []
    tic = time.time(); nsteps = int(round(tmax / dt))
    for k in range(1, nsteps + 1):
        for c, xm, ph in seq:
            Vb = apply_rot(Vb, idx, xm, ph, fac * c * taus)
        rho = (Vb.T.conj() @ Vb).T / nz                 # rho[z, z'] = <psi_z'|psi_z> / 2^r
        ts.append(k * dt); P.append(np.real(np.diag(F.conj().T @ rho @ F))); S.append(V.pointer_entropy(rho))
        if k % 50 == 0:
            print(f"{name} dt={dt} o{order} t={k*dt:.2f} ({time.time()-tic:.0f} s)", flush=True)
    np.savez(os.path.join(RES, f"trotter_{name}_dt{dt}_o{order}.npz"), ts=np.array(ts), P=np.array(P), S=np.array(S),
             E_init=E_init, wall=time.time() - tic)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], float(a[1]), int(a[2]), float(a[3]))
