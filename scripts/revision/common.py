"""Shared helpers for the revision analyses (exact references, Hamiltonian loading, DMRG inputs)."""
import os, sys, json, pickle
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import vnqpe_tn as V                                     # noqa: E402
from qu_alg_qu_sim_tensor_networks import hamiltonians as hm, mps, dmrg, mps_helper   # noqa: E402
from qu_alg_qu_sim_tensor_networks.backend import to_numpy                          # noqa: E402

DATA, RES = os.path.join(ROOT, "data"), os.path.join(ROOT, "results", "revision")
os.makedirs(RES, exist_ok=True)
R = 4


def j1j2_chain(L, J2):
    terms = {}
    for i in range(L):
        for j, J in ((i + 1, 1.0), (i + 2, J2)):
            if j < L:
                for a in "XYZ":
                    s = ["I"] * L; s[i] = s[j] = a; terms["".join(s)] = J
    return L, terms


def pauli_dict(name):
    if name.startswith("j1j2"):                      # e.g. j1j2_L40_J0.3
        _, L, J = name.split("_"); return j1j2_chain(int(L[1:]), float(J[1:]))
    if name == "heisenberg":
        from sample_pointer import heisenberg_torus_4x3
        H = heisenberg_torus_4x3()
        return H.n, dict(H.terms)
    f = os.path.join(DATA, "tapered_hamiltonians.json")
    allh = json.load(open(f))
    if name not in allh:
        allh = json.load(open(os.path.join(RES, "tapered_hchain.json")))
    d = allh[name]
    return d["n"], d["terms"]


def to_hm(n, terms):
    H = hm.Hamiltonian(n)
    for s, c in terms.items():
        H[s] = H[s] + float(c)
    return H


def sparse_from_paulis(n, terms):
    """Sparse matrix of sum_k c_k P_k; site 0 = most significant bit (same as mps_to_vector)."""
    dim = 2 ** n
    idx = np.arange(dim, dtype=np.int64)
    acc = {}
    for s, c in terms.items():
        xm = zm = 0; ny = 0
        for i, a in enumerate(s):
            bit = 1 << (n - 1 - i)
            if a in "XY": xm |= bit
            if a in "ZY": zm |= bit
            if a == "Y": ny += 1
        # P|b> = phase(b) |b ^ xm>,  phase = i^ny * (-1)^{popcount(b & zm)}
        par = np.zeros(dim, dtype=np.int8)
        v = idx & zm
        while np.any(v):
            par ^= (v & 1).astype(np.int8); v = v >> 1
        ph = (1j ** ny) * (1 - 2 * par.astype(float))
        acc.setdefault(xm, np.zeros(dim, dtype=complex))
        acc[xm] += c * ph
    rows, cols, vals = [], [], []
    for xm, diag in acc.items():
        nz = np.abs(diag) > 1e-14
        rows.append((idx ^ xm)[nz]); cols.append(idx[nz]); vals.append(diag[nz])
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(dim, dim))
    if np.abs(M.imag).max() < 1e-12:
        M = M.real.tocsr()
    return M


def hf_bits(n, terms, support=None):
    """Computational-basis state with the lowest diagonal energy (Hartree-Fock determinant for the JW/tapered H).
    support: optional boolean mask of basis states in the target symmetry sector (e.g. |<b|E0>|^2 > 0); at stretched
    geometries the globally lowest diagonal element is a high-spin determinant outside the ground-state sector."""
    M = sparse_from_paulis(n, terms)
    d = M.diagonal().real.copy()
    if support is not None:
        d[~support] = np.inf
    b = int(np.argmin(d))
    return [int(c) for c in format(b, f"0{n}b")], float(M.diagonal().real[b])


def dmrg_from_product(sys_model, wmpo, bits, chi, sweeps=40, eps=1e-10, tol=1e-10):
    psi = mps.MPS.product_state_from_bits(bits)
    eng = dmrg.DMRGSolver(psi, sys_model, chi_max=chi, eps=eps)
    E_prev = None
    for k in range(sweeps):
        eng.sweep()
        E = float(np.real(mps_helper.expectation_value(wmpo, psi)))
        if E_prev is not None and abs(E - E_prev) < tol * max(1.0, abs(E)):
            break
        E_prev = E
    psi.tensors = [to_numpy(B) for B in psi.tensors]; psi.singular_values = [to_numpy(S) for S in psi.singular_values]
    return psi, E
