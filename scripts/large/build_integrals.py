"""Active-space integrals (DIR/whole.npz) of the two molecules of Sec. V that are not hydrogen chains, cc-pVDZ.

  n2       : N2 at bond length --r (Angstrom), 1s frozen, all virtual orbitals -> 10e in 26 orbitals (52 qubits).
             Benchmark: Chan, Kallay, Gauss, J. Chem. Phys. 121, 6110 (2004).
  pyridine : (22e,22o) window of frozen-core MP2 natural orbitals (44 qubits).

usage: python build_integrals.py results/large/n2_220 --mol n2 --r 2.2
       python build_integrals.py results/large/pyr44 --mol pyridine
"""
import os, sys, time, json, argparse
import numpy as np
from pyscf import gto, scf, mcscf, ao2mo

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--mol", choices=["n2", "pyridine"], required=True)
ap.add_argument("--r", type=float, default=None)
ap.add_argument("--nact", type=int, default=22)
a = ap.parse_args()
T0 = time.time()
os.makedirs(a.dir, exist_ok=True)


def log(*s):
    print(f"[{time.time() - T0:8.1f}s]", *s, flush=True)


if a.mol == "pyridine":
    # geometry of the paper (appendix on molecular geometries); cc-pVDZ RHF; active space = the --nact frozen-core MP2
    # natural orbitals with occupations furthest from 0 and 2 (half from the occupied, half from the virtual block)
    from pyscf import mp
    GEOM = """C 1.3603 0.0256 0; C 0.6971 -1.2020 0; C -0.6944 -1.2184 0; C -1.3895 -0.0129 0; C -0.6712 1.1834 0;
N 0.6816 1.1960 0; H 2.4530 0.1083 0; H 1.2665 -2.1365 0; H -1.2365 -2.1696 0; H -2.4837 0.0011 0; H -1.1569 2.1657 0"""
    r = None
    mol = gto.M(atom=GEOM, basis="cc-pvdz", unit="angstrom", symmetry=False, verbose=0, max_memory=60000)
    mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.kernel()
    nfz = 7; nocc = mol.nelectron // 2
    pt = mp.MP2(mf, frozen=nfz).run()
    dm = pt.make_rdm1()                                   # MO basis, all orbitals (frozen ones occupation 2)
    C = mf.mo_coeff
    def no_block(ix):
        n, u = np.linalg.eigh(dm[np.ix_(ix, ix)]); return n[::-1], C[:, ix] @ u[:, ::-1]
    n_o, c_o = no_block(list(range(nfz, nocc)))           # occupied valence block, n descending
    n_v, c_v = no_block(list(range(nocc, mol.nao)))       # virtual block, n descending
    k = a.nact // 2
    log(f"MP2 NO occupations: occupied (last {k + 2}) {np.round(n_o[-(k + 2):], 4).tolist()}")
    log(f"MP2 NO occupations: virtual (first {k + 2}) {np.round(n_v[:k + 2], 4).tolist()}")
    mo = np.hstack([C[:, :nfz], c_o[:, :-k], c_o[:, -k:], c_v[:, :k], c_v[:, k:]])
    nact = 2 * k; nelec = 2 * k; ncore = nocc - k
elif a.mol == "n2":
    r = a.r or 1.0977
    mol = gto.M(atom=f"N 0 0 0; N 0 0 {r}", basis="cc-pvdz", symmetry=False, verbose=0)
    mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.kernel()
    ncore = 2; nact = mol.nao - ncore; nelec = mol.nelectron - 2 * ncore
    mo = mf.mo_coeff
log(f"{a.mol} r = {r} A: SCF {mf.e_tot:.10f} (converged {mf.converged}); active ({nelec}e, {nact}o) = {2 * nact} qubits")

cas = mcscf.CASCI(mf, nact, nelec)
h1, ecore = cas.get_h1eff(mo)
g2 = ao2mo.restore(1, cas.get_h2eff(mo), nact)
np.savez(os.path.join(a.dir, "whole.npz"), h1e=h1, g2e=g2, ecore=ecore, ne=nelec, no=nact, spin=0)
# check: energy of the closed-shell reference determinant from the active-space Hamiltonian
o = range(nelec // 2)
e_det = ecore + 2 * sum(h1[i, i] for i in o) + sum(2 * g2[i, i, k, k] - g2[i, k, k, i] for i in o for k in o)
log(f"reference determinant energy in the active space {e_det:.10f} (RHF {mf.e_tot:.10f}, diff {e_det - mf.e_tot:.1e})")
json.dump(dict(mol=a.mol, r=r, spin=0, basis="cc-pvdz", E_rhf=float(mf.e_tot), E_det_active=float(e_det), ne=nelec, no=nact,
               ncore=ncore, qubits=2 * nact), open(os.path.join(a.dir, "build.json"), "w"), indent=1)
log("build done")
