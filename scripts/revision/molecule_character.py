"""Multireference character of the molecular benchmarks (referee 2, comment 4) and CCSD(T) comparison.

For each molecule / orbital space used in the paper: RHF, CASCI (= FCI in the active space; reproduces E_ref),
natural-orbital occupation numbers, single-orbital entropies s_i (from the one-orbital RDM), leading determinant
weight |c_HF|^2, the maximal and summed orbital entropy, and CCSD / CCSD(T) in the same orbital space.
usage: python molecule_character.py [H8 pyridine BH3 BH3_eq Hchain...] -> results/revision/molecule_character.json
"""
import os, sys, json
import numpy as np
from pyscf import gto, scf, mcscf, fci, cc

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "revision")
GEOM = {
    "H8": [("H", (1.6180339887, 0, 0)), ("H", (1.3090169944, 0.9510565163, 0)), ("H", (0.5, 1.5388417686, 0)),
           ("H", (-0.5, 1.5388417686, 0)), ("H", (-1.3090169944, 0.9510565163, 0)), ("H", (-1.6180339887, 0, 0)),
           ("H", (-1.3090169944, -0.9510565163, 0)), ("H", (-0.5, -1.5388417686, 0))],
    "pyridine": [("C", (1.3603, 0.0256, 0.0)), ("C", (0.6971, -1.2020, 0.0)), ("C", (-0.6944, -1.2184, 0.0)),
                 ("C", (-1.3895, -0.0129, 0.0)), ("C", (-0.6712, 1.1834, 0.0)), ("N", (0.6816, 1.1960, 0.0)),
                 ("H", (2.4530, 0.1083, 0.0)), ("H", (1.2665, -2.1365, 0.0)), ("H", (-1.2365, -2.1696, 0.0)),
                 ("H", (-2.4837, 0.0011, 0.0)), ("H", (-1.1569, 2.1657, 0.0))],
    "BH3": [("B", (0, 0, 0)), ("H", (0, 1, 1)), ("H", (1, 0, 1)), ("H", (1, 1, 0))],
    "BH3_eq": [("B", (0, 0, 0))] + [("H", (1.19 * np.cos(a), 1.19 * np.sin(a), 0)) for a in (0, 2 * np.pi / 3, 4 * np.pi / 3)],
}
CAS = {"H8": None, "pyridine": (8, 8), "BH3": None, "BH3_eq": None}


def hchain(n, R):
    return [("H", (0, 0, i * R)) for i in range(n)]


def orbital_entropies(civec, norb, nelec):
    (dm1a, dm1b), (dm2aa, dm2ab, dm2bb) = fci.direct_spin1.make_rdm12s(civec, norb, nelec)
    s = []
    for i in range(norb):
        nd = dm2ab[i, i, i, i]                     # <n_ia n_ib>
        pa, pb = dm1a[i, i] - nd, dm1b[i, i] - nd
        p0 = 1 - dm1a[i, i] - dm1b[i, i] + nd
        p = np.array([p0, pa, pb, nd]).real; p = p[p > 1e-14]
        s.append(float(-(p * np.log(p)).sum()))
    no = np.linalg.eigvalsh(dm1a + dm1b)[::-1]
    return np.array(s), no


def analyse(name, atoms, cas=None, basis="sto-3g"):
    mol = gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    # stability: rerun from the internal-instability direction if present
    mo1, _, stable, _ = mf.stability(return_status=True)
    if not stable:
        mf = scf.RHF(mol).run(mf.make_rdm1(mo1, mf.mo_occ))
    nelec_tot = mol.nelectron
    if cas is None:
        ncas, nelecas = mol.nao, nelec_tot
    else:
        nelecas, ncas = cas
    mc = mcscf.CASCI(mf, ncas, nelecas); mc.fcisolver.conv_tol = 1e-12
    E_cas = mc.kernel()[0]
    ne = (nelecas // 2, nelecas // 2)
    s, no = orbital_entropies(mc.ci, ncas, ne)
    c = mc.ci
    w_hf = float(abs(c[0, 0]) ** 2)
    w_max = float((np.abs(c) ** 2).max())
    ncore = mc.ncore
    frozen = list(range(ncore)) + list(range(ncore + ncas, mol.nao))
    mycc = cc.CCSD(mf, frozen=frozen or None).run(conv_tol=1e-10)
    et = mycc.ccsd_t()
    out = dict(n_ao=mol.nao, n_electrons=nelec_tot, ncore=ncore, ncas=ncas, nelecas=nelecas, E_nuc=float(mol.energy_nuc()),
               E_HF=float(mf.e_tot), E_CASCI=float(E_cas), E_CCSD=float(mycc.e_tot), E_CCSD_T=float(mycc.e_tot + et),
               dE_CCSD_T_mHa=float(1e3 * (mycc.e_tot + et - E_cas)), dE_CCSD_mHa=float(1e3 * (mycc.e_tot - E_cas)),
               E_corr_mHa=float(1e3 * (E_cas - mf.e_tot)), w_HF=w_hf, w_max_det=w_max, NOON=no.round(5).tolist(),
               s_orb=np.round(s, 4).tolist(), s_max=float(s.max()), s_sum=float(s.sum()), t1_diag=float(mycc.get_t1_diagnostic()) if hasattr(mycc, "get_t1_diagnostic") else None,
               HF_stable=bool(stable))
    print(f"{name:12s} E_HF={mf.e_tot:.5f} E_CAS={E_cas:.5f} CCSD(T)-CAS={out['dE_CCSD_T_mHa']:+.3f} mHa  "
          f"w_HF={w_hf:.3f}  NOON={no.round(3)[:ncas]}  s_max={s.max():.3f}  stable={stable}", flush=True)
    return out


if __name__ == "__main__":
    path = os.path.join(RES, "molecule_character.json")
    allres = json.load(open(path)) if os.path.exists(path) else {}
    for name in sys.argv[1:] or ["H8", "pyridine", "BH3", "BH3_eq"]:
        if name.startswith("Hchain"):                     # e.g. Hchain8_1.5
            n, R = name[6:].split("_"); atoms, cas = hchain(int(n), float(R)), None
        else:
            atoms, cas = GEOM[name], CAS[name]
        allres[name] = analyse(name, atoms, cas)
        json.dump(allres, open(path, "w"), indent=1)
