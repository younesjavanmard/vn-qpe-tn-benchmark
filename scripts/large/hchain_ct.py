"""Autocorrelation C(tau) of DMRG inputs for linear hydrogen chains with block2.

H_n, STO-3G, bond length R (Angstrom), Loewdin-orthogonalised AOs in chain order (local basis, good for DMRG).
  prep   : reference ground state (DMRG up to M_ref; FCI with pyscf when n <= 12) and inputs = DMRG converged at
           small bond dimensions M_in (the "pre-trained" states); energies, ground-state overlaps; MPS kept on disk.
  evolve : C(tau) = <in| exp(-i (H - E_shift) tau) |in> for one input, by time-step-targeting TD-DMRG
           (complex SZ MPS, bond dimension cap M_te, step dtau).  C(tau) = exp(-i E_shift tau) C_shift(tau).
The pointer readout for any pointer size r follows from C: rho_p[z,z'] = 2^-r C(t (z-z')/2^r).
block2 SZ bond dimensions count spatial-orbital sites (4 states per site), not qubit-MPS bond dimensions.

usage: python hchain_ct.py prep   N R --mins 2,4,8,16 [--mref 1000]
       python hchain_ct.py evolve N R --min 4 [--mte 250] [--dtau 0.05] [--T 20] [--tag X]
"""
import os, sys, time, json, argparse, shutil
import numpy as np
from pyscf import gto, scf, lo, ao2mo, fci
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

ap = argparse.ArgumentParser()
ap.add_argument("--half", action="store_true", help="evolve to T/2, C on [0,T] (real H, real input)")
ap.add_argument("stage", choices=["prep", "evolve"]); ap.add_argument("n", type=int); ap.add_argument("R", type=float)
ap.add_argument("--mins", default="2,4,8,16"); ap.add_argument("--min", type=int, default=4)
ap.add_argument("--mref", type=int, default=1000); ap.add_argument("--mte", type=int, default=250)
ap.add_argument("--dtau", type=float, default=0.05); ap.add_argument("--T", type=float, default=20.0)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--tag", default="")
ap.add_argument("--te", default="rk4")
a = ap.parse_args()
sysname = f"H{a.n}_R{a.R:.2f}"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "large", "hchain")
STORE = os.path.join(os.environ.get("VNQPE_STORE", "vnqpe_store"), sysname)            # persistent MPS of prep stage
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*s):
    print(f"[{time.time() - T0:8.1f}s]", *s, flush=True)


mol = gto.M(atom=[("H", (0, 0, i * a.R)) for i in range(a.n)], basis="sto-3g", unit="angstrom", verbose=0)
mf = scf.RHF(mol).run()
C = lo.orth_ao(mol, "lowdin")
h1e = C.T @ mf.get_hcore() @ C
g2e = ao2mo.restore(1, ao2mo.full(mol, C), a.n)
ecore = mol.energy_nuc()


def driver(scratch):
    d = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SZ | SymmetryTypes.CPX, n_threads=a.threads,
                   stack_mem=8 << 30)
    d.initialize_system(n_sites=a.n, n_elec=a.n, spin=0)
    return d


if a.stage == "prep":
    rec = dict(n=a.n, R=a.R, mref=a.mref, E_rhf=float(mf.e_tot), inputs={})
    if a.n <= 12:
        rec["E_fci"] = float(fci.direct_spin1.FCI().kernel(h1e, g2e, a.n, (a.n // 2, a.n // 2), ecore=ecore)[0])
    shutil.rmtree(STORE, ignore_errors=True)
    os.makedirs(STORE)
    drv = driver(STORE)
    mpo = drv.get_qc_mpo(h1e=h1e, g2e=g2e, ecore=ecore, iprint=0)
    impo = drv.get_identity_mpo()
    t1 = time.time()
    ref = drv.get_random_mps(tag="REF", bond_dim=200, nroots=1)
    ms = sorted({m for m in (200, 400, 700) if m < a.mref} | {a.mref})
    bd = sum([[m] * 4 for m in ms], []) + [a.mref] * 6
    E_ref = float(np.real(drv.dmrg(mpo, ref, n_sweeps=len(bd), bond_dims=bd,
                                   noises=[1e-4] * 4 + [1e-5] * (len(bd) - 10) + [0] * 6,
                                   thrds=[1e-8] * len(bd), iprint=0, tol=1e-9)))
    # extrapolation proxy: energy one bond dimension lower
    rec.update(E_ref=E_ref, t_ref=time.time() - t1)
    log(f"{sysname}: E_RHF {mf.e_tot:.8f}, E_ref(M={a.mref}) {E_ref:.8f}" +
        (f", E_ref - E_FCI = {E_ref - rec['E_fci']:.1e}" if "E_fci" in rec else "") + f" ({rec['t_ref']:.0f} s)")
    nref = np.sqrt(abs(drv.expectation(ref, impo, ref)))
    rec["E_ref_2site"] = rec["E_ref"]
    rec["E_ref"] = E_ref = float(np.real(drv.expectation(ref, mpo, ref))) / nref ** 2
    log(f"variational E_ref = {E_ref:.8f}")
    for m in [int(x) for x in a.mins.split(",")]:
        inp = drv.get_random_mps(tag=f"IN{m}", bond_dim=m, nroots=1)
        E_in = float(np.real(drv.dmrg(mpo, inp, n_sweeps=30, bond_dims=[m] * 30,
                                      noises=[1e-4] * 6 + [1e-6] * 6 + [0] * 18, thrds=[1e-10] * 30, iprint=0, tol=1e-10)))
        nin = np.sqrt(abs(drv.expectation(inp, impo, inp)))
        E_2site = E_in  # dmrg() returns the two-site (pre-truncation) energy; use the variational one
        E_in = float(np.real(drv.expectation(inp, mpo, inp))) / nin ** 2
        ov = abs(drv.expectation(ref, impo, inp) / nin / nref) ** 2
        rec["inputs"][str(m)] = dict(E_in=E_in, E_2site=E_2site, dE=E_in - E_ref, overlap_gs=float(ov))
        log(f"  M_in = {m:3d}: E_in - E_ref = {1e3 * (E_in - E_ref):9.3f} mHa, |<ref|in>|^2 = {ov:.5f}")
    json.dump(rec, open(os.path.join(OUT, f"prep_{sysname}.json"), "w"), indent=1)
    log("prep done")
    sys.exit()

# ---------------------------------------------------------------- evolve one input
prep = json.load(open(os.path.join(OUT, f"prep_{sysname}.json")))
name = f"{sysname}_Min{a.min}_Mte{a.mte}_dt{a.dtau}{a.tag}"
scr = f"/tmp/b2_{name}_{os.getpid()}"
shutil.copytree(STORE, scr)
drv = driver(scr)
inp = drv.load_mps(f"IN{a.min}")
impo = drv.get_identity_mpo()
E_shift = prep["inputs"][str(a.min)]["E_in"]
mpo_s = drv.get_qc_mpo(h1e=h1e, g2e=g2e, ecore=ecore - E_shift, iprint=0)
nrm2 = abs(drv.expectation(inp, impo, inp))
n_steps = int(round(a.T / a.dtau))
Cs = np.zeros(n_steps + 1, complex); Cs[0] = 1.0
bdims, secs = [a.min], [0.0]
ket0 = drv.copy_mps(inp, "K0")
ket = drv.copy_mps(inp, "KA")
rec = dict(prep["inputs"][str(a.min)], n=a.n, R=a.R, m_in=a.min, mte=a.mte, dtau=a.dtau, T=a.T, te=a.te,
           E_ref=prep["E_ref"], E_shift=E_shift)
log(f"evolve {name}: overlap {rec['overlap_gs']:.5f}")
if a.half:
    from ct_half import evolve_half
    evolve_half(drv, mpo_s, inp, impo, a, rec, OUT, name + "_half", log, te=getattr(a, "te", "rk4"))
    shutil.rmtree(scr, ignore_errors=True); sys.exit()
for k in range(1, n_steps + 1):
    t1 = time.time()
    ket = drv.td_dmrg(mpo_s, ket, delta_t=1j * a.dtau, target_t=1j * a.dtau, final_mps_tag="KB" if k % 2 else "KA",
                      te_type=a.te, bond_dims=[a.mte], n_sub_sweeps=2, normalize_mps=False, hermitian=True,
                      cutoff=1e-14, iprint=0)
    Cs[k] = drv.expectation(ket0, impo, ket) / nrm2
    secs.append(time.time() - t1); bdims.append(int(ket.info.bond_dim))
    if k % 20 == 0 or k == n_steps:
        nk = abs(drv.expectation(ket, impo, ket)) / nrm2
        log(f"  tau = {k * a.dtau:7.3f}: |C| = {abs(Cs[k]):.6f}, norm = {nk:.6f}, M = {bdims[-1]}, "
            f"{np.mean(secs[-20:]):.2f} s/step")
        rec.update(steps_done=k, seconds_te=float(np.sum(secs)), norm_last=float(nk))
        np.savez(os.path.join(OUT, name + ".npz"), taus=a.dtau * np.arange(k + 1), C_shift=Cs[:k + 1],
                 E_shift=E_shift, bdims=np.array(bdims), secs=np.array(secs))
        json.dump(rec, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
log("done")
shutil.rmtree(scr, ignore_errors=True)
