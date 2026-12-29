"""Whole correlated space of the increment run (DIR/whole.npz): SU2 DMRG reference with bond-dimension stages and
linear extrapolation in the discarded weight; CCSD(T) of the same frozen-core problem for context.

usage: python whole_ref.py DIR --ms 500,1000,2000,3000 --threads 48
"""
import os, sys, time, json, argparse, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--ms", default="500,1000,2000,3000"); ap.add_argument("--threads", type=int, default=48)
ap.add_argument("--scratch", default="/tmp"); ap.add_argument("--stack_gb", type=int, default=150)
ap.add_argument("--skip_cc", action="store_true")
a = ap.parse_args()
T0 = time.time()
d = np.load(os.path.join(a.dir, "whole.npz"))
h1e, g2e, ecore, ne, no = d["h1e"], d["g2e"], float(d["ecore"]), int(d["ne"]), int(d["no"])
spin = int(d["spin"]) if "spin" in d.files else 0
out = os.path.join(a.dir, "whole_ref.json")
rec = dict(ne=ne, no=no, stages=[])
if a.skip_cc and os.path.exists(out):
    rec.update({k: v for k, v in json.load(open(out)).items() if k.startswith("E_") and k != "E_extrap"})

def run_cc():
    # CCSD(T) on the same Hamiltonian (orbitals of whole.npz are an orthonormal basis; HF = first ne/2 orbitals doubly occ.)
    from pyscf import gto, scf, cc, ao2mo
    m = gto.M(verbose=0); m.nelectron = ne; m.spin = spin; m.incore_anyway = True
    mf = (scf.ROHF(m) if spin else scf.RHF(m)); mf.get_hcore = lambda *x: h1e; mf.get_ovlp = lambda *x: np.eye(no); mf.energy_nuc = lambda *x: ecore
    mf._eri = ao2mo.restore(8, g2e, no)
    mf.conv_tol = 1e-12
    if spin:
        na_, nb_ = (ne + spin) // 2, (ne - spin) // 2
        mf.kernel(dm0=np.array([np.diag([1.0] * na_ + [0.0] * (no - na_)), np.diag([1.0] * nb_ + [0.0] * (no - nb_))]))
        mycc = cc.UCCSD(mf).run(conv_tol=1e-10)           # ROHF reference, spin-unrestricted CCSD(T)
    else:
        mf.kernel(dm0=np.diag([2.0] * (ne // 2) + [0.0] * (no - ne // 2)))
        mycc = cc.CCSD(mf).run(conv_tol=1e-10)
    rec.update(E_rhf=float(mf.e_tot), E_ccsd=float(mycc.e_tot), E_ccsd_t=float(mycc.e_tot + mycc.ccsd_t()))
    print(f"[{time.time() - T0:7.0f}s] RHF {rec['E_rhf']:.8f}  CCSD {rec['E_ccsd']:.8f}  CCSD(T) {rec['E_ccsd_t']:.8f}", flush=True)
    json.dump(rec, open(out, "w"), indent=1)


if not a.skip_cc:
    try:
        run_cc()
    except Exception as e:                                   # never let the CC context kill the DMRG reference
        print(f"CC failed: {e!r}", flush=True)

from pyblock2.driver.core import DMRGDriver, SymmetryTypes
scr = os.path.join(a.scratch, f"b2whole_{os.getpid()}")
drv = DMRGDriver(scratch=scr, symm_type=SymmetryTypes.SU2, n_threads=a.threads, stack_mem=a.stack_gb << 30)
drv.initialize_system(n_sites=no, n_elec=ne, spin=spin)
idx = drv.orbital_reordering(h1e, g2e)
h1r, g2r = h1e[idx][:, idx], g2e[idx][:, idx][:, :, idx][:, :, :, idx]
mpo = drv.get_qc_mpo(h1e=h1r, g2e=g2r, ecore=ecore, iprint=0)
ms = [int(x) for x in a.ms.split(",")]
ket = drv.get_random_mps(tag="GS", bond_dim=ms[0], nroots=1)
for M in ms:
    t1 = time.time()
    E = float(drv.dmrg(mpo, ket, n_sweeps=10, bond_dims=[M] * 10, noises=[1e-4] * 3 + [1e-5] * 3 + [0] * 4,
                       thrds=[1e-8] * 10, iprint=0, tol=1e-9))
    _, dws, _ = drv.get_dmrg_results()
    rec["stages"].append(dict(M=M, E=E, dw=float(np.max(dws[-1:])), seconds=time.time() - t1))
    if len(rec["stages"]) >= 3:
        dw = np.array([s["dw"] for s in rec["stages"][-3:]]); en = np.array([s["E"] for s in rec["stages"][-3:]])
        rec["E_extrap"] = float(np.polyfit(dw, en, 1)[1])
    print(f"[{time.time() - T0:7.0f}s] M = {M}: E = {E:.8f}, dw {rec['stages'][-1]['dw']:.2e}"
          + (f", extrapolated {rec['E_extrap']:.8f}" if "E_extrap" in rec else ""), flush=True)
    json.dump(rec, open(out, "w"), indent=1)
shutil.rmtree(scr, ignore_errors=True)
print("whole_ref done", flush=True)
