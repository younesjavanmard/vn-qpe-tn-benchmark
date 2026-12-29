"""vN-QPE of a whole molecular problem (integrals in DIR/whole.npz) with a bond-dimension-limited DMRG input.

  prep   : SU2 DMRG inputs at bond dimensions --mins (default 50,100,200), each continued from the previous one
           (noise first, then noiseless sweeps), energies stored; converted SU2 -> SZ -> complex SZ for the evolution.
  evolve : C(tau) of one input by block2 TD-DMRG (time-step targeting, RK4), half-time route (ct_half.py),
           bond dimension --mte, step --dtau, C on [0, T].
The DMRG reference at large bond dimension (500 ... 3000, extrapolated) comes from whole_ref.py on the same integrals.

usage: python whole_qpe.py prep   DIR --mins 50,100,200 --threads 64
       python whole_qpe.py evolve DIR --min 200 --mte 500 --T 30 --dtau 0.05 --threads 64
"""
import os, sys, time, json, argparse, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["prep", "evolve"]); ap.add_argument("dir")
ap.add_argument("--mins", default="50,100,200"); ap.add_argument("--min", type=int, default=200)
ap.add_argument("--mte", type=int, default=500); ap.add_argument("--dtau", type=float, default=0.05)
ap.add_argument("--T", type=float, default=30.0); ap.add_argument("--threads", type=int, default=64)
ap.add_argument("--stack_gb", type=int, default=150); ap.add_argument("--tag", default="")
ap.add_argument("--te", default="rk4", choices=["rk4", "tdvp"])
ap.add_argument("--warm", type=int, default=0)   # >0: first converge at this bond dimension, then truncate to each --mins
a = ap.parse_args()
T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pyblock2.driver.core import DMRGDriver, SymmetryTypes   # noqa: E402


def log(*s):
    print(f"[{time.time() - T0:8.1f}s]", *s, flush=True)


d = np.load(os.path.join(a.dir, "whole.npz"))
h1e, g2e, ecore, ne, no = d["h1e"], d["g2e"], float(d["ecore"]), int(d["ne"]), int(d["no"])
spin = int(d["spin"]) if "spin" in d.files else 0
OUT = os.path.join(a.dir, "whole_qpe"); os.makedirs(OUT, exist_ok=True)
STORE = os.path.join(OUT, "store")          # MPS of the inputs (a few hundred files; deleted with the run directory)


def driver(scr, kind):
    st = {"cpx": SymmetryTypes.SZ | SymmetryTypes.CPX, "sz": SymmetryTypes.SZ, "su2": SymmetryTypes.SU2}[kind]
    dr = DMRGDriver(scratch=scr, symm_type=st, n_threads=a.threads, stack_mem=a.stack_gb << 30)
    dr.initialize_system(n_sites=no, n_elec=ne, spin=spin)
    return dr


if a.stage == "prep":
    shutil.rmtree(STORE, ignore_errors=True); os.makedirs(STORE)
    # open shell: SZ DMRG directly (block2 SU2->SZ conversion of non-singlet MPS is not reliable); M then in SZ units
    drv = driver(STORE, "sz" if spin else "su2")
    idx = drv.orbital_reordering(h1e, g2e); np.save(os.path.join(STORE, "reorder.npy"), idx)
    h1r, g2r = h1e[idx][:, idx], g2e[idx][:, idx][:, :, idx][:, :, :, idx]
    mpo = drv.get_qc_mpo(h1e=h1r, g2e=g2r, ecore=ecore, iprint=0); impo = drv.get_identity_mpo()
    mins = [int(x) for x in a.mins.split(",")]
    ket = drv.get_random_mps(tag="WORK", bond_dim=max(mins[0], a.warm), nroots=1)
    if a.warm:      # random starts at small M can stall above HF; warm start from a converged larger-M state
        Ew = drv.dmrg(mpo, ket, n_sweeps=12, bond_dims=[a.warm] * 12, noises=[1e-4] * 4 + [1e-5] * 4 + [0] * 4,
                      thrds=[1e-8] * 12, iprint=0, tol=1e-9)
        log(f"warm start M = {a.warm}: E = {float(Ew):.8f}")
    rec = dict(ne=ne, no=no, qubits=2 * no, inputs={})
    for m in mins:
        t1 = time.time()
        drv.dmrg(mpo, ket, n_sweeps=20, bond_dims=[m] * 20, noises=[1e-4] * 4 + [1e-5] * 4 + [1e-6] * 4 + [0] * 8,
                 thrds=[1e-8] * 12 + [1e-10] * 8, iprint=0, tol=1e-10)
        _, dws, _ = drv.get_dmrg_results()
        nk = np.sqrt(abs(drv.expectation(ket, impo, ket)))
        E = float(np.real(drv.expectation(ket, mpo, ket))) / nk ** 2
        if spin:
            drv.copy_mps(ket, f"ZIN{m}")
            try:
                s2 = float(np.real(drv.expectation(ket, drv.get_spin_square_mpo(iprint=0), ket))) / nk ** 2
            except Exception:
                s2 = float("nan")
        else:
            inp = drv.copy_mps(ket, f"RIN{m}")
            drv.mps_change_to_sz(inp, f"ZIN{m}"); s2 = 0.0
        rec["inputs"][str(m)] = dict(E_in=E, dw=float(np.max(dws[-1:])), S2=s2, seconds=time.time() - t1)
        log(f"input M = {m}: E = {E:.8f} (variational), discarded weight {rec['inputs'][str(m)]['dw']:.1e}, S^2 {s2:.4f}, "
            f"{time.time() - t1:.0f} s")
        json.dump(rec, open(os.path.join(OUT, "prep.json"), "w"), indent=1)
    dz = driver(STORE, "sz")
    for m in mins:
        z = dz.load_mps(f"ZIN{m}"); rec["inputs"][str(m)]["bond_sz"] = int(z.info.bond_dim)
        dz.mps_change_complex(z, f"IN{m}")
    json.dump(rec, open(os.path.join(OUT, "prep.json"), "w"), indent=1)
    log("prep done: SZ bond dimensions " + str({k: v["bond_sz"] for k, v in rec["inputs"].items()}))
    sys.exit()

prep = json.load(open(os.path.join(OUT, "prep.json")))
name = f"whole_Min{a.min}_Mte{a.mte}_dt{a.dtau}{a.tag}" + ("_tdvp" if a.te == "tdvp" else "")
scr = os.path.join(os.environ.get("B2SCR", "/tmp"), f"b2w_{name}_{os.getpid()}")   # /tmp is RAM on some hosts
shutil.copytree(STORE, scr)
drv = driver(scr, "cpx")
idx = np.load(os.path.join(scr, "reorder.npy"))
h1r, g2r = h1e[idx][:, idx], g2e[idx][:, idx][:, :, idx][:, :, :, idx]
inp = drv.load_mps(f"IN{a.min}"); impo = drv.get_identity_mpo()
E_shift = prep["inputs"][str(a.min)]["E_in"]
mpo_s = drv.get_qc_mpo(h1e=h1r, g2e=g2r, ecore=ecore - E_shift, iprint=0)
ref = {}
wj = os.path.join(a.dir, "whole_ref.json")
if os.path.exists(wj):
    ref = json.load(open(wj))
E_ref = ref.get("E_extrap", (ref.get("stages") or [{}])[-1].get("E", E_shift)) if ref else E_shift
run = dict(prep["inputs"][str(a.min)], m_in=a.min, mte=a.mte, dtau=a.dtau, T=a.T, E_ref=E_ref, E_shift=E_shift,
           overlap_gs=float("nan"), qubits=2 * no)
from ct_half import evolve_half   # noqa: E402
log(f"evolve {name}: E_in {E_shift:.8f}, threads {a.threads}")
run["te"] = a.te
evolve_half(drv, mpo_s, inp, impo, a, run, OUT, name + "_half", log, te=a.te)
shutil.rmtree(scr, ignore_errors=True)
log("done")
