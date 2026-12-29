"""J1-J2 Heisenberg model on the triangular lattice (spin-liquid regime J2/J1 ~ 0.07-0.15) with block2.

H = J1 sum_<ij> sigma_i.sigma_j + J2 sum_<<ij>> sigma_i.sigma_j   (Pauli units, as Eq. (heisenberg) of the paper,
sigma.sigma = 4 S.S). Lattice coordinates (x, y), a1 = (1,0), a2 = (1/2, sqrt3/2); periodic in y (width W);
x periodic ("torus") or open ("cyl", YC-W cylinder). Site index i = x W + y (snake-free column ordering).
nn offsets (1,0),(0,1),(1,-1); nnn offsets (1,1),(2,-1),(1,-2).
SGB mode of block2 (spin model, S^z_tot = 0 sector). Same two stages as hchain_ct.py (prep: reference + small-M inputs; evolve: C(tau)).

usage: python spin_ct.py prep   LX W J2 --bc cyl --mins 4,8,16,32 [--mref 2000]
       python spin_ct.py evolve LX W J2 --bc cyl --min 8 [--mte 500] [--dtau 0.02] [--T 8]
"""
import os, sys, time, json, argparse, shutil, itertools
import numpy as np
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

ap = argparse.ArgumentParser()
ap.add_argument("--half", action="store_true", help="evolve to T/2, C on [0,T] (real H, real input)")
ap.add_argument("stage", choices=["prep", "inputs", "evolve"]); ap.add_argument("lx", type=int); ap.add_argument("w", type=int)
ap.add_argument("j2", type=float); ap.add_argument("--bc", default="cyl")
ap.add_argument("--mins", default="4,8,16,32"); ap.add_argument("--min", type=int, default=8)
ap.add_argument("--mref", type=int, default=2000); ap.add_argument("--mte", type=int, default=500)
ap.add_argument("--dtau", type=float, default=0.02); ap.add_argument("--T", type=float, default=8.0)
ap.add_argument("--threads", type=int, default=6); ap.add_argument("--tag", default="")
a = ap.parse_args()
N = a.lx * a.w
sysname = f"tri_{a.bc}_{a.lx}x{a.w}_J2{a.j2:.3f}"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "large", "spin")
STORE = os.path.join(os.environ.get("VNQPE_STORE", "vnqpe_store"), sysname)
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(*s):
    print(f"[{time.time() - T0:8.1f}s]", *s, flush=True)


def bonds():
    out = {}
    for x, y in itertools.product(range(a.lx), range(a.w)):
        for J, offs in ((1.0, [(1, 0), (0, 1), (1, -1)]), (a.j2, [(1, 1), (2, -1), (1, -2)])):
            if J == 0:
                continue
            for dx, dy in offs:
                x2, y2 = x + dx, (y + dy) % a.w
                if a.bc == "torus":
                    x2 %= a.lx
                elif x2 >= a.lx:
                    continue
                i, j = x * a.w + y, x2 * a.w + y2
                if i == j:
                    continue
                key = (min(i, j), max(i, j))
                out[key] = out.get(key, 0.0) + J          # small tori: equivalent bonds add up
    return out


B = bonds()


def driver(scratch):
    d = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SGB | SymmetryTypes.CPX, n_threads=a.threads,
                   stack_mem=8 << 30)
    d.initialize_system(n_sites=N, heis_twos=1, heis_twosz=0)
    return d


def mpo_of(drv, shift):
    b = drv.expr_builder()
    for (i, j), J in B.items():                        # sigma.sigma = 4 S.S = 2(S+S- + S-S+) + 4 SzSz
        b.add_term("PM", [i, j], 2.0 * J); b.add_term("MP", [i, j], 2.0 * J); b.add_term("ZZ", [i, j], 4.0 * J)
    b.add_const(-shift)
    return drv.get_mpo(b.finalize(adjust_order=True, fermionic_ops=""), iprint=0)


def exact_E0():
    """Lanczos in the S^z = 0 sector for N <= 24."""
    import scipy.sparse as sp, scipy.sparse.linalg as sla
    from math import comb
    states = np.array([s for s in range(2 ** N) if bin(s).count("1") == N // 2], dtype=np.int64)
    index = {s: k for k, s in enumerate(states)}
    rows, cols, vals = [], [], []
    diag = np.zeros(len(states))
    for (i, j), J in B.items():
        bi, bj = 1 << (N - 1 - i), 1 << (N - 1 - j)
        same = ((states & bi) > 0) == ((states & bj) > 0)
        diag += J * np.where(same, 1.0, -1.0)
        flip = np.where(~same)[0]
        for k in flip:
            rows.append(index[int(states[k] ^ bi ^ bj)]); cols.append(k); vals.append(2.0 * J)
    H = sp.csr_matrix((vals, (rows, cols)), shape=(len(states),) * 2) + sp.diags(diag)
    return float(sla.eigsh(H, k=1, which="SA", tol=1e-12)[0][0])


if a.stage == "inputs":
    # Regenerate the inputs from the stored reference: DMRG at bond dimension M started from the reference itself
    # (truncated in the first sweep). Random-start DMRG at small M converges into another lattice-symmetry sector
    # (lowest state E0 + 0.063 J on 4x6, zero ground-state overlap); starting from the reference keeps the input in
    # the ground-state sector. Overwrites IN{M} and the inputs block of the prep json (old block kept as inputs_random).
    pj = os.path.join(OUT, f"prep_{sysname}.json"); rec = json.load(open(pj))
    rec.setdefault("inputs_random", rec["inputs"]); rec["inputs"] = {}
    drv = driver(STORE); mpo = mpo_of(drv, 0.0); impo = drv.get_identity_mpo()
    ref = drv.load_mps("REF"); nref = np.sqrt(abs(drv.expectation(ref, impo, ref)))
    for m in [int(x) for x in a.mins.split(",")]:
        inp = drv.copy_mps(ref, f"IN{m}")
        drv.dmrg(mpo, inp, n_sweeps=12, bond_dims=[m] * 12, noises=[0] * 12, thrds=[1e-10] * 12, iprint=0, tol=1e-10)
        nin = np.sqrt(abs(drv.expectation(inp, impo, inp)))
        E_in = float(np.real(drv.expectation(inp, mpo, inp))) / nin ** 2
        ov = abs(drv.expectation(ref, impo, inp) / nin / nref) ** 2
        rec["inputs"][str(m)] = dict(E_in=E_in, dE=E_in - rec["E_ref"], overlap_gs=float(ov), start="reference")
        log(f"  M_in = {m:4d}: E_in - E_ref = {E_in - rec['E_ref']:9.5f} J, |<ref|in>|^2 = {ov:.5f}")
        json.dump(rec, open(pj, "w"), indent=1)
    log("inputs done"); sys.exit()


if a.stage == "prep":
    rec = dict(system=sysname, N=N, qubits=N, bonds=len(B), inputs={})
    if N <= 20:
        t1 = time.time(); rec["E_exact"] = exact_E0(); log(f"exact E0 = {rec['E_exact']:.8f} ({time.time() - t1:.0f} s)")
    shutil.rmtree(STORE, ignore_errors=True); os.makedirs(STORE)
    drv = driver(STORE)
    mpo = mpo_of(drv, 0.0); impo = drv.get_identity_mpo()
    ref = drv.get_random_mps(tag="REF", bond_dim=200, nroots=1)
    stages = []
    for m in [x for x in (200, 500, 1000, 1500, 2000, 3000) if x <= a.mref]:
        t1 = time.time()
        E = float(np.real(drv.dmrg(mpo, ref, n_sweeps=8, bond_dims=[m] * 8, noises=[1e-5] * 4 + [0] * 4,
                                   thrds=[1e-9] * 8, iprint=0, tol=1e-9)))
        _, dws, _ = drv.get_dmrg_results()
        stages.append(dict(M=m, E=E, dw=float(dws[-1]), seconds=time.time() - t1))
        log(f"reference M = {m}: E = {E:.8f}, dw {stages[-1]['dw']:.1e} ({stages[-1]['seconds']:.0f} s)")
    rec.update(ref_stages=stages, E_ref=stages[-1]["E"])
    if len(stages) >= 3:
        dw = np.array([s["dw"] for s in stages[-3:]]); en = np.array([s["E"] for s in stages[-3:]])
        rec["E_extrap"] = float(np.polyfit(dw, en, 1)[1]); log(f"extrapolated E = {rec['E_extrap']:.8f}")
    nref = np.sqrt(abs(drv.expectation(ref, impo, ref)))
    rec["E_ref_2site"] = rec["E_ref"]
    rec["E_ref"] = E_ref = float(np.real(drv.expectation(ref, mpo, ref))) / nref ** 2
    log(f"variational E_ref = {E_ref:.8f}")
    for m in [int(x) for x in a.mins.split(",")]:
        inp = drv.get_random_mps(tag=f"IN{m}", bond_dim=m, nroots=1)
        E_in = float(np.real(drv.dmrg(mpo, inp, n_sweeps=24, bond_dims=[m] * 24,
                                      noises=[1e-4] * 6 + [1e-6] * 6 + [0] * 12, thrds=[1e-10] * 24, iprint=0, tol=1e-10)))
        nin = np.sqrt(abs(drv.expectation(inp, impo, inp)))
        E_2site = E_in  # dmrg() returns the two-site (pre-truncation) energy; use the variational one
        E_in = float(np.real(drv.expectation(inp, mpo, inp))) / nin ** 2
        ov = abs(drv.expectation(ref, impo, inp) / nin / nref) ** 2
        rec["inputs"][str(m)] = dict(E_in=E_in, E_2site=E_2site, dE=E_in - rec["E_ref"], overlap_gs=float(ov))
        log(f"  M_in = {m:4d}: E_in - E_ref = {E_in - rec['E_ref']:9.5f} J, |<ref|in>|^2 = {ov:.5f}")
        json.dump(rec, open(os.path.join(OUT, f"prep_{sysname}.json"), "w"), indent=1)
    log("prep done")
    sys.exit()

prep = json.load(open(os.path.join(OUT, f"prep_{sysname}.json")))
name = f"{sysname}_Min{a.min}_Mte{a.mte}_dt{a.dtau}{a.tag}"
scr = f"/tmp/b2_{name}_{os.getpid()}"
shutil.copytree(STORE, scr)
drv = driver(scr)
inp = drv.load_mps(f"IN{a.min}")
impo = drv.get_identity_mpo()
E_shift = prep["inputs"][str(a.min)]["E_in"]
mpo_s = mpo_of(drv, E_shift)
nrm2 = abs(drv.expectation(inp, impo, inp))
n_steps = int(round(a.T / a.dtau))
Cs = np.zeros(n_steps + 1, complex); Cs[0] = 1.0
bdims, secs = [a.min], [0.0]
ket0 = drv.copy_mps(inp, "K0"); ket = drv.copy_mps(inp, "KA")
rec = dict(prep["inputs"][str(a.min)], system=sysname, m_in=a.min, mte=a.mte, dtau=a.dtau, T=a.T,
           E_ref=prep["E_ref"], E_extrap=prep.get("E_extrap"), E_exact=prep.get("E_exact"), E_shift=E_shift)
log(f"evolve {name}: overlap {rec['overlap_gs']:.5f}")
if a.half:
    from ct_half import evolve_half
    evolve_half(drv, mpo_s, inp, impo, a, rec, OUT, name + "_half", log, te=getattr(a, "te", "rk4"))
    shutil.rmtree(scr, ignore_errors=True); sys.exit()
for k in range(1, n_steps + 1):
    t1 = time.time()
    ket = drv.td_dmrg(mpo_s, ket, delta_t=1j * a.dtau, target_t=1j * a.dtau, final_mps_tag="KB" if k % 2 else "KA",
                      te_type="rk4", bond_dims=[a.mte], n_sub_sweeps=2, normalize_mps=False, hermitian=True,
                      cutoff=1e-14, iprint=0)
    Cs[k] = drv.expectation(ket0, impo, ket) / nrm2
    secs.append(time.time() - t1); bdims.append(int(ket.info.bond_dim))
    if k % 20 == 0 or k == n_steps:
        nk = abs(drv.expectation(ket, impo, ket)) / nrm2
        log(f"  tau = {k * a.dtau:7.3f}: |C| = {abs(Cs[k]):.6f}, norm = {nk:.6f}, M = {bdims[-1]}, "
            f"{np.mean(secs[-20:]):.1f} s/step")
        rec.update(steps_done=k, seconds_te=float(np.sum(secs)), norm_last=float(nk))
        np.savez(os.path.join(OUT, name + ".npz"), taus=a.dtau * np.arange(k + 1), C_shift=Cs[:k + 1],
                 E_shift=E_shift, bdims=np.array(bdims), secs=np.array(secs))
        json.dump(rec, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
log("done")
shutil.rmtree(scr, ignore_errors=True)
