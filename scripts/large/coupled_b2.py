"""Coupled system-pointer TDVP for molecules beyond the in-house code, with block2 (SZ|CPX), and the C(tau) route on the
very same input state, for a set of DMRG input bond dimensions.

Pointer qubit j (j = 1..r, j = 1 most significant, p_j = 2^-j (1 - Z_j)/2) is encoded dual-rail: one alpha electron in
two extra spatial orbitals (A_j, B_j); |0> = A occupied, |1> = B occupied, so p_j = 2^-j n_{B_j alpha} and
|+> = (c+_A + c+_B)/sqrt2 |vac> keeps N and S_z fixed.  Sites: n_orb system orbitals, then A_1 B_1 ... A_r B_r.

Inputs: DMRG on the combined chain with H_sys + penalties that pin each pointer pair to |+> (one alpha, no beta), so
the input is (DMRG state of bond dimension M) x |+>^r and both routes start from the identical MPS.
  coupled : td_dmrg under (H_sys - E_shift) x p, readout rho_p[z,z'] = <Psi| (|z'><z| x 1) |Psi>  ->  P(x;t), S(t)
  C route : td_dmrg under H_sys - E_shift (pointer idle), C(tau) = <Psi0|Psi(tau)>
usage: python coupled_b2.py N R --r 4 --mins 4,8,16 --mref 1000 --mte 250 --T 10 --threads 8
"""
import os, sys, json, time, argparse, itertools, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int); ap.add_argument("R", type=float)
ap.add_argument("--r", type=int, default=4); ap.add_argument("--mins", default="4,8,16")
ap.add_argument("--mref", type=int, default=1000); ap.add_argument("--mte", type=int, default=250)
ap.add_argument("--dt", type=float, default=0.05); ap.add_argument("--T", type=float, default=10.0)
ap.add_argument("--every", type=int, default=4, help="pointer readout every k steps")
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--from_ref", action="store_true"); ap.add_argument("--tag", default="")
ap.add_argument("--test", action="store_true")
a = ap.parse_args()

from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from pyscf import gto, scf, lo, ao2mo

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "large", "coupled"); os.makedirs(OUT, exist_ok=True)
name = f"H{a.n}_R{a.R:.2f}_r{a.r}{a.tag}"
T0 = time.time()
def log(*s):
    print(f"[{time.time() - T0:9.1f}s]", *s, flush=True)

# ---------------------------------------------------------------- Hamiltonian (Loewdin AOs in chain order, as hchain_ct)
mol = gto.M(atom=[("H", (0, 0, a.R * i)) for i in range(a.n)], basis="sto-3g", unit="angstrom", verbose=0)
C = lo.orth_ao(mol, "lowdin")
h1e = C.T @ scf.hf.get_hcore(mol) @ C
g2e = ao2mo.restore(1, ao2mo.kernel(mol, C), a.n)
ecore = mol.energy_nuc()
no, r = a.n, a.r
A = [no + 2 * j for j in range(r)]; B = [no + 2 * j + 1 for j in range(r)]
n_sites = no + 2 * r

scr = f"/tmp/b2c_{name}_{os.getpid()}"
drv = DMRGDriver(scratch=scr, symm_type=SymmetryTypes.SZ | SymmetryTypes.CPX, n_threads=a.threads, stack_mem=8 << 30)
drv.initialize_system(n_sites=n_sites, n_elec=a.n + r, spin=r)


def add_hsys(b, scale=1.0, tail="", tail_idx=(), shift=0.0):
    """scale * (H_sys + (ecore - shift)) [x tail operator]; qc conventions of block2 (g2e in chemists' notation)."""
    t, ti = tail, list(tail_idx)
    for p in range(no):
        for q in range(no):
            if abs(h1e[p, q]) > 1e-12:
                b.add_term("cd" + t, [p, q] + ti, scale * h1e[p, q])
                b.add_term("CD" + t, [p, q] + ti, scale * h1e[p, q])
    for p, q, rr, s in itertools.product(range(no), repeat=4):
        v = g2e[p, q, rr, s]
        if abs(v) > 1e-12:
            v *= 0.5 * scale
            b.add_term("ccdd" + t, [p, rr, s, q] + ti, v)
            b.add_term("cCDd" + t, [p, rr, s, q] + ti, v)
            b.add_term("CcdD" + t, [p, rr, s, q] + ti, v)
            b.add_term("CCDD" + t, [p, rr, s, q] + ti, v)
    c0 = scale * (ecore - shift)
    if abs(c0) > 0:
        if t:
            b.add_term(t, ti, c0)
        else:
            b.add_term("", [], c0)


def mpo_sys(shift, penalty=False, lam=5.0):
    b = drv.expr_builder()
    add_hsys(b, shift=shift)
    if penalty:            # -lam (c+_A c_B + h.c.) pins |+>; lam*(nA+nB-1)^2 and lam*(beta occupation) fix one alpha
        for j in range(r):
            b.add_term("cd", [A[j], B[j]], -lam); b.add_term("cd", [B[j], A[j]], -lam)
            for x in (A[j], B[j]):
                b.add_term("cd", [x, x], -lam); b.add_term("CD", [x, x], lam)
            b.add_term("cdcd", [A[j], A[j], B[j], B[j]], 2 * lam)
            b.add_term("", [], lam)
    return drv.get_mpo(b.finalize(adjust_order=True, fermionic_ops="cdCD"), iprint=0)


def mpo_coupled(shift):
    b = drv.expr_builder()
    for j in range(r):
        add_hsys(b, scale=2.0 ** -(j + 1), tail="cd", tail_idx=(B[j], B[j]), shift=shift)
    return drv.get_mpo(b.finalize(adjust_order=True, fermionic_ops="cdCD"), iprint=0)


def mpo_single(ops, idx):
    b = drv.expr_builder(); b.add_term(ops, idx, 1.0)
    return drv.get_mpo(b.finalize(adjust_order=True, fermionic_ops="cdCD"), iprint=0)


bits = lambda z: [(z >> (r - 1 - j)) & 1 for j in range(r)]       # big-endian, j = 0 is the most significant qubit
rho_mpos = {}
for z in range(2 ** r):
    for zp in range(z, 2 ** r):
        ops, idx = "", []
        for j, (bz, bp) in enumerate(zip(bits(z), bits(zp))):   # operator |zp><z| on pair j
            src, dst = (B[j] if bz else A[j]), (B[j] if bp else A[j])
            ops += "cd"; idx += [dst, src]
        rho_mpos[(z, zp)] = mpo_single(ops, idx)
log(f"built {len(rho_mpos)} pointer-readout MPOs")


def pointer_rho(ket, n2):
    rho = np.zeros((2 ** r, 2 ** r), complex)
    for (z, zp), m in rho_mpos.items():
        v = drv.expectation(ket, m, ket) / n2          # <Psi| |zp><z| |Psi> = rho[z, zp]
        rho[z, zp] = v; rho[zp, z] = np.conj(v)
    return rho


def readout(rho):
    F = np.exp(2j * np.pi * np.outer(np.arange(2 ** r), np.arange(2 ** r)) / 2 ** r) / np.sqrt(2 ** r)
    P = np.real(np.diag(F.conj().T @ rho @ F))
    w = np.clip(np.linalg.eigvalsh(rho), 1e-16, None)
    return P, float(-(w * np.log(w)).sum())


# ---------------------------------------------------------------- reference and inputs on the combined chain
impo = drv.get_identity_mpo()
hp = mpo_sys(0.0, penalty=True)
mins = [int(x) for x in a.mins.split(",")]
rec = dict(n=a.n, R=a.R, r=r, mte=a.mte, dt=a.dt, T=a.T, inputs={})
ref = drv.get_random_mps("REF", bond_dim=200, nroots=1)
sched = [m for m in (200, 400, 700) if m < a.mref] + [a.mref]
E_ref = drv.dmrg(hp, ref, n_sweeps=4 * len(sched) + 6, bond_dims=sum([[m] * 4 for m in sched], []) + [a.mref] * 6,
                 noises=[1e-4] * (4 * len(sched)) + [0] * 6, thrds=[1e-8] * (4 * len(sched) + 6), iprint=0)
hs0 = mpo_sys(0.0)
nref = abs(drv.expectation(ref, impo, ref))
E_ref = float(np.real(drv.expectation(ref, hs0, ref)) / nref)
rec["E_ref"] = E_ref
log(f"reference M = {a.mref}: E = {E_ref:.8f}")
mins_bad = []
for m in mins:
    if a.from_ref:   # truncate the reference to M and sweep without noise: input stays in the reference's basin
        k = drv.copy_mps(ref, f"IN{m}")
        drv.dmrg(hp, k, n_sweeps=12, bond_dims=[m] * 12, noises=[0] * 12, thrds=[1e-10] * 12, iprint=0)
    else:
        k = drv.get_random_mps(f"IN{m}", bond_dim=m, nroots=1)
        drv.dmrg(hp, k, n_sweeps=12, bond_dims=[m] * 12, noises=[1e-4] * 6 + [0] * 6, thrds=[1e-8] * 12, iprint=0)
    n2 = abs(drv.expectation(k, impo, k))
    E_in = float(np.real(drv.expectation(k, hs0, k)) / n2)
    ov = float(abs(drv.expectation(ref, impo, k)) ** 2 / n2 / nref)
    P0, S0 = readout(pointer_rho(k, n2))
    rec["inputs"][str(m)] = dict(E_in=E_in, dE_in=E_in - E_ref, overlap_gs=ov, S0=S0, P0_sum=float(P0.sum()))
    if abs(P0.sum() - 1) > 1e-6:   # pointer left the one-electron-per-rail sector: the readout would be all zeros
        log(f"  M_in = {m}: pointer sector broken (sum P0 = {P0.sum():.3e}); input skipped"); mins_bad.append(m)
    log(f"  M_in = {m}: E_in - E_ref = {1e3 * (E_in - E_ref):8.3f} mHa, overlap {ov:.5f}, pointer S0 = {S0:.1e} "
        f"(must be ~0: pointer in |+>), P0 = {np.round(P0[:3], 4)}")
json.dump(rec, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
if a.test:   # my term conventions against block2's own qc MPO (integrals padded with the pointer orbitals)
    h1p = np.zeros((n_sites, n_sites)); h1p[:no, :no] = h1e
    g2p = np.zeros((n_sites,) * 4); g2p[:no, :no, :no, :no] = g2e
    qc = drv.get_qc_mpo(h1e=h1p, g2e=g2p, ecore=ecore, iprint=0)
    for m in mins:
        k = drv.load_mps(f"IN{m}"); n2 = abs(drv.expectation(k, impo, k))
        log(f"  check M_in = {m}: <H> mine {np.real(drv.expectation(k, hs0, k)) / n2:.10f}, "
            f"block2 qc {np.real(drv.expectation(k, qc, k)) / n2:.10f}")
    sys.exit()

# ---------------------------------------------------------------- both routes for each input
n_steps = int(round(a.T / a.dt))
for m in [x for x in mins if x not in mins_bad]:
    k0 = drv.load_mps(f"IN{m}"); n2 = abs(drv.expectation(k0, impo, k0))
    E_shift = rec["inputs"][str(m)]["E_in"]
    hc, hs = mpo_coupled(E_shift), mpo_sys(E_shift)
    out = {}
    for route, H in (("C", hs), ("coupled", hc)):
        ket = drv.copy_mps(k0, f"{route}A"); ts, Ps, Ss, Cs, chis, secs = [0.0], [], [], [1.0], [m], []
        P, S = readout(pointer_rho(k0, n2)); Ps.append(P); Ss.append(S)
        for s in range(1, n_steps + 1):
            t1 = time.time()
            ket = drv.td_dmrg(H, ket, delta_t=1j * a.dt, target_t=1j * a.dt, final_mps_tag=f"{route}{'B' if s % 2 else 'A'}",
                              te_type="rk4", bond_dims=[a.mte], n_sub_sweeps=2, normalize_mps=False, hermitian=True,
                              cutoff=1e-14, iprint=0)
            secs.append(time.time() - t1); chis.append(int(ket.info.bond_dim))
            if route == "C":
                Cs.append(drv.expectation(k0, impo, ket) / n2)
            elif s % a.every == 0:
                P, S = readout(pointer_rho(ket, n2)); ts.append(s * a.dt); Ps.append(P); Ss.append(S)
            if s % 20 == 0:
                log(f"M_in {m} {route}: t = {s * a.dt:6.2f}, chi = {chis[-1]}, {np.mean(secs[-20:]):.1f} s/step"
                    + (f", S = {Ss[-1]:.3f}" if route == "coupled" else f", |C| = {abs(Cs[-1]):.4f}"))
        out[route] = dict(ts=np.array(ts), P=np.array(Ps), S=np.array(Ss), C=np.array(Cs), chis=np.array(chis),
                          secs=np.array(secs))
    np.savez(os.path.join(OUT, f"{name}_Min{m}_Mte{a.mte}.npz", ), E_shift=E_shift, dt=a.dt, r=r,
             **{f"{rt}_{kk}": v for rt, d in out.items() for kk, v in d.items()})
    log(f"M_in {m} done")
shutil.rmtree(scr, ignore_errors=True)
log("all done")
