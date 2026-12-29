"""Half-time route to the autocorrelation function for real Hamiltonians and real inputs.

For real H and a real input psi, psi(tau)^* = psi(-tau), hence
    C(tau_a + tau_b) = <psi(tau_a)^* | psi(tau_b)>  (bilinear, no complex conjugation of the ket),
so one evolution to T/2 gives C on the full grid 0, dtau, ..., T:
    C(2k dtau)   = <conj psi_k | psi_k>,   C((2k-1) dtau) = <conj psi_{k-1} | psi_k>.
block2's expectation(bra, I, ket) conjugates the bra, so the bra is conj(psi) with its tensors conjugated.
DMRG in complex mode returns phase * (real + small imaginary part); realify() removes the phase and projects on the
real part (MPS addition psi + psi^*), compressed to bond dimension `bond`.
Checked on H6 (block2 SZ|CPX, rk4): agrees with direct evolution to 2e-5 at dtau = 0.05, difference shrinking with dtau.
"""
import time, json, os
import numpy as np


def conj_mps(drv, mps, tag):
    c = drv.copy_mps(mps, tag)
    for i in range(c.n_sites):
        c.load_tensor(i); c.tensors[i].conjugate(); c.save_tensor(i); c.unload_tensor(i)
    return c


def realify(drv, mps, impo, bond):
    c0 = drv.expectation(conj_mps(drv, mps, "RC"), impo, mps)
    p = drv.copy_mps(mps, "RP"); i = p.center
    p.load_tensor(i); p.tensors[i].iscale(complex(np.exp(-0.5j * np.angle(c0)))); p.save_tensor(i); p.unload_tensor(i)
    out = drv.copy_mps(p, "RR")
    drv.addition(out, p, conj_mps(drv, p, "RQ"), bra_bond_dims=[bond], ket_a_bond_dims=[bond], ket_b_bond_dims=[bond],
                 n_sweeps=8)
    n_out = abs(drv.expectation(out, impo, out)); n_in = abs(drv.expectation(mps, impo, mps))
    ov = abs(drv.expectation(mps, impo, out)) ** 2 / n_out / n_in
    resid = 1 - abs(drv.expectation(conj_mps(drv, out, "RZ"), impo, out)) / n_out
    return out, ov, resid


def evolve_half(drv, mpo_s, inp, impo, a, rec, out_dir, name, log, te="rk4"):
    """Evolve to T/2 with step a.dtau; store C_shift on the grid 0, dtau, ..., 2 n dtau (same file format as before)."""
    real, ov, resid = realify(drv, inp, impo, max(2 * a.min, int(rec.get("bond_sz", 0))))
    nrm2 = abs(drv.expectation(real, impo, real))
    rec.update(half_time=True, realified_overlap=float(ov), realified_imag_residual=float(resid))
    log(f"realified input: overlap with DMRG input {ov:.8f}, 1-|<psi*|psi>| = {resid:.1e}")
    n_steps = int(round(a.T / (2 * a.dtau)))
    Cs = np.zeros(2 * n_steps + 1, complex); Cs[0] = 1.0
    bdims, secs = [a.min], [0.0]
    ket = drv.copy_mps(real, "KA")
    prev = conj_mps(drv, real, "P0")
    for k in range(1, n_steps + 1):
        t1 = time.time()
        ket = drv.td_dmrg(mpo_s, ket, delta_t=1j * a.dtau, target_t=1j * a.dtau, final_mps_tag="KB" if k % 2 else "KA",
                          te_type=te, bond_dims=[a.mte], n_sub_sweeps=2, normalize_mps=False, hermitian=True,
                          cutoff=1e-14, iprint=0)
        Cs[2 * k - 1] = drv.expectation(prev, impo, ket) / nrm2
        prev = conj_mps(drv, ket, "P1" if k % 2 else "P0")
        Cs[2 * k] = drv.expectation(prev, impo, ket) / nrm2
        secs.append(time.time() - t1); bdims.append(int(ket.info.bond_dim))
        if k % 10 == 0 or k == n_steps:
            nk = abs(drv.expectation(ket, impo, ket)) / nrm2
            log(f"  tau = {k * a.dtau:7.3f} (C to {2 * k * a.dtau:7.3f}): |C| = {abs(Cs[2 * k]):.6f}, norm = {nk:.6f}, "
                f"M = {bdims[-1]}, {np.mean(secs[-10:]):.2f} s/step")
            rec.update(steps_done=k, seconds_te=float(np.sum(secs)), norm_last=float(nk))
            np.savez(os.path.join(out_dir, name + ".npz"), taus=a.dtau * np.arange(2 * k + 1), C_shift=Cs[:2 * k + 1],
                     E_shift=rec["E_shift"], bdims=np.array(bdims), secs=np.array(secs))
            json.dump(rec, open(os.path.join(out_dir, name + ".json"), "w"), indent=1)
    log("done")
