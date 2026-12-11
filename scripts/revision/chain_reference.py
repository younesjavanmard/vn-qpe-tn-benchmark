"""Reference ground state of the J1-J2 chain (large chi DMRG) and overlap with the small-chi DMRG input."""
import pickle, time
from common import *
from run_tdvp import get_input, CHI_IN
from autocorr_tdvp import overlap
name, chi_ref = sys.argv[1], int(sys.argv[2])
n, terms = pauli_dict(name); H = to_hm(n, terms); w, sm = V.system_mpo(H)
psi_in, E_in = get_input(name, sm, w, n, terms)
f = os.path.join(RES, f"dmrg_{name}_chi{chi_ref}.pkl")
t0 = time.time()
if not os.path.exists(f):
    pickle.dump(V.run_dmrg(sm, w, chi_ref, sweeps=20, tol=1e-12, verbose=True), open(f, "wb"))
psi_ref, E_ref = pickle.load(open(f, "rb"))
ov = abs(overlap(psi_ref.tensors, psi_in.tensors)) ** 2
out = dict(name=name, n=n, D_H=int(max(w.bonds)), chi_in=CHI_IN.get(name, 4), E_in=E_in, chi_ref=chi_ref, E_ref=E_ref,
           overlap_gs=ov, wall_ref=time.time() - t0)
json.dump(out, open(os.path.join(RES, f"chain_reference_{name}.json"), "w"), indent=1); print(out)
