"""Z2-tapered JW Hamiltonians of linear H_n chains (STO-3G, FCI space) -> results/revision/tapered_hchain.json
names: H{n}chain_R{R}"""
import json, os, sys
from tangelo import SecondQuantizedMolecule
from tangelo.toolboxes.qubit_mappings.mapping_transform import fermion_to_qubit_mapping
from tangelo.toolboxes.operators.taper_qubits import QubitTapering
from tangelo.toolboxes.operators import count_qubits
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "revision")
path = os.path.join(RES, "tapered_hchain.json")
out = json.load(open(path)) if os.path.exists(path) else {}
n_at = int(sys.argv[1])
for R in map(float, sys.argv[2:]):
    geo = [("H", (0.0, 0.0, i * R)) for i in range(n_at)]
    mol = SecondQuantizedMolecule(geo, q=0, spin=0, basis="sto-3g")
    h = fermion_to_qubit_mapping(mol.fermionic_hamiltonian, mapping="JW")
    t = QubitTapering(h, count_qubits(h), n_electrons=mol.n_active_electrons).z2_tapered_op
    n = count_qubits(t); H = {}
    for term, c in t.terms.items():
        s = ["I"] * n
        for i, a in term: s[i] = a
        H["".join(s)] = float(c.real)
    out[f"H{n_at}chain_R{R}"] = dict(n=n, terms=H, R=R, E_HF=float(mol.mf_energy))
    print(f"H{n_at}chain_R{R}: tapered qubits {n}, terms {len(H)}, E_HF {mol.mf_energy:.6f}", flush=True)
json.dump(out, open(path, "w"))
