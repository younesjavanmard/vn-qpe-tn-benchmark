import glob, numpy as np
from common import *
ex = json.load(open(os.path.join(RES, "exact_reference.json")))
for f in sorted(glob.glob(os.path.join(RES, "trotter_*.npz"))):
    d = np.load(f); name = os.path.basename(f).split("_")[1]
    E0 = ex[name]["E0"]; Ei = float(d["E_init"])
    rows = V.estimate_energy(d["ts"], d["P"], R, Ei - 1.0, Ei)
    ref = np.load(os.path.join(RES, f"exact_{name}.npz")); lev, lw = ref["levels"], ref["weights"]; sig = lw > 1e-12
    Pe = np.array([[np.sum(lw[sig] * V.fejer(t, lev[sig], x, R)) for x in range(16)] for t in d["ts"]])
    re = V.estimate_energy(d["ts"], Pe, R, Ei - 1.0, Ei)
    print(f"{os.path.basename(f):32s} E_trot={np.median(rows):.5f}  E_exactprot={np.median(re):.5f}  "
          f"trotter shift={np.median(rows)-np.median(re):+.2e}  err vs E0={np.median(rows)-E0:+.2e}  max|dP|={np.abs(d['P']-Pe).max():.2e}")
