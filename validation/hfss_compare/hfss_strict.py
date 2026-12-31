"""Is the difference on the metal-backed lattice (L3) HFSS's own error? The same case solved more strictly.

    python hfss_strict.py       runs/L3_strict/<variant>/ and runs/L3_strict/summary.json
  mesh    the same facets, Delta S target 0.0001, at most 9 passes
  facets  the same settings on a finer surface (triangles of 0.20 instead of 0.30 mm in a 2.54 mm cell)
"""
import json
import os

import numpy as np

import run_hfss as R
from cases import CASES, F
from geometry import HERE, hfss_step

c = CASES["L3_P5_carbon_1p"]
out = {}
for name, h in (("mesh", 0.30), ("facets", 0.20)):
    d = os.path.join(HERE, "runs", "L3_strict", name)
    os.makedirs(d, exist_ok=True)
    R.hfss_step = lambda c, h=h: hfss_step(c, h=h)
    R.DS, R.PASSES = 0.0001, 9
    f, z = R.one(c, d, F, 0.0, False)
    s = z[:, 0, 0]
    out[name] = dict(freq_ghz=f.tolist(), S11=dict(re=s.real.tolist(), im=s.imag.tolist()), convergence=R.convergence(d))
    print(name, out[name]["convergence"], flush=True)
    json.dump(out, open(os.path.join(HERE, "runs", "L3_strict", "summary.json"), "w"), indent=1)
