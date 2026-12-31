"""Run comparison cases in HFSS without opening its window.

    python run_hfss.py C1_slab_pla L1_P5_pla        run these cases (one after another), results in runs/<case>/hfss.json
    python run_hfss.py --build L1_P5_pla            only build runs/<case>/cmp.aedt, to look at it in HFSS

HFSS is started on 4 cores. A case is refused when the free memory is below what it needs (--force overrides).
"""
import json
import math
import os
import re
import subprocess
import sys
import time

import numpy as np

from cases import CASES, F, domain
from geometry import HERE, hfss_step

EDT = os.path.join(os.environ.get("ANSYSEM_ROOT242", r"C:\Program Files\AnsysEM\v242\Win64"), "ansysedt.exe")
SCRIPT = os.path.join(HERE, "hfss_script.py")
DS = PASSES = None                      # hfss_strict.py sets tighter values
NEED_GB = {"L4_P2_carbon": 4.0, "G1_gyroid_carbon": 3.0}      # others: 1.0


def free_gb():
    import ctypes

    class M(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in "abcdefg"]
    m = M()
    m.n = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.b / 2 ** 30


def touchstone(path):
    """(GHz, S[f, i, j]) of a Touchstone file in real/imaginary format."""
    n = int(re.search(r"\.s(\d+)p$", path)[1])
    txt = open(path).read()
    opt = next(q for q in txt.splitlines() if q.startswith("#")).upper().split()
    v = np.array([float(x) for q in txt.splitlines() if q.strip() and q[0] not in "!#" for x in q.split("!")[0].split()]).reshape(-1, 1 + 2 * n * n)
    p, q = v[:, 1::2], v[:, 2::2]
    z = p + 1j * q if "RI" in opt else (10 ** (p / 20) if "DB" in opt else p) * np.exp(1j * np.radians(q))
    z = z.reshape(-1, n, n)
    return v[:, 0] * {"GHZ": 1, "MHZ": 1e-3, "HZ": 1e-9}[opt[1]], z.transpose(0, 2, 1) if n == 2 else z


def edt(job, *args):
    env = dict(os.environ, HFSS_CASE=job)
    return subprocess.run([EDT, "-ng", *args], env=env, capture_output=True, text=True).returncode


def one(c, d, freqs, theta, build_only):
    """Build, solve and export one HFSS project; returns (GHz, S)."""
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):                              # results of an earlier attempt must not be read as this one's
        if re.search(r"\.s\dp$|^(build|export|conv|prof)\.txt$|\.lock$", f):
            os.remove(os.path.join(d, f))
    ax, by = domain(c)
    step = hfss_step(c)[0] if c["kind"] == "tpms" else ""
    slab = c["kind"] == "slab"
    q = dict(dir=d, act="build", model=c["model"], ports=c["ports"], ax=ax, by=by, t=c["t"], air=15.0 if c["model"] == "guide" else 5.0,
             er=c["eps"].real, tand=-c["eps"].imag / c["eps"].real, step=step, f=[float(x) for x in freqs], theta=theta,
             dS=DS or (0.001 if slab else 0.003), passes=PASSES or (12 if slab else 8))
    job = os.path.join(d, "job.txt")
    open(job, "w").write(repr(q))
    edt(job, "-RunScriptAndExit", SCRIPT, "-logfile", os.path.join(d, "aedt.log"))
    b = open(os.path.join(d, "build.txt")).read()
    if "\nOK" not in b or "validate 1" not in b:
        raise RuntimeError("HFSS could not build the model:\n" + b[-1500:])
    if build_only:
        return None
    rc = edt(job, "-distributed", "-machinelist", "list=localhost:1:4:90%", "-batchsolve", "cmp:Nominal:S", os.path.join(d, "cmp.aedt"))
    q["act"] = "export"
    open(job, "w").write(repr(q))
    edt(job, "-RunScriptAndExit", SCRIPT)
    out = [f for f in os.listdir(d) if re.search(r"\.s\dp$", f)]
    if not out:
        raise RuntimeError(f"HFSS gave no S-parameters (solve exit {rc}):\n" + open(os.path.join(d, "export.txt")).read()[-1500:])
    return touchstone(os.path.join(d, out[0]))


def convergence(d):
    p = os.path.join(d, "conv.txt")
    r = re.findall(r"^\s*(\d+)\|\s*(\d+)\|\s*(\S+?)\|", open(p).read(), re.M) if os.path.exists(p) else []
    return dict(passes=len(r), elements=int(r[-1][1]) if r else None, last_delta_s=r[-1][2] if r else None)


def run(name, build_only=False):
    c, d, t0 = CASES[name], os.path.join(HERE, "runs", name), time.time()
    if c["model"] == "guide":
        out = one(c, d, F, 0.0, build_only)
        if build_only:
            return
        f, z = out
        s11, s21 = z[:, 0, 0], z[:, 1, 0] if c["ports"] == 2 else None
        conv = convergence(d)
    else:                                                # the TE10 angle changes with frequency: one small project each
        f, s11, s21, conv = np.array(F[::3] + [F[-1]] if F[-1] not in F[::3] else F[::3]), [], [], []
        for x in f:
            th = math.degrees(math.asin(299.792458 / (2 * 22.86 * x)))
            sub = os.path.join(d, f"f{x:g}")
            out = one(c, sub, [x], th, build_only)
            if build_only:
                return
            z = out[1][-1]
            s11.append(z[0, 0])                          # Floquet mode 1 = TE(0,0)
            s21.append(z[2, 0])
            conv.append(convergence(sub))
        s11, s21 = np.array(s11), np.array(s21)
    pack = lambda v: None if v is None else dict(re=np.real(v).tolist(), im=np.imag(v).tolist())
    json.dump(dict(case=name, freq_ghz=np.asarray(f).tolist(), S11=pack(s11), S21=pack(s21), convergence=conv, seconds=time.time() - t0),
              open(os.path.join(d, "hfss.json"), "w"), indent=1)
    print(f"{name}: HFSS done in {time.time() - t0:.0f} s, {conv}", flush=True)


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    for n in names or list(CASES):
        need, have = NEED_GB.get(n, 1.0), free_gb()
        if have < need and not {"--force", "--build"} & set(sys.argv):
            print(f"{n}: skipped, needs {need:g} GB of free memory and {have:.1f} GB is free (close programs, or --force)")
            continue
        try:
            run(n, "--build" in sys.argv)
        except Exception as e:
            print(f"{n}: FAILED\n{e}", flush=True)
