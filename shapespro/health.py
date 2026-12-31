"""Solver health checks of a run: physics every correct solution must obey, checked on its results.json.

  passivity      no power is created: R + T <= 1 from each port (plane wave: each angle and polarization)
  reciprocity    S12 = S21 (a two-port of reciprocal materials; skipped in old PML runs, where S12 was a copy)
  energy         the power absorbed in the volume (field maps) equals 1 - R - T from the S-parameters
  lossless       a run whose materials are all lossless absorbs nothing: A = 0 (skipped with lossy metal walls)
  mesh           adaptive refinement reached its Delta S target (with the run's mesh error bars, when it has them)

Each check is pass / warn / fail (or skipped when the run has no data for it); the verdict is the worst. A failed
check means the numbers are not physical: typically a mesh far too coarse for the material, ports too close to the
sample, or a material description the solver cannot represent. Computed from results.json alone, so old runs
are checked too.
"""
import numpy as np

# (pass, warn) limits; above warn is a failure
LIMITS = {"passivity": (1e-3, 1e-2), "reciprocity": (1e-3, 1e-2), "energy": (0.01, 0.03), "lossless": (1e-3, 1e-2)}
RANK = {"pass": 0, "skipped": 0, "warn": 1, "fail": 2}


def _cx(c):
    return None if not c else np.asarray(c["re"], float) + 1j * np.asarray(c["im"], float)


def _status(name, value):
    ok, warn = LIMITS[name]
    return "pass" if value <= ok else "warn" if value <= warn else "fail"


def _lossless(materials):
    """True when every material is lossless: real eps and mu, no conductivity, coating or dispersion model."""
    if not materials:
        return False
    for m in materials:
        if m.get("model") or m.get("sigma") or m.get("coating_ohm") or m.get("coating_sigma"):
            return False
        if abs(float((m.get("eps") or [1, 0])[1])) > 0 or abs(float((m.get("mu") or [1, 0])[1])) > 0:
            return False
    return True


def check(d):
    """{"verdict": "pass" | "warn" | "fail", "checks": [{"key", "name", "status", "value", "limit", "text"}]}."""
    out = []

    def add(key, name, value, text):
        st = _status(key, value)
        out.append({"key": key, "name": name, "status": st, "value": float(value), "limit": LIMITS[key][0], "text": text})

    def skip(key, name, why):
        out.append({"key": key, "name": name, "status": "skipped", "value": None, "limit": LIMITS.get(key, (None,))[0], "text": why})

    floquet = d.get("kind") == "floquet"
    R, T = np.asarray(d.get("R") or [], float), np.asarray(d.get("T") or [], float)
    A = np.asarray(d.get("A") or [], float)

    # passivity
    if R.size:
        tot = R + (T if T.size == R.size else 0)
        k = np.unravel_index(int(np.argmax(tot)), tot.shape)
        f = d["freq_ghz"][k[1] if floquet else k[0]]
        where = f"{f:.2f} GHz" + (f", {d['angles_deg'][k[0]]:g}°, {'TE' if k[2] == 0 else 'TM'}" if floquet else "")
        worst = float(tot.max())
        p2 = ""
        S22, S12 = _cx(d.get("S22")), _cx(d.get("S12"))
        if S22 is not None and S12 is not None:
            tot2 = np.abs(S22) ** 2 + np.abs(S12) ** 2
            if tot2.max() > worst:
                worst, p2 = float(tot2.max()), " (from port 2)"
        add("passivity", "Passivity", max(worst - 1, 0.0),
            f"max {'R + T' if T.size else 'R'} = {worst:.5f}{p2} at {where}; must not exceed 1")
    else:
        skip("passivity", "Passivity", "no R / T in this run")

    # reciprocity
    S21, S12 = _cx(d.get("S21")), _cx(d.get("S12"))
    st = d.get("settings") or {}
    if st.get("port2") == "pml" and d.get("ports", 2) == 2 and not floquet and not d.get("port2_solved"):
        # runs made before port 2 was driven from the PML's plane
        skip("reciprocity", "Reciprocity", "PML behind the sample, older run: port 2 was not driven, S12 is a copy of S21")
    elif S21 is not None and S12 is not None:
        dev = np.abs(S12 - S21)
        i = int(np.argmax(dev))
        add("reciprocity", "Reciprocity", float(dev[i]), f"max |S12 − S21| = {dev[i]:.2e} at {d['freq_ghz'][i]:.2f} GHz")
    else:
        skip("reciprocity", "Reciprocity", "one-port or plane-wave run: no S12 / S21 pair")

    # energy balance: volume absorption vs 1 - R - T at the field-map frequencies
    fs = d.get("fields_summary") or []
    if fs:
        dev = [abs(a["absorbed"] - a["A_sparams"]) for a in fs]
        i = int(np.argmax(dev))
        add("energy", "Energy balance", dev[i], f"absorbed in the volume {fs[i]['absorbed']:.4f} vs 1 − R − T {fs[i]['A_sparams']:.4f} "
            f"at {fs[i]['f_ghz']:.2f} GHz (worst of {len(fs)})")
    else:
        skip("energy", "Energy balance", "needs the field maps (step 4, waveguide runs)")

    # lossless materials absorb nothing
    w = d.get("walls")
    if A.size and _lossless(d.get("materials") or []) and w:
        skip("lossless", "Lossless sanity", f"the materials are lossless, but the {'backing plate' if floquet else 'holder walls'} "
                                            f"({w.get('name', 'metal')}) {'absorbs' if floquet else 'absorb'}: A is the metal loss")
    elif A.size and _lossless(d.get("materials") or []):
        worst = float(np.abs(A).max())
        add("lossless", "Lossless sanity", worst, f"all materials are lossless, max |A| = {worst:.2e} (numerical loss)")
    else:
        skip("lossless", "Lossless sanity", "the materials are lossy")

    # mesh: adaptive refinement converged
    ad = d.get("adaptive")
    if ad and ad.get("passes"):
        conv = bool(ad.get("converged"))
        ds = ad.get("delta_s")
        un = d.get("uncertainty") or {}
        if floquet:
            bars = [f"{k} ±{np.max(un[k]):.2g}" for k in ("r", "t") if un.get(k) is not None]
        else:
            bars = [f"{k} ±{un[k]:.2g}" for k in ("S11", "S21", "S12", "S22") if un.get(k) is not None]
        out.append({"key": "mesh", "name": "Mesh convergence", "status": "pass" if conv else "warn", "value": ds, "limit": None,
                    "text": f"adaptive refinement {'converged' if conv else 'stopped before its target'}: "
                            + (f"ΔS = {float(ds):.4f} after {len(ad['passes'])} passes" if ds is not None else
                               ("the results are from the chosen mesh density, without refinement ("
                                if ad.get("fallback") else "only the first, coarse mesh was solved (")
                               + str(ad.get("reason") or "no second pass") + ")")
                            + (f"; mesh error bars {', '.join(bars)}" if bars else "")})
    elif d.get("convergence"):
        skip("mesh", "Mesh convergence", "no adaptive refinement: this run is a convergence study (see its error bands)")
    else:
        skip("mesh", "Mesh convergence", "no adaptive refinement in this run, so it has no mesh error bars: turn it on in "
                                         "Mesh & solver, or run the convergence study")

    verdict = max((c["status"] for c in out), key=lambda s: RANK[s]) if out else "skipped"
    return {"verdict": "pass" if verdict == "skipped" else verdict, "checks": out}
