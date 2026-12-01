"""Fast frequency sweep: FEM solves at a few adaptively chosen frequencies, rational (AAA)
interpolation everywhere else.

S-parameters of a passive structure are smooth rational functions of frequency between its
resonances, so a handful of solves describes a band of hundreds of points. The adaptive loop:

  1. solve at n_start frequencies spread over the band;
  2. fit an AAA rational interpolant (Nakatsukasa, Sete & Trefethen 2018) to every output;
  3. add the frequency where the newest fit and the one before differ most, and solve there;
  4. stop when that difference is below `tol` on two successive steps (or at max_solves).

The solved points are exact; the reported error estimate is the last fit-to-fit difference.

    S, info = adaptive_sweep(lambda f: wg.sparams(f).ravel(), freqs, tol=5e-4)
"""
import numpy as np


def aaa(z, F, tol=1e-13, mmax=None):
    """AAA rational approximant of samples F at points z; returns r(zz) (vectorised)."""
    z = np.asarray(z, complex)
    F = np.asarray(F, complex)
    M = len(z)
    mmax = mmax or max(1, M // 2)
    J = np.ones(M, bool)
    zs, fs, ws = [], [], None
    C = np.zeros((M, 0), complex)
    R = np.full(M, F.mean())
    scale = max(np.abs(F).max(), 1e-300)
    for _ in range(mmax):
        j = int(np.argmax(np.where(J, np.abs(F - R), -1)))
        zs.append(z[j])
        fs.append(F[j])
        J[j] = False
        with np.errstate(divide="ignore", invalid="ignore"):
            C = np.column_stack([C, 1 / (z - z[j])])
        fa = np.array(fs)
        A = F[J, None] * C[J] - C[J] * fa[None, :]
        if A.shape[0] == 0:
            ws = np.ones(len(fs)) / len(fs)
            break
        _, _, Vh = np.linalg.svd(A, full_matrices=False)
        ws = Vh[-1].conj()
        N, D = C[J] @ (ws * fa), C[J] @ ws
        R = F.copy()
        R[J] = N / D
        if np.abs(F - R).max() <= tol * scale or J.sum() == 0:
            break
    zs, fs = np.array(zs), np.array(fs)

    def r(zz):
        zz = np.asarray(zz, complex)
        with np.errstate(divide="ignore", invalid="ignore"):
            CC = 1 / (zz[:, None] - zs[None, :])
            out = (CC @ (ws * fs)) / (CC @ ws)
        hit = np.isclose(zz[:, None], zs[None, :], rtol=0, atol=1e-14)
        rows, cols = np.nonzero(hit)
        out[rows] = fs[cols]
        return out
    return r


def _fit(freqs, idx, vals, f0, span):
    """Predictions (n_freq, n_out) of AAA fits through the solved points."""
    x = (freqs - f0) / span
    xs = x[idx]
    out = np.empty((len(freqs), vals.shape[1]), complex)
    for k in range(vals.shape[1]):
        col = vals[:, k]
        if np.abs(col).max() == 0:
            out[:, k] = 0
            continue
        out[:, k] = aaa(xs, col, mmax=max(1, (len(idx) + 1) // 2))(x)
    return out


def adaptive_sweep(solve, freqs, n_start=5, tol=5e-4, max_solves=None, progress=None):
    """solve(f) -> 1-D complex array (e.g. a flattened S-matrix). Returns (values (n_freq, n_out),
    info dict: solved frequencies, solves, error estimate, converged)."""
    freqs = np.asarray(freqs, float)
    nf = len(freqs)
    max_solves = min(max_solves or nf, nf)
    if nf <= n_start + 2:
        vals = np.array([np.atleast_1d(solve(f)) for f in freqs])
        return vals, {"solved_ghz": (freqs / 1e9).tolist(), "solves": nf, "error": 0.0, "converged": True,
                      "points": nf}
    f0, span = 0.5 * (freqs[0] + freqs[-1]), 0.5 * (freqs[-1] - freqs[0])
    idx = list(np.unique(np.round(np.linspace(0, nf - 1, n_start)).astype(int)))
    got = {}
    for k, i in enumerate(idx):
        if progress:
            progress(len(got), f"{freqs[i] / 1e9:.3f} GHz")
        got[i] = np.atleast_1d(solve(freqs[i]))
    prev, ok, err = None, 0, np.inf
    history = []
    while True:
        order = sorted(got)
        vals = np.array([got[i] for i in order])
        pred = _fit(freqs, order, vals, f0, span)
        pred[order] = vals
        if prev is not None:
            diff = np.abs(pred - prev).max(axis=1)
            err = float(diff.max())
            history.append(err)
            ok = ok + 1 if err < tol else 0
            if ok >= 2:
                break
            cand = diff.copy()
        else:
            gaps = np.diff(order)
            k = int(np.argmax(gaps))
            cand = np.zeros(nf)
            cand[(order[k] + order[k + 1]) // 2] = 1.0
        cand[order] = -1
        if len(got) >= max_solves or cand.max() < 0:
            break
        nxt = int(np.argmax(cand))
        if progress:
            progress(len(got), f"{freqs[nxt] / 1e9:.3f} GHz")
        got[nxt] = np.atleast_1d(solve(freqs[nxt]))
        prev = pred
    order = sorted(got)
    pred[order] = np.array([got[i] for i in order])
    if len(order) == nf:                       # every frequency solved: nothing is interpolated
        err = 0.0
    return pred, {"solved_ghz": (freqs[order] / 1e9).tolist(), "solves": len(order), "error": float(err),
                  "converged": bool(ok >= 2 or len(order) == nf), "points": nf, "history": history}
