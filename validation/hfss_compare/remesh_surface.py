"""Small isotropic remesher that keeps box planes, creases and the level set exactly."""
import numpy as np
from collections import defaultdict
def remesh(P, T, B, h, Ff, t, snap, per=None, rounds=6):
    P = P.copy(); T = [tuple(map(int, x)) for x in T if len(set(map(int, x))) == 3]
    def masks(P):
        f = Ff(P); return [frozenset([k for ax in range(3) for k, v in ((2 * ax, 0.), (2 * ax + 1, B[ax])) if abs(p[ax] - v) < 1e-6] + ([6] if abs(q - t) < 1e-6 else []) + ([7] if abs(q + t) < 1e-6 else [])) for p, q in zip(P, f)]
    q = lambda a, b, c: 0 if (d := ((a - b) @ (a - b) + (b - c) @ (b - c) + (c - a) @ (c - a))) == 0 else 2 * np.sqrt(3) * np.linalg.norm(np.cross(b - a, c - a)) / d
    nrm = lambda a, b, c: np.cross(b - a, c - a)
    def images(P, M):
        # vertices on the level set and on a side wall -> their copies on the opposite walls
        if per is None: return {}
        rim = [v for v, m in enumerate(M) if m & {6, 7} and m & {0, 1, 2, 3}]; key = lambda x: tuple(np.round(np.array([x[0] % per if abs(x[0] - per) > 1e-6 else 0., x[1] % per if abs(x[1] - per) > 1e-6 else 0., x[2]]) / 2e-6).astype(np.int64)); g = defaultdict(list)
        for v in rim: g[key(P[v])].append(v)
        return {v: g[key(P[v])] for v in rim}
    onf = lambda M: np.array([bool(m & {6, 7}) for m in M])
    for it in range(rounds):
        M = masks(P); tri = dict(enumerate(T)); V = defaultdict(set)
        for k, x in tri.items():
            for v in x: V[v].add(k)
        reg = {k: (lambda c: min(c) if c else -1)(M[x[0]] & M[x[1]] & M[x[2]]) for k, x in tri.items()}
        im = images(P, M)
        # split long edges
        E = defaultdict(list)
        for k, x in tri.items():
            for i in range(3): E[tuple(sorted((x[i], x[(i + 1) % 3])))].append(k)
        if it:
            for (a, b), ks in sorted(E.items(), key=lambda e: -np.linalg.norm(P[e[0][0]] - P[e[0][1]])):
                if np.linalg.norm(P[a] - P[b]) < 1.45 * h: break
                ks = [k for k in V[a] & V[b]]
                if len(ks) != 2 or (per and a in im and b in im and reg[ks[0]] != reg[ks[1]]): continue
                n = len(P); P = np.vstack([P, (P[a] + P[b]) / 2]); M.append(M[a] & M[b])
                for k in ks:
                    x = tri.pop(k)
                    for v in x: V[v].discard(k)
                    for old in (a, b):
                        y = tuple(n if v == old else v for v in x); kk = max(tri, default=0) + len(P) + 1
                        while kk in tri: kk += 1
                        tri[kk] = y; reg[kk] = reg[k]; [V[v].add(kk) for v in y]
            pts, _ = snap(P, onf(M)); P = pts
        # collapse short edges
        E = {tuple(sorted((x[i], x[(i + 1) % 3]))) for x in tri.values() for i in range(3)}
        for a, b in sorted(E, key=lambda e: np.linalg.norm(P[e[0]] - P[e[1]])):
            if np.linalg.norm(P[a] - P[b]) > 0.72 * h: break
            for v, u in ((a, b), (b, a)):
                pairs = [(v, u)]
                if v in im:
                    if u not in im: continue
                    pairs = []
                    for vv in im[v]:
                        c = [uu for uu in im[u] if np.allclose(P[uu] - P[vv], P[u] - P[v], atol=5e-6)]
                        if not c: pairs = None; break
                        pairs.append((vv, c[0]))
                    if not pairs: continue
                plan = []
                for v1, u1 in pairs:
                    ks = V[v1] & V[u1]
                    if len(ks) != 2 or not M[v1] <= M[u1]: plan = None; break
                    rv = {reg[k] for k in V[v1]}
                    if len(rv) > 1 and {reg[k] for k in ks} != rv: plan = None; break
                    if len(({w for k in V[v1] for w in tri[k]} & {w for k in V[u1] for w in tri[k]}) - {u1, v1}) != 2: plan = None; break
                    new = [(k, tuple(u1 if w == v1 else w for w in tri[k])) for k in V[v1] - ks]; ok = True
                    for k, y in new:
                        A, Bn = nrm(*P[list(tri[k])]), nrm(*P[list(y)]); la, lb = np.linalg.norm(A), np.linalg.norm(Bn)
                        if lb < 1e-9 or (la > 1e-7 and A @ Bn < .75 * la * lb and q(*P[list(tri[k])]) > .15) or max(np.linalg.norm(P[y[i]] - P[y[i - 1]]) for i in range(3)) > 1.45 * h: ok = False; break
                    if not ok: plan = None; break
                    plan.append((v1, u1, ks, new))
                if not plan: continue
                if len(plan) > 1 and len({k for p_ in plan for k in p_[2] | {n_[0] for n_ in p_[3]}}) != sum(len(p_[2]) + len(p_[3]) for p_ in plan): continue
                for v1, u1, ks, new in plan:
                    for k in ks:
                        for w in tri[k]: V[w].discard(k)
                        del tri[k]
                    for k, y in new: tri[k] = y; V[u1].add(k)
                    V[v1] = set()
                    if v1 in im: im.pop(v1)
                break
        # flips inside one region
        for _ in range(2):
            E = {tuple(sorted((x[i], x[(i + 1) % 3]))) for x in tri.values() for i in range(3)}
            for a, b in E:
                ks = list(V[a] & V[b])
                if len(ks) != 2 or reg[ks[0]] != reg[ks[1]]: continue
                c, d = [next(w for w in tri[k] if w not in (a, b)) for k in ks]
                if c == d or V[c] & V[d]: continue
                x0 = tri[ks[0]]; i = x0.index(a); fw = x0[(i + 1) % 3] == b; n1 = (a, d, c) if fw else (a, c, d); n2 = (d, b, c) if fw else (c, b, d)
                o = [P[list(tri[k])] for k in ks]; nw = [P[list(n1)], P[list(n2)]]; N0 = nrm(*o[0]) + nrm(*o[1])
                if min(q(*z) for z in nw) > min(q(*z) for z in o) * 1.02 and all(nrm(*z) @ N0 > .6 * np.linalg.norm(nrm(*z)) * np.linalg.norm(N0) for z in nw):
                    for k in ks: [V[w].discard(k) for w in tri[k]]
                    for k, y in zip(ks, (n1, n2)): tri[k] = y; [V[w].add(k) for w in y]
        # tangential smoothing, then back to the surface
        for _ in range(3):
            Q = P.copy()
            for v, ks in V.items():
                if not ks or v in im: continue
                rv = {reg[k] for k in ks}
                if len(rv) == 1: nb = {w for k in ks for w in tri[k]} - {v}
                elif len(rv) == 2: nb = {w for k in ks for w in tri[k] if w != v and {reg[j] for j in V[v] & V[w]} == rv}
                else: continue
                if len(rv) == 2 and len(nb) != 2: continue
                x = np.mean([P[w] for w in nb], 0); y = P[v] + .5 * (x - P[v])
                for k in M[v]:
                    if k < 6: y[k // 2] = P[v][k // 2]
                Q[v] = y
            Q, _ = snap(Q, onf(M)); bad = {v for k, x in tri.items() if q(*Q[list(x)]) < .5 * q(*P[list(x)]) or nrm(*P[list(x)]) @ nrm(*Q[list(x)]) <= 0 for v in x}
            for v in bad: Q[v] = P[v]
            P = Q
        used = sorted(v for v in V if V[v]); r = {v: i for i, v in enumerate(used)}; P = P[used]; T = [tuple(r[v] for v in x) for x in tri.values()]
        print("round", it, "triangles", len(T), flush=True)
    return P, np.array(T)
