"""Unstructured, interface-conforming meshes of waveguide sections built with gmsh.

The sample geometry is built with gmsh's OpenCASCADE kernel (primitives, or an
imported STEP file). It is fragmented with the waveguide box so that element
faces follow every material interface, then tetrahedralised.
"""
import threading

import numpy as np

from .mesh import TetMesh

# gmsh keeps global state: one model at a time per process (a study meshing in a worker
# thread and a CAD import in the app's request thread must not overlap).
GMSH_LOCK = threading.RLock()


def waveguide_with_sample(a, b, L, make_sample, h_air, h_sample=None, verbose=False, size_fn=None, curved=False,
                          min_factor=4.0, tail=None):
    """Tet mesh of the box [0,a] x [0,b] x [0,L] containing sample solids.

    `make_sample(occ)` receives `gmsh.model.occ`, builds the sample solids and
    returns their (3, tag) dim-tags. Any part of a sample outside the box is
    discarded. `h_sample` (default `h_air`) sets the element size inside samples;
    a list gives one size per sample solid, in the order make_sample returns them.
    `size_fn(x, y, z)` (optional) caps the element size locally, e.g. near a surface that
    the mesh will be cut along (conform.cut_mesh).

    min_factor: the mesher never makes elements smaller than the smallest requested size / min_factor
    (adaptive refinement lowers the floor, see adaptive.py).

    curved=True gives second-order geometry: edge mid-nodes on the CAD surfaces (mesh.mid), so
    round samples are represented exactly to second order (curved elements in assembly).

    tail=(d, h): an air block [0,a] x [0,b] x [L, L+d] behind z = L, meshed with element size h (a PML behind
    port 2): the mesh then reaches z = L + d and has a node plane at z = L. Its tets are not in_sample.

    Returns (mesh, in_sample), where in_sample is a boolean per tet.
    """
    import gmsh

    h_sample = h_air if h_sample is None else h_sample
    with GMSH_LOCK:
        return _waveguide_with_sample(gmsh, a, b, L, make_sample, h_air, h_sample, verbose, size_fn, curved, min_factor,
                                      tail)


def _read_tets(gmsh, curved, flag_of):
    """The tet mesh of the current gmsh model (after generate(3) and, if curved, setOrder(2)):
    (TetMesh with mid-nodes when curved, per-tet flag_of(volume tag))."""
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    index = np.full(int(node_tags.max()) + 1, -1, dtype=np.int64)
    index[node_tags.astype(np.int64)] = np.arange(len(node_tags))
    nodes = coords.reshape(-1, 3)
    want, width = (11, 10) if curved else (4, 4)          # 10-node (quadratic) or 4-node tetrahedra
    conns, flags = [], []
    for _, tag in gmsh.model.getEntities(3):
        types, _, elem_nodes = gmsh.model.mesh.getElements(3, tag)
        for etype, conn in zip(types, elem_nodes):
            if etype != want:
                continue
            conn = index[conn.astype(np.int64)].reshape(-1, width)
            conns.append(conn)
            flags.append(np.full(len(conn), flag_of(tag)))
    conn = np.vstack(conns)
    flags = np.concatenate(flags)
    # Drop nodes no tet uses (e.g. stray geometry points, mid-nodes): they would add
    # zero rows/columns to the cavity solver's gradient constraint.
    used, tets = np.unique(conn[:, :4], return_inverse=True)
    mesh = TetMesh(nodes[used], tets.reshape(-1, 4))
    if curved:
        # each mid-node belongs to the vertex pair whose chord midpoint is nearest (robust to the
        # element type's local numbering)
        v = nodes[conn[:, :4]]
        pairs = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        chord = v[:, pairs].mean(axis=2)                                 # (nt, 6, 3)
        mids = nodes[conn[:, 4:]]                                        # (nt, 6, 3)
        d = np.linalg.norm(mids[:, :, None] - chord[:, None], axis=-1)   # (nt, mid, pair)
        which = d.argmin(axis=2)
        mid = mesh.chord_midpoints.copy()
        g = np.searchsorted(used, conn[:, :4])                           # compact vertex numbers
        for k in range(6):
            a_, b_ = g[np.arange(len(g)), pairs[which[:, k], 0]], g[np.arange(len(g)), pairs[which[:, k], 1]]
            e = mesh.edge_index(np.minimum(a_, b_), np.maximum(a_, b_))
            mid[e] = mids[:, k]
        mesh.set_midpoints(mid)
    return mesh, flags


def occ_mesh(build, h, curved=True, verbose=False):
    """Tet mesh of solids built with gmsh's OpenCASCADE kernel: build(occ) returns the (3, tag)
    dim-tags of the solids, which are fragmented so the mesh follows every interface.
    Returns (mesh, region) with region = index (into build's list) of the solid each tet lies in."""
    import gmsh
    with GMSH_LOCK:
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
            gmsh.model.add("solids")
            occ = gmsh.model.occ
            solids = build(occ)
            _, out_map = occ.fragment(solids[:1], solids[1:]) if len(solids) > 1 else (None, [[s] for s in solids])
            occ.synchronize()
            owner = {}
            for k, m in enumerate(out_map):                     # later solids win where they overlap
                for dim, tag in m:
                    if dim == 3:
                        owner[tag] = k
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
            gmsh.option.setNumber("Mesh.MeshSizeMin", h / 4)
            gmsh.model.mesh.generate(3)
            if curved:
                gmsh.model.mesh.setOrder(2)
            return _read_tets(gmsh, curved, lambda tag: owner.get(tag, -1))
        finally:
            gmsh.finalize()


def _waveguide_with_sample(gmsh, a, b, L, make_sample, h_air, h_sample, verbose, size_fn=None, curved=False, min_factor=4.0,
                           tail=None):
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.model.add("waveguide")
        occ = gmsh.model.occ
        box = occ.addBox(0, 0, 0, a, b, L)
        samples = make_sample(occ)
        if tail:                                              # the PML block behind port 2, fragmented with the guide
            tb = occ.addBox(0, 0, L, a, b, tail[0])
            _, out_map = occ.fragment([(3, box)], [(3, tb)] + list(samples))
            tail_vols = {tag for dim, tag in out_map[1] if dim == 3}
            out_map = [out_map[0] + out_map[1]] + out_map[2:]
        elif samples:
            _, out_map = occ.fragment([(3, box)], samples)
            tail_vols = set()
        else:                                                 # an empty guide
            out_map, tail_vols = [[(3, box)]], set()
        occ.synchronize()

        inside_box = {tag for dim, tag in out_map[0] if dim == 3}
        sample_vols = ({tag for m in out_map[1:] for dim, tag in m if dim == 3} & inside_box) - tail_vols
        outside = [(3, t) for _, t in gmsh.model.getEntities(3) if t not in inside_box]
        if outside:
            gmsh.model.removeEntities(outside, recursive=True)

        if isinstance(h_sample, (list, tuple)):                  # one element size per sample solid
            gmsh.option.setNumber("Mesh.MeshSizeMax", max(h_air, *h_sample))
            gmsh.option.setNumber("Mesh.MeshSizeMin", min(h_air, *h_sample) / min_factor)
            fields = []
            for hs, m in zip(h_sample, out_map[1:]):
                vols = sorted({t for d, t in m if d == 3} & inside_box)
                if not vols:
                    continue
                fld = gmsh.model.mesh.field.add("Constant")
                gmsh.model.mesh.field.setNumbers(fld, "VolumesList", vols)
                gmsh.model.mesh.field.setNumber(fld, "VIn", hs)
                gmsh.model.mesh.field.setNumber(fld, "VOut", h_air)
                fields.append(fld)
            low = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(low, "FieldsList", fields)
            gmsh.model.mesh.field.setAsBackgroundMesh(low)
        else:
            gmsh.option.setNumber("Mesh.MeshSizeMax", max(h_air, h_sample))
            gmsh.option.setNumber("Mesh.MeshSizeMin", min(h_air, h_sample) / min_factor)
            if sample_vols and h_sample != h_air:
                field = gmsh.model.mesh.field.add("Constant")
                gmsh.model.mesh.field.setNumbers(field, "VolumesList", sorted(sample_vols))
                gmsh.model.mesh.field.setNumber(field, "VIn", h_sample)
                gmsh.model.mesh.field.setNumber(field, "VOut", h_air)
                gmsh.model.mesh.field.setAsBackgroundMesh(field)
            else:
                gmsh.option.setNumber("Mesh.MeshSizeMax", h_air)
        if tail and tail_vols:                                # the PML's element size, applied as a cap
            h_t = float(tail[1])
            gmsh.option.setNumber("Mesh.MeshSizeMin", min(gmsh.option.getNumber("Mesh.MeshSizeMin"), h_t / min_factor))
            pts = gmsh.model.getBoundary([(3, t) for t in sorted(tail_vols)], combined=False, oriented=False, recursive=True)
            gmsh.model.mesh.setSize([p for p in pts if p[0] == 0], h_t)
        if size_fn is not None:
            gmsh.model.mesh.setSizeCallback(lambda dim, tag, x, y, z, lc: min(lc, size_fn(x, y, z)))
        gmsh.model.mesh.generate(3)
        if curved:
            gmsh.model.mesh.setOrder(2)
        return _read_tets(gmsh, curved, lambda tag: tag in sample_vols)
    finally:
        gmsh.finalize()


def box_sample(x0, y0, z0, dx, dy, dz):
    """make_sample for a rectangular block."""
    return lambda occ: [(3, occ.addBox(x0, y0, z0, dx, dy, dz))]


def cylinder_post(x0, y0, z0, radius, height):
    """make_sample for a cylindrical post along y (e.g. a dielectric rod across the guide)."""
    return lambda occ: [(3, occ.addCylinder(x0, y0, z0, 0, height, 0, radius))]


def step_sample(path, scale=1e-3, offset=(0.0, 0.0, 0.0)):
    """make_sample importing solids from a STEP file (default: file in mm, mesh in m)."""
    def make(occ):
        dimtags = [dt for dt in occ.importShapes(path) if dt[0] == 3]
        if scale != 1:
            occ.dilate(dimtags, 0, 0, 0, scale, scale, scale)
        occ.translate(dimtags, *offset)
        return dimtags
    return make
