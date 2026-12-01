"""Read 3-D shapes from common mesh and CAD formats as a triangle soup (n, 3, 3).

    tri, unit = read_shape("part.step")     # unit: "mm" when the file fixes it, else None

Formats:
  mesh  .stl (binary/ASCII), .obj, .ply, .off, .glb, .gltf  (trimesh), .3mf (own reader)
  CAD   .step .stp .iges .igs .brep  (gmsh / OpenCASCADE, surfaces triangulated here)

Mesh formats carry no reliable unit, so the caller chooses one (unit None);
3MF and CAD files do, and come back in millimetres (unit "mm").
"""
import os
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

from .stl_lattice import read_stl

MESH_FORMATS = (".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".3mf")
CAD_FORMATS = (".step", ".stp", ".iges", ".igs", ".brep")
FORMATS = MESH_FORMATS + CAD_FORMATS
_3MF_UNITS = {"micron": 1e-3, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}


def read_shape(path, report=None):
    """(triangles (n, 3, 3) float, unit) for any supported file; see the module docstring.
    If `report` is a dict, the number of facets dropped for non-finite coordinates is put in
    report["dropped_nonfinite"]."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".stl":
        tri, unit = read_stl(path), None
    elif ext == ".3mf":
        tri, unit = read_3mf(path), "mm"
    elif ext in CAD_FORMATS:
        tri, unit = read_cad(path), "mm"
    elif ext in MESH_FORMATS:
        tri, unit = _read_trimesh(path), None
    else:
        raise ValueError(f"unsupported file type '{ext}'. Supported: {', '.join(FORMATS)}")
    tri = np.asarray(tri, dtype=float).reshape(-1, 3, 3)
    keep = np.isfinite(tri).all(axis=(1, 2))
    if report is not None:
        report["dropped_nonfinite"] = int((~keep).sum())
    tri = tri[keep]
    if len(tri) == 0:
        raise ValueError(f"no triangles found in {os.path.basename(path)}")
    return tri, unit


def _read_trimesh(path):
    import trimesh
    mesh = trimesh.load(path, force="mesh", process=False)
    if not hasattr(mesh, "triangles") or len(mesh.faces) == 0:
        raise ValueError(f"no surface mesh in {os.path.basename(path)}")
    return np.asarray(mesh.triangles)


def read_3mf(path):
    """Triangles in millimetres from a 3MF package (meshes, components and build transforms)."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        main = "3D/3dmodel.model"
        if "_rels/.rels" in names:
            for rel in ET.fromstring(z.read("_rels/.rels")):
                if rel.get("Type", "").endswith("/3dmodel"):
                    main = rel.get("Target", main).lstrip("/")
        models = {n: ET.fromstring(z.read(n)) for n in names if n.lower().endswith(".model")}
    if main not in models:
        raise ValueError("3MF package has no 3D model part")

    def local(tag):
        return tag.rsplit("}", 1)[-1]

    def matrix(text):
        if not text:
            return np.eye(4)
        m = np.array([float(v) for v in text.split()]).reshape(4, 3)     # row-vector convention
        out = np.eye(4)
        out[:, :3] = m
        return out

    objects = {}
    for part, root in models.items():
        for obj in root.iter():
            if local(obj.tag) == "object":
                objects[(part, obj.get("id"))] = obj
    scale = _3MF_UNITS.get(models[main].get("unit", "millimeter"), 1.0)

    def triangles(part, oid, M, depth=0):
        if depth > 16:
            raise ValueError("3MF components nest too deeply")
        obj = objects.get((part, oid))
        if obj is None:
            raise ValueError(f"3MF object {oid} not found")
        out = []
        for child in obj:
            kind = local(child.tag)
            if kind == "mesh":
                verts = next(c for c in child if local(c.tag) == "vertices")
                tris = next(c for c in child if local(c.tag) == "triangles")
                v = np.array([[float(e.get("x")), float(e.get("y")), float(e.get("z"))] for e in verts], float)
                t = np.array([[int(e.get("v1")), int(e.get("v2")), int(e.get("v3"))] for e in tris], int)
                vh = np.c_[v, np.ones(len(v))] @ M
                out.append(vh[:, :3][t])
            elif kind == "components":
                for comp in child:
                    ref = next((v for k, v in comp.attrib.items() if local(k) == "path"), None)
                    sub = ref.lstrip("/") if ref else part
                    out += triangles(sub, comp.get("objectid"), matrix(comp.get("transform")) @ M, depth + 1)
        return out

    tris = []
    for item in models[main].iter():
        if local(item.tag) == "item":
            ref = next((v for k, v in item.attrib.items() if local(k) == "path"), None)
            tris += triangles(ref.lstrip("/") if ref else main, item.get("objectid"), matrix(item.get("transform")))
    if not tris:
        raise ValueError("3MF build has no items")
    return np.concatenate(tris) * scale


def read_cad(path, relative_size=1 / 60, curvature_elements=24):
    """Triangulated boundary of a STEP / IGES / BREP model, in millimetres."""
    import gmsh

    from .gmsh_io import GMSH_LOCK
    with GMSH_LOCK:
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
            gmsh.model.add("import")
            gmsh.model.occ.importShapes(path)
            gmsh.model.occ.synchronize()
            if not gmsh.model.getEntities(2):
                raise ValueError(f"no surfaces in {os.path.basename(path)}")
            box = np.array(gmsh.model.getBoundingBox(-1, -1))
            diag = float(np.linalg.norm(box[3:] - box[:3]))
            gmsh.option.setNumber("Mesh.MeshSizeMax", diag * relative_size)
            gmsh.option.setNumber("Mesh.MeshSizeMin", diag * relative_size / 50)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature_elements)
            gmsh.model.mesh.generate(2)
            tags, coords, _ = gmsh.model.mesh.getNodes()
            index = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
            index[tags.astype(np.int64)] = np.arange(len(tags))
            nodes = coords.reshape(-1, 3)
            _, conn = gmsh.model.mesh.getElementsByType(2)       # 3-node triangles
        finally:
            gmsh.finalize()
    return nodes[index[conn.astype(np.int64)].reshape(-1, 3)]


def body_labels(triangles):
    """Connected-component label per triangle (bodies share no vertices). Returns (labels, n_bodies).

    Vertices are merged at 1e-9 of the model size first, so triangle soup (STL) works.
    Bodies are numbered by decreasing triangle count.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    v = np.asarray(triangles, float).reshape(-1, 3)
    scale = max(np.abs(v).max(), 1e-12)
    _, vid = np.unique(np.round(v / scale * 1e9).astype(np.int64), axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    nv = int(vid.max()) + 1
    e = np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(nv, nv))
    n, comp = connected_components(graph, directed=False)
    tri_label = comp[vid[:, 0]]
    order = np.argsort(-np.bincount(tri_label, minlength=n), kind="stable")
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    return rank[tri_label], n
