"""Complete study of a shape in a waveguide: S-parameters, R/T/A, effective permittivity and RCS.

    tri = read_stl(path) * 1e-3                    # triangles in metres
    res = run_study(tri, StudySettings(eps_solid=8 - 4j))                       # tiled unit cell
    res = run_study(tri, StudySettings(placement="object", fit="as_is"))        # one whole object
    res = run_study([Part([(cell, pla)], cells_thick=2),                         # several layers,
                     Part([(core, carbon), (skin, ferrite)], placement="object", fit="fill")], settings)
                                                                                 # bodies and materials

Placement:
  "periodic"  the shape is one unit cell, tiled across the guide opening and `cells_thick` deep
  "object"    the shape is the whole sample/part, placed once: centred at its real size
              (fit="as_is") or stretched across the opening (fit="fill"); thickness = its z size
The wave travels along +z with E along y (TE10). Open (non-watertight) surfaces are
voxelized with a 3-axis majority vote.

Materials: each body of a Part has a Material (complex eps and mu); the part's empty
space has `fill` (air by default). Parts are stacked along z, part 1 facing port 1.
Mixed tets get anisotropic eps and mu tensors (materials.subcell_tensors). With
averaging="conforming" no element mixes materials:
  periodic parts  get the eps/mu tensor of their lattice from a conforming mesh of ONE unit
                  cell (cellhom.py: exact walls, quasi-static) and are solved as homogeneous
                  anisotropic slabs, meshed by the wavelength rather than by their walls;
  objects         are cut out of the waveguide mesh along their real surface (conform.py),
                  with elements refined near it, and solved full-wave with exact geometry.
Homogenization: one layer -> NRW of the whole sample (eps, and mu when any material is
magnetic). Several layers -> each layer is simulated alone and NRW gives its eps/mu; the
RCS and the metal-backed check model then use these layers as a stack.

Steps (each reports progress through `progress(fraction, message)`):
 1. voxelize the shape and place it in the sample region
 2. gmsh mesh of the waveguide section; anisotropic sub-cell permittivity tensors
    (settings.adaptive: the mesh is refined first, pass by pass, until the S-parameters stop
    changing between passes: adaptive.py, _adapt_stack)
 3. two-port waveguide FEM, both ports excited -> S11, S21, S12, S22
 4. NRW -> effective permittivity (and permeability); Hashin-Shtrikman bounds for two phases
 5. full-wave check: same sample with a metal short behind it vs the homogenized layer model
 6. physical-optics RCS of a coated metal plate vs the bare plate
`cancel()` returning True stops the run between frequencies (raises Cancelled).
"""
import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import dispersion
from .constants import C0

EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi
from .gmsh_io import waveguide_with_sample
from .materials import hashin_shtrikman, subcell_eval, subcell_tensors
from .nrw import extract, gap_correct, shorted_eps
from .power import power_table
from .linsolve import FactorTooLarge
from .rcs import dbsm, multilayer_metal_backed_reflection, plate_rcs
from . import gpu, sysinfo, threads
from .stl_lattice import lattice_from_triangles
from .structured import KINDS as MESHER_NAMES, axis_coords, cross_section_mesh, element_volumes, grid_mesh, section_outlines, with_new_z
from .waveguide import (SIGMA_MIN, WALL_METALS, RectWaveguide, _propagation_constant, deembed, skin_depth,
                        surface_impedance, te10_wall_attenuation)


class Cancelled(Exception):
    pass


WAVEGUIDES = {   # name: (a_mm, b_mm, f_min_GHz, f_max_GHz): EIA standard guides, recommended TE10 bands
    "WR-430 (L/S band)": (109.22, 54.61, 1.70, 2.60),
    "WR-340 (S band, low)": (86.36, 43.18, 2.20, 3.30),
    "WR-284 (S band)": (72.136, 34.036, 2.60, 3.95),
    "WR-187 (C band, low)": (47.549, 22.149, 3.95, 5.85),
    "WR-159 (C band)": (40.386, 20.193, 4.90, 7.05),
    "WR-137 (C band)": (34.849, 15.799, 5.85, 8.20),
    "WR-112 (H band)": (28.499, 12.624, 7.05, 10.00),
    "WR-90 (X band)": (22.86, 10.16, 8.20, 12.40),
    "WR-75 (X/Ku band)": (19.050, 9.525, 10.00, 15.00),
    "WR-62 (Ku band)": (15.799, 7.899, 12.40, 18.00),
    "WR-51 (K band, low)": (12.954, 6.477, 15.00, 22.00),
    "WR-42 (K band)": (10.668, 4.318, 18.00, 26.50),
    "WR-34 (K/Ka band)": (8.636, 4.318, 22.00, 33.00),
    "WR-28 (Ka band)": (7.112, 3.556, 26.50, 40.00),
}


@dataclass
class StudySettings:
    eps_solid: complex = 2.7 - 0.03j
    cells_thick: int = 2
    a_mm: float = 22.86
    b_mm: float = 10.16
    f_min_ghz: float = 8.2
    f_max_ghz: float = 12.4
    n_freq: int = 22
    gap_mm: float = 5.0             # air line between each port and the sample (used when gap_auto is off)
    gap_auto: bool = True           # air line = required_gap_mm: the slowest evanescent mode decays 40 dB
    side_gap_mm: tuple = (0.0, 0.0)  # air between a periodic (slab) sample and the side walls, per side (x, y):
                                    # a printed sample narrower than the guide (dy is in series with E)
    elements_per_cell: int = 6
    h_air_mm: float = 1.0           # 2 mm air elements gave ~1.9 % eps error (solid-cube check)
    port_modes: int = 6
    voxels_per_cell: int = 160
    averaging: str = "conforming"                   # "conforming": exact walls (conform.py, cellhom.py; the default:
                                                    # sub-cell averaging mixes solid and air inside an element, which
                                                    # biased eps' by +6 % on a sphere lattice at 8 elements per cell),
                                                    # or "anisotropic" / "isotropic" sub-cell averaging
    panel_mm: tuple = (180.0, 180.0)
    rcs_angle_max: float = 60.0
    rcs_angle_points: int = 481
    pattern_ghz: tuple = field(default=())          # empty -> band start, centre, end
    check_metal_backed: bool = True
    check_points: int = 101                         # output points of the full-wave check (solved adaptively)
    order: int = 2                                  # Nedelec order 1-3. 2 by default: curved
                                                    # interface elements need it, and on a lossy slab (eps 6 - 1.5j,
                                                    # 4 mm, WR-90) it was 30 times more accurate than order 1 with a
                                                    # third of the unknowns
    placement: str = "periodic"                     # "periodic" unit cell, or one whole "object"
    fit: str = "as_is"                              # object only: "as_is" (centred) or "fill" the opening
    threads: int = field(default_factory=lambda: threads.available())   # CPU cores for MKL PARDISO and BLAS: all physical cores
    ports: int = 2                                  # waveguide: 2 = two-port (S11, S21, NRW), 1 = one-port with a
                                                    # metal short right behind the sample (S11 only, the
                                                    # short-circuited line method; mu = 1 assumed for eps)
    port2: str = "port"                             # two-port waveguide: what ends the guide behind the sample:
                                                    # "port" (modal wave port, exact) or "pml" (an air line into a
                                                    # perfectly matched layer closed by metal; S21 read where it starts)
    pml_mm: float = 0.0                             # PML thickness (mm); 0 = auto, a third of the longest guide wavelength
    wg_symmetry: str = "auto"                       # whole-sample waveguide runs: "auto" solves only the half or quarter
                                                    # of the guide the placed sample is mirror-symmetric about (x = a/2,
                                                    # a PMC plane; y = b/2, a PEC plane), with the same S as the whole
                                                    # guide (guide_symmetry); "off" always meshes the whole guide
    lattice_align: str = "wall"                     # a periodic part across the guide: "wall" (a cell corner at the
                                                    # x = 0, y = 0 walls) or "centre" (a cell centred in the guide, so the
                                                    # cut cells at the two walls match and the sample is symmetric)
    pml_reflection: float = 1e-3                    # design reflection of the PML for TE10 at the band start
    excitation: str = "waveguide"                   # "waveguide" (TE10 guide: S, NRW, RCS) or "floquet"
                                                    # (plane wave on an infinite array: floquet.py)
    floquet_angles: tuple = (0.0, 30.0, 45.0, 60.0)  # incidence angles theta (deg) of a Floquet study
    floquet_phi: float = 0.0                        # azimuth of the plane of incidence (deg from x)
    floquet_backing: str = "metal"                  # "metal" (a metal plate right behind the array) or "none"
    floquet_guide: bool = False                     # waveguide excitation, sample model "infinite array, one unit cell":
                                                    # the cell at the TE10 angle of the a x b guide at each frequency
                                                    # (floquet.te10_angle_deg); S11 (and S21 with ports=2), NRW eps
    floquet_fit: str = "as_is"                      # that model: "as_is" (the cell at its real size) or "whole" (the cell
                                                    # scaled in x, y to a / n x b / m, so whole cells fill the guide)
    floquet_half: str = "auto"                      # that model: "auto" (a cell mirror-symmetric in y is solved on its
                                                    # half between PEC / PMC mirror planes, floquet.MirrorPair) or "off"
    wall_metal: str = "pec"                         # metal of the waveguide walls, the one-port short and the Floquet
                                                    # backing plate: "pec" (lossless) or a WALL_METALS key, or "custom"
                                                    # (wall_sigma); a real metal is a surface impedance (lossy)
    wall_sigma: float = 0.0                         # S/m, for wall_metal "custom"
    wall_rough_um: float = 0.0                      # rms roughness of the metal surface (um), Hammerstad factor
    fast_sweep: bool = False                        # adaptive frequency sweep: a few FEM solves + rational
                                                    # (AAA) interpolation to all n_freq points (fastsweep.py)
    sweep_tol: float = 5e-4                         # fast sweep: stop when successive fits agree to this |dS|
    field_maps: bool = True                         # |E| and absorbed-power maps + power by part (fields.py)
    convergence: bool = False                       # repeat at Coarse / Medium / Fine and extrapolate (convergence.py)
    compute: str = "auto"                           # sparse solver hardware: "auto" (the GPU only if it proves faster
                                                    # and accurate on this problem), "cpu", or "gpu" (gpu.py)
    out_of_core: str = "auto"                       # matrix factors on disk (linsolve.out_of_core): "auto" (only when
                                                    # they would not fit the free memory), "on" (always: much less
                                                    # memory, 3-10x slower; the mesh fit allows OOC_FIT_FACTOR x more),
                                                    # or "off" (a factorization that does not fit stops the run)
    adaptive: bool = True                           # adaptive mesh refinement: solve, refine where the field error is
                                                    # largest, repeat until the S-parameters stop changing (adaptive.py).
                                                    # On by default, as in HFSS: every run then states its mesh error
                                                    # (res["uncertainty"]); skipped with a warning where it cannot run
                                                    # (structured meshes, the convergence study)
    adaptive_delta_s: float = 0.01                  # converged when max |S(pass N) - S(pass N-1)| is below this
                                                    # twice in a row (adaptive.CONFIRM)
    adaptive_max_passes: int = 8                    # at most this many solve-and-refine passes
    adaptive_refine_pct: float = 30.0               # % of the elements with the largest error refined per pass
    adaptive_freq_ghz: tuple = ()                   # solution frequencies of the passes; empty: band start, centre, end
    curved: bool = True                            # conforming objects at order >= 2 (built-in solver): the cut
                                                    # interface is lifted onto the object's true surface with
                                                    # curved second-order elements (curving.py)
    auto_system: bool = True                        # "Optimise for this PC" (shapespro/sysprofile.py): all physical cores,
                                                    # compute "auto" and mesh_fit on, applied to every estimate and run
    mesh_fit: bool = False                          # coarsen the mesh until the run fits this PC's memory
                                                    # (fit_to_memory; elements_per_cell then may be fractional)
    mesh_note: str = ""                             # what fit_to_memory changed (kept with the results)
    mesher: str = "gmsh"                            # waveguide mesh: "gmsh" (unstructured tetrahedra), or a structured
                                                    # grid through every interface (structured.py): "voxel" (6 tets per
                                                    # brick), "hex" (Nedelec bricks: fewer unknowns) or "prism" (an
                                                    # extruded cross-section mesh: thin layers, extruded samples)

    @property
    def freqs(self):
        return np.linspace(self.f_min_ghz, self.f_max_ghz, self.n_freq) * 1e9

    def patterns(self):
        if self.pattern_ghz:
            return tuple(self.pattern_ghz)
        return (self.f_min_ghz, round((self.f_min_ghz + self.f_max_ghz) / 2, 2), self.f_max_ghz)

    def to_dict(self):
        d = asdict(self)
        d["eps_solid"] = [self.eps_solid.real, self.eps_solid.imag]
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        e = d.get("eps_solid", cls.eps_solid)
        if isinstance(e, (list, tuple)):
            e = complex(e[0], e[1])
        elif isinstance(e, str):
            e = complex(e.replace(" ", ""))
        d["eps_solid"] = complex(e)
        for k in ("panel_mm", "pattern_ghz", "floquet_angles", "side_gap_mm", "adaptive_freq_ghz"):
            if k in d:
                d[k] = tuple(d[k])
        if d.get("solver") == "ngsolve" and int(d.get("order", 2) or 2) > 3:
            d["order"] = 3                           # projects saved with the removed NGSolve solver (orders up to 4)
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass(frozen=True)
class Material:
    """A material: complex relative permittivity and permeability (eps' - j eps'', mu' - j mu'').

    model (optional) makes it dispersive: a JSON string {"eps": spec, "mu": spec} of
    dispersion.py models (either may be missing); eps / mu then hold the nominal values (used for
    mesh sizing and estimates) and eps_at / mu_at give the values at each frequency.

    Conductivity, as in HFSS: sigma (S/m) is the material's bulk conductivity. It adds a conduction loss that
    falls with frequency, eps(f) = eps' - j (eps'' + sigma / (w eps0)), on top of the constant dielectric loss
    eps'' (= eps' tan delta). A material with sigma is dispersive (solved at each frequency).

    Surface coating (optional), on every body of this material (e.g. an MWCNT dip coat): either a sheet
    resistance coating_ohm (ohm per square, frequency independent), or, like an HFSS layered impedance, a film
    conductivity coating_sigma (S/m) and thickness coating_um (um): its sheet impedance is
    Z_s(f) = gamma / (2 sigma tanh(gamma t / 2)), gamma = sqrt(j w mu0 (sigma + j w eps0)), which is
    1 / (sigma t) for a film much thinner than the skin depth and includes the skin effect otherwise. It is a
    tangential surface current, modelled exactly (an impedance sheet) on the conforming mesh and in the
    conforming unit-cell homogenization; sub-cell averaging and plane-wave runs cannot represent it."""
    name: str = "Air"
    eps: complex = 1.0
    mu: complex = 1.0
    model: str = ""
    coating_ohm: float = 0.0
    sigma: float = 0.0
    coating_sigma: float = 0.0
    coating_um: float = 0.0

    @property
    def key(self):
        return (self.name, complex(self.eps), complex(self.mu), self.model, float(self.coating_ohm), float(self.sigma),
                float(self.coating_sigma), float(self.coating_um))

    @property
    def models(self):
        return json.loads(self.model) if self.model else {}

    @property
    def dispersive(self):
        m = self.models
        return bool(m.get("eps") or m.get("mu")) or self.sigma > 0

    @property
    def coated(self):
        return self.coating_ohm > 0 or (self.coating_sigma > 0 and self.coating_um > 0)

    def coating_rs(self, f):
        """Sheet impedance (ohm per square, complex) of the coating at f (Hz)."""
        if self.coating_sigma > 0 and self.coating_um > 0:
            w = 2 * np.pi * np.asarray(f, float)
            sig, t = self.coating_sigma, self.coating_um * 1e-6
            g = np.sqrt(1j * w * MU0 * (sig + 1j * w * EPS0))
            return g / (2 * sig * np.tanh(g * t / 2))
        return complex(self.coating_ohm) + 0 * np.asarray(f, float)

    def eps_at(self, freqs):
        spec = self.models.get("eps")
        f = np.asarray(freqs, float)
        e = dispersion.evaluate(spec, f) if spec else np.full(f.shape, complex(self.eps))
        if self.sigma > 0:                       # conduction loss, sigma / (w eps0)
            e = e - 1j * self.sigma / (2 * np.pi * np.where(f > 0, f, np.inf) * EPS0)
        return e

    def mu_at(self, freqs):
        spec = self.models.get("mu")
        f = np.asarray(freqs, float)
        return dispersion.evaluate(spec, f) if spec else np.full(f.shape, complex(self.mu))

    def to_dict(self):
        e, m = complex(self.eps), complex(self.mu)
        out = {"name": self.name, "eps": [e.real, e.imag], "mu": [m.real, m.imag]}
        if self.model:
            out["model"] = self.models
        for k in ("coating_ohm", "sigma", "coating_sigma", "coating_um"):
            if getattr(self, k):
                out[k] = float(getattr(self, k))
        return out

    @classmethod
    def from_dict(cls, d):
        def cx(v, default):
            if v is None:
                return complex(default)
            if isinstance(v, (list, tuple)):
                return complex(v[0], v[1])
            return complex(str(v).replace(" ", "")) if isinstance(v, str) else complex(v)
        model = d.get("model") or ""
        if isinstance(model, dict):
            model = {k: v for k, v in model.items() if k in ("eps", "mu") and v}
            model = json.dumps(model, sort_keys=True) if model else ""
        vals = {}
        for k, what in (("coating_ohm", "coating sheet resistance (ohm per square)"), ("sigma", "conductivity (S/m)"),
                        ("coating_sigma", "coating conductivity (S/m)"), ("coating_um", "coating thickness (um)")):
            v = float(d.get(k) or 0.0)
            if v < 0 or not np.isfinite(v):
                raise ValueError(f"material '{d.get('name')}': the {what} must be a positive number")
            vals[k] = v
        return cls(str(d.get("name", "material")), cx(d.get("eps"), 1.0), cx(d.get("mu"), 1.0), model, **vals)


AIR = Material("Air", 1.0, 1.0)


@dataclass
class Part:
    """One layer of the sample: bodies (each with its material) in one shared frame.

    The parts of a study are stacked along z (the wave direction) in list order,
    part 1 facing port 1. `fill` is the material of the part's empty space (its whole
    layer for a periodic cell, its bounding box for an object); air by default.
    Where bodies overlap, the later body wins.
    """
    bodies: list                      # [(triangles (n, 3, 3) in metres, Material)]
    placement: str = "periodic"       # "periodic" unit cell (tiled) or one whole "object"
    fit: str = "as_is"                # object: "as_is" (centred, real size) or "fill" (stretched)
    cells_thick: int = 2              # periodic: cells through the thickness
    fill: Material = AIR
    air_before_mm: float = 0.0        # air spacer before this part (ignored for the first part)
    name: str = ""

    @property
    def materials(self):
        return [m for _, m in self.bodies] + [self.fill]

    def bounds(self):
        v = np.concatenate([np.asarray(t, float).reshape(-1, 3) for t, _ in self.bodies])
        return v.min(0), v.max(0)


def _as_parts(geometry, s):
    """Parts from a list of Part, or legacy triangles + settings (one body of eps_solid)."""
    if isinstance(geometry, (list, tuple)) and geometry and isinstance(geometry[0], Part):
        return list(geometry)
    return [Part(bodies=[(np.asarray(geometry, float), Material("solid", s.eps_solid))],
                 placement=s.placement, fit=s.fit, cells_thick=s.cells_thick)]


def _wave_index(materials, f=None):
    """Largest |n| = sqrt|eps mu| among materials (sets the wavelength to resolve); at f (Hz) when given, so a
    conductivity's loss sigma / (w eps0) counts."""
    if f:
        return max(np.sqrt(abs(complex(m.eps_at([f])[0]) * complex(m.mu_at([f])[0]))) for m in materials)
    return max(np.sqrt(abs(complex(m.eps) * complex(m.mu))) for m in materials)


# Elements per wavelength (at Medium, 6 elements per cell), chosen so that the longest edges (about 2 x the
# target in gmsh meshes) meet the resolution rule of each order: lambda/10 (order 1) and lambda/5 (order 2) from
# the verification specification, extended to lambda/3.5 (order 3) and lambda/3 (order 4) (RESOLUTION_PER_LAMBDA).
# Order 1 then keeps the phase error of a homogeneous region near 0.2 %, higher orders far below it. Air elements
# are scaled the same way. Sub-cell lattices also follow their cell (lattice_h).
RESOLUTION_PER_LAMBDA = {1: 10.0, 2: 5.0, 3: 3.5, 4: 3.0}
PPW = {1: 30.0, 2: 11.0, 3: 7.5, 4: 6.5}
AIR_SCALE = {1: 1.0, 2: 2.2, 3: 3.2, 4: 3.6}
# Unknowns per tet relative to order 1, and cost of a factorization per unknown (fill-in)
DOF_FACTOR = {1: 1.0, 2: 5.8, 3: 17.6, 4: 38.0}
COST_FACTOR = {1: 1.0, 2: 1.5, 3: 2.2, 4: 3.0}
TOO_LARGE = 2.0               # refuse a run whose memory estimate exceeds this many times the PC's RAM
TOO_LARGE_OOC = 4.0           # ... with out-of-core factorization allowed (the factors go to disk)
OOC_FIT_FACTOR = 3.0          # "Fit to this PC" with out_of_core "on": the in-core estimate may be this many times the budget


def too_large_factor(s):
    """The TOO_LARGE limit of these settings: higher when the factors may go to disk."""
    return TOO_LARGE if getattr(s, "out_of_core", "auto") == "off" else TOO_LARGE_OOC


class ProblemTooLarge(RuntimeError):
    """The FEM system cannot fit in this computer's memory."""


# memory and time per unknown of the factorization relative to gmsh tets (PARDISO's analysis on the same sample:
# bricks have ~31 non-zeros per row, prisms ~24, tets ~16)
MESHER_COST = {"gmsh": 1.0, "voxel": 0.95, "hex": 1.5, "prism": 1.4}


def memory_gb_for(unknowns, order, kind="gmsh"):
    """Peak memory (GB) of the factorization for `unknowns` at an element order (fitted to runs), on a mesh kind."""
    return COST_FACTOR[order] * MESHER_COST.get(kind, 1.0) * (unknowns / 133e3) ** 1.4


def too_large_message(unknowns, need_gb, total_gb, detail=""):
    need = f"{need_gb:,.0f}" if need_gb >= 10 else f"{need_gb:.2g}"
    return (f"Too large for this PC: {detail}about {unknowns / 1e6:.1f} M unknowns, which needs roughly "
            f"{need} GB of memory; this PC has {total_gb:.1f} GB. Make the problem smaller: the "
            "sub-cell averaging material model (no refinement along the object's surface), a coarser mesh "
            "density, a smaller or thinner sample, or one periodic unit cell instead of a whole lattice block.")


# "Fit to this PC": the finest mesh, no finer than the chosen density, whose factorization fits
FIT_RAM = 0.75                # memory budget: this fraction of the PC's RAM (the OS and the interface keep the rest)
FIT_MIN_EPC = 3.0             # never coarser than this many elements per cell (Coarse is 4)
FIT_MAX_ERR = 2.0             # ... nor coarser than an expected discretization error of this many %
FIT_AIR_MAX = 1.5             # air elements coarsen with the sample, at most by this factor (as Coarse in convergence.py)
DENSITY = {4: "Coarse", 6: "Medium", 8: "Fine"}


def expected_error_pct(epc, order, averaged=False):
    """Rough discretization error (%) at `epc` elements per cell: about 0.2 % at Medium (what PPW is
    set for) scaling as h^(2p) for the phase error of order p; sub-cell averaged lattices as h^2."""
    p = 1 if averaged else order
    return 0.2 * (6.0 / epc) ** (2 * p)


def density_name(epc):
    return DENSITY.get(float(epc)) or f"{float(epc):.2f} per cell"


def fit_to_memory(estimate_fn, parts, s, total_gb, available_gb=None):
    """(settings, info): the settings with the mesh coarsened until estimate_fn(parts, settings)
    needs at most the budget (FIT_RAM of total_gb, and at most 90 % of the memory free now when
    available_gb is given), never below FIT_MIN_EPC or past FIT_MAX_ERR expected error.
    info: requested / used density, memory before and after, budget, expected errors, whether it
    fits, and other changes that would fit (suggestions). Unchanged settings when it already fits."""
    from dataclasses import replace as _replace
    o = _order(s)
    averaged = s.averaging != "conforming" and any(p.get("placement", s.placement) != "object" for p in parts)
    req = float(s.elements_per_cell)
    budget = FIT_RAM * total_gb if total_gb else None
    if budget and available_gb:
        budget = min(budget, 0.9 * available_gb)
    if budget and getattr(s, "out_of_core", "auto") == "on":
        budget *= OOC_FIT_FACTOR                  # most of the factors live on disk
    first = estimate_fn(parts, s)
    info = {"requested_epc": req, "requested_name": density_name(req), "requested_gb": first["memory_gb"],
            "budget_gb": budget, "total_gb": total_gb, "available_gb": available_gb,
            "budget_from": "free" if budget and available_gb and budget < FIT_RAM * total_gb else "total", "epc": req, "name": density_name(req),
            "memory_gb": first["memory_gb"], "changed": False, "fits": budget is None or first["memory_gb"] <= budget,
            "err_pct": expected_error_pct(req, o, averaged), "requested_err_pct": expected_error_pct(req, o, averaged),
            "h_air_mm": s.h_air_mm, "suggestions": []}
    if budget is None or info["fits"] or getattr(s, "convergence", False):
        return s, info

    def at(epc, base=s):
        r = req / epc
        t = _replace(base, elements_per_cell=round(epc, 3), h_air_mm=base.h_air_mm * min(r, FIT_AIR_MAX))
        return t, estimate_fn(parts, t)

    # floor: FIT_MIN_EPC, or the density where the expected error reaches FIT_MAX_ERR (higher orders)
    floor = max(FIT_MIN_EPC, 6.0 / (FIT_MAX_ERR / 0.2) ** (1 / (2 * (1 if averaged else o))))
    floor = min(floor, req)
    best = (s, first)
    epc = req
    while epc > floor + 1e-9:                     # descend in 3 % steps: robust to the estimate's corners
        epc = max(epc * 0.97, floor)
        t, e = at(epc)
        best = (t, e)
        if e["memory_gb"] <= budget:
            break
    t, e = best
    info.update(epc=float(t.elements_per_cell), name=density_name(t.elements_per_cell), memory_gb=e["memory_gb"],
                changed=True, fits=e["memory_gb"] <= budget, err_pct=expected_error_pct(t.elements_per_cell, o, averaged),
                h_air_mm=t.h_air_mm)
    if not info["fits"]:                          # what else would bring it inside the budget
        alts = []
        if s.averaging == "conforming" and any(p.get("placement", s.placement) == "object" for p in parts):
            alts.append(("sub-cell averaging material model", parts, _replace(s, averaging="anisotropic")))
        thick = [dict(p, cells_thick=1) if p.get("placement", s.placement) != "object" and int(p.get("cells_thick", s.cells_thick)) > 1
                 else p for p in parts]
        if thick != parts:
            alts.append(("1 cell thick (periodic parts)", thick, s))
        if o > 1:
            alts.append((f"element order {o - 1}", parts, _replace(s, order=o - 1)))
        for label, ps, base in alts:
            a, ea = s, estimate_fn(ps, base)
            if ea["memory_gb"] > budget:                       # coarsen that variant too, to the same floor
                for k in range(80):
                    x = max(req * 0.97 ** (k + 1), floor)
                    a = _replace(base, elements_per_cell=round(x, 3), h_air_mm=base.h_air_mm * min(req / x, FIT_AIR_MAX))
                    ea = estimate_fn(ps, a)
                    if ea["memory_gb"] <= budget or x <= floor:
                        break
            if ea["memory_gb"] <= budget:
                info["suggestions"].append({"change": label, "memory_gb": ea["memory_gb"],
                                            "name": density_name(a.elements_per_cell if a is not s else req)})
    note = (f"Fit to this PC: {info['requested_name']} needs ~{info['requested_gb']:.1f} GB, using "
            f"{info['epc']:.2f} elements per cell (~{info['memory_gb']:.1f} GB"
            + (f" of a {budget:.1f} GB budget" if info["fits"] else f", still above the {budget:.1f} GB budget at the "
               "coarsest accurate mesh") + f"), expected error ~{info['err_pct']:.1f} %")
    info["note"] = note
    return _replace(t, mesh_note=note), info


GAP_DECAY = np.log(100.0)      # 40 dB amplitude decay of the slowest evanescent mode over the air line
GAP_CAP_MM = 150.0


def _extraction_notes(eps, eps_nrw, n, magnetic, notes, say):
    """Say how eps_eff was extracted: the NRW branch for a thick sample, and where the iterative fit replaced NRW."""
    if n:
        notes.append(f"The sample is more than a guided wavelength thick: NRW phase branch n = {n} was chosen (the one "
                     "with the flattest eps_eff across the band; every branch fits the S-parameters).")
    if magnetic:
        return
    dev = np.abs(eps - eps_nrw) / np.maximum(np.abs(eps), 1e-12)
    if np.nanmax(dev) > 0.01:
        k = int(np.nanargmax(dev))
        notes.append(f"eps_eff is the iterative fit of S11 and S21 (mu = 1, NIST method), stable where the sample is a multiple "
                     f"of half a guided wavelength thick; plain NRW differs by up to {np.nanmax(dev):.0%} (at point {k + 1}), "
                     "shown dashed on the eps_eff chart.")
    say("eps_eff: iterative fit of S11 and S21 (mu = 1), seeded by NRW" + (f", branch n = {n}" if n else ""))


# The ports treat their first port_modes modes exactly (waveguide.RectWaveguide), so those may reach the ports; on an
# unstructured (gmsh) port mesh the discrete modes are not quite orthogonal, so an exactly treated mode is
# still let decay GAP_DECAY_EXACT there. Measured on an off-centre post (eps 10, strong TE20) in WR-90 with 6 port modes,
# max |dS| against 51.5 mm lines: bricks 0.0033 at 14.5 mm (mesh noise ~0.002); gmsh 0.0098 at 14.5 mm, 0.0027 at
# 39 mm (gmsh mesh-to-mesh noise ~0.0035). With 1 port mode 14.5 mm gives 0.023 (bricks) / 0.031 (gmsh).
GAP_DECAY_EXACT = np.log(10 ** 1.5)   # 30 dB for exactly treated evanescent modes on unstructured port meshes
GAP_MIN_MM = 5.0


def gap_rule(s):
    """(air line in mm, mode that sets it, its decay in dB) of the automatic air line: the slowest evanescent mode at
    f_max that the ports do NOT treat exactly (beyond the first port_modes) decays GAP_DECAY (40 dB); on gmsh
    meshes the exactly treated evanescent modes also decay GAP_DECAY_EXACT (30 dB). 0.5 mm steps, at least
    GAP_MIN_MM, capped at GAP_CAP_MM. With port_modes = 1 this is the old rule (40 dB of the slowest evanescent mode)."""
    from .waveguide import rect_modes
    a, b = sorted((s.a_mm * 1e-3, s.b_mm * 1e-3), reverse=True)
    k0 = 2 * np.pi * s.f_max_ghz * 1e9 / C0
    n = max(int(getattr(s, "port_modes", 1) or 1), 1)
    modes = rect_modes(a, b, n + 40)
    unstructured = (getattr(s, "mesher", "gmsh") or "gmsh") == "gmsh"
    need = []                                                   # (length m, mode, dB)
    for i, m in enumerate(modes):
        if m.kc <= k0 * (1 + 1e-9):
            continue                                            # propagating: decay is not what bounds it
        alpha = np.sqrt(m.kc**2 - k0**2)
        if i >= n:
            need.append((GAP_DECAY / alpha, m.name, 40))
            break                                               # the slowest untreated one (modes sorted by kc)
        if unstructured:
            need.append((GAP_DECAY_EXACT / alpha, m.name, 30))
    if not need:
        return GAP_CAP_MM, None, None
    L, name, db = max(need)
    return float(min(max(np.ceil(L * 1e3 * 2) / 2, GAP_MIN_MM), GAP_CAP_MM)), name, db


def required_gap_mm(s):
    """Automatic air line (mm) between each port and the sample (gap_rule)."""
    return gap_rule(s)[0]


def resolved(s):
    """The settings a run actually uses: with gap_auto, the air line is required_gap_mm."""
    if getattr(s, "gap_auto", False) and getattr(s, "excitation", "waveguide") != "floquet":
        from dataclasses import replace as _replace
        g = required_gap_mm(s)
        if abs(g - s.gap_mm) > 1e-9:
            return _replace(s, gap_mm=g)
    return s


def check_passive(material, freqs):
    """Refuse an active material: with exp(+j w t), loss is eps'' = -Im(eps) >= 0 and mu'' >= 0."""
    e, m = material.eps_at(freqs), material.mu_at(freqs)
    if np.any(np.imag(e) > 1e-9) or np.any(np.imag(m) > 1e-9):
        bad = "eps" if np.any(np.imag(e) > 1e-9) else "mu"
        v = (e if bad == "eps" else m)[np.argmax(np.imag(e if bad == "eps" else m))]
        raise ValueError(f"material '{material.name}' would generate power: {bad} = {v.real:.4g} {'+' if v.imag >= 0 else '-'} "
                         f"j{abs(v.imag):.4g} (with exp(+j w t) a lossy material is {bad}' - j{bad}'' with {bad}'' >= 0). "
                         "Enter the loss as a positive eps'' (or tan delta).")


def unit_cell_guide(s):
    """True for a waveguide study solved as an infinite array from one unit cell (floquet_study with guide=)."""
    return getattr(s, "excitation", "waveguide") == "waveguide" and bool(getattr(s, "floquet_guide", False))


def _order(s):
    o = int(getattr(s, "order", 1) or 1)
    if not 1 <= o <= 3:
        raise ValueError(f"element order {o} is not available (1..3)")
    return o


AIR_PPW = 24.0                # air elements: at most lambda0(f_max) / AIR_PPW at order 1 (longest edges ~ lambda/12)


def h_air(s):
    """Air element size (m) for the settings' order: h_air_mm, and never coarser than lambda0(f_max) / AIR_PPW
    (1.0 mm in X band; a fixed 1 mm would be too coarse in K band), scaled by the order."""
    lam = C0 / (s.f_max_ghz * 1e9)
    return min(s.h_air_mm * 1e-3, lam / AIR_PPW) * AIR_SCALE[_order(s)]


def uses_pml(s, ports=None):
    """True when a two-port waveguide run ends in a PML behind the sample instead of port 2."""
    return (getattr(s, "port2", "port") == "pml" and getattr(s, "excitation", "waveguide") == "waveguide"
            and (ports if ports is not None else getattr(s, "ports", 2)) == 2)


MESHERS = ("gmsh", "voxel", "hex", "prism")
# unknowns per grid cell of a structured mesh at order 1 (hex: one per edge, 3 per brick; prism: a gmsh triangle
# mesh of size h has ~2.3 triangles per h^2, so ~3.5 horizontal + ~1.15 vertical edges per h^2 and layer; voxel:
# 7 edges per brick split into 6 tets, times the order's DOF_FACTOR)
STRUCTURED_DOFS = {"hex": 3.0, "prism": 4.6, "voxel": 7.0}
# Wavelength-based element sizes relative to gmsh's, (across the guide, along z): a gmsh target h gives edges up to
# ~2 h, a grid exactly h, and bricks and prisms integrate with the blended rule (structured.MASS_LUMP: fourth-order
# phase error along the grid). Measured on a lossy slab filling WR-90 (eps 4 - 1j and 12 - 0.5j): bricks at lambda/22
# match gmsh's Medium (lambda/30) |dS| ~0.002 with about half the unknowns. A prism's triangles come from gmsh
# (edges up to ~2 h as in 3-D), so only its layers take the brick scale; voxel tetrahedra keep gmsh's sizes.
STRUCTURED_H = {"gmsh": (1.0, 1.0), "voxel": (1.0, 1.0), "hex": (30.0 / 22.0, 30.0 / 22.0), "prism": (1.0, 30.0 / 22.0)}


def mesher(s):
    m = getattr(s, "mesher", "gmsh") or "gmsh"
    if m not in MESHERS:
        raise ValueError(f"unknown mesh type {m!r} (choose {', '.join(MESHERS)})")
    return m


def h_air_mesh(s, axis=2):
    """Air element size (m) of the run's mesh type across the guide (axis 0, 1) or along it (2): h_air, scaled by
    STRUCTURED_H for bricks and prisms."""
    return h_air(s) * STRUCTURED_H[mesher(s)][0 if axis < 2 else 1]


def check_mesher(s):
    """Raise ValueError for a mesh type that cannot run these settings (hexahedra and prisms are lowest-order
    elements of the built-in solver)."""
    m = mesher(s)
    if m in ("hex", "prism"):
        name = "Hexahedral (brick)" if m == "hex" else "Prism"
        if _order(s) != 1:
            raise ValueError(f"{name} elements are lowest order: choose element order 1 in Mesh & solver (the gmsh or "
                             "voxel tetrahedra give orders 2 and 3)")


def pml_plan(s):
    """(thickness d in m, alpha_max) of the PML behind port 2: d = pml_mm, or a third of the TE10 guide wavelength
    at the band start (the longest), at least 6 air elements; alpha_max for the design reflection at the band start
    (waveguide.pml_alpha_max)."""
    from .waveguide import pml_alpha_max
    a = s.a_mm * 1e-3
    k0 = 2 * np.pi * s.f_min_ghz * 1e9 / C0
    beta = float(np.sqrt(max(k0**2 - (np.pi / a)**2, 1e-12)))
    d = float(s.pml_mm) * 1e-3 if float(getattr(s, "pml_mm", 0) or 0) > 0 else max(2 * np.pi / beta / 3, 6 * h_air(s))
    return d, float(pml_alpha_max(beta, d, float(getattr(s, "pml_reflection", 1e-3) or 1e-3)))


def wall_sigma(s):
    """Conductivity (S/m) of the metal walls / short / backing plate in the settings; 0 for PEC."""
    metal = getattr(s, "wall_metal", "pec") or "pec"
    if metal == "custom":
        sig = float(getattr(s, "wall_sigma", 0) or 0)
        if sig < SIGMA_MIN:
            raise ValueError(f"the wall conductivity must be at least {SIGMA_MIN:.0e} S/m (a good conductor): the "
                             f"surface-impedance model does not hold below that")
        return sig
    if metal not in WALL_METALS:
        raise ValueError(f"unknown wall metal {metal!r}: choose one of {', '.join(WALL_METALS)} or custom")
    return WALL_METALS[metal][1]


def wall_impedance(s):
    """Z_s(f) (callable, ohm) of the metal in the settings, or None for PEC."""
    sig = wall_sigma(s)
    if sig <= 0:
        return None
    rough = max(0.0, float(getattr(s, "wall_rough_um", 0) or 0)) * 1e-6
    return lambda f: complex(surface_impedance(f, sig, rough))


def wall_info(s, f, length=None):
    """The metal at f (Hz): name, sigma, R_s (mOhm), skin depth (um); with `length` (m) also the analytic TE10
    wall loss of an empty guide that long (dB). None for PEC."""
    sig = wall_sigma(s)
    if sig <= 0:
        return None
    metal = getattr(s, "wall_metal", "pec")
    rough = max(0.0, float(getattr(s, "wall_rough_um", 0) or 0))
    out = {"metal": metal, "name": "Custom metal" if metal == "custom" else WALL_METALS[metal][0], "sigma": sig,
           "rough_um": rough, "f_ghz": f / 1e9, "rs_mohm": float(surface_impedance(f, sig, rough * 1e-6).real) * 1e3,
           "skin_um": float(skin_depth(f, sig)) * 1e6}
    if length is not None:
        a, b = s.a_mm * 1e-3, s.b_mm * 1e-3
        out["length_mm"] = length * 1e3
        out["empty_loss_db"] = float(8.685889638 * te10_wall_attenuation(f, a, b, sig, rough * 1e-6) * length)
    return out


def wall_text(w):
    """'Aluminium 6061 (sigma 2.5e+07 S/m): R_s 40.6 mOhm, skin depth 1.00 um at 10.30 GHz' (w from wall_info)."""
    rough = f", roughness {w['rough_um']:g} um rms" if w["rough_um"] else ""
    return (f"{w['name']} (sigma {w['sigma']:.3g} S/m{rough}): R_s {w['rs_mohm']:.1f} mOhm, skin depth "
            f"{w['skin_um']:.2f} um at {w['f_ghz']:.2f} GHz")


def check_walls(s):
    """Raise ValueError for wall-metal settings that cannot run (a poor conductor)."""
    wall_sigma(s)


def make_waveguide(mesh, eps, mu, s, terminate="port", sheets=None, pml=None, walls=None, symmetry=(False, False)):
    """The waveguide solver of the settings; sheets: resistive sheets (coatings) on internal faces.
    terminate="pml" with pml=(z0, d, alpha_max): a PML behind
    the sample instead of port 2. walls=(z_lo, z_hi): the walls there (and a one-port short) are
    the settings' metal (wall_impedance) instead of PEC; None keeps every wall PEC (calibrations, empty guide)."""
    mu = mu if mu is not None else 1.0
    zs = wall_impedance(s) if walls is not None else None
    return RectWaveguide(mesh, eps_r=eps, mu_r=mu, order=_order(s), port_modes=s.port_modes, terminate=terminate,
                         sheets=sheets, pml=pml, walls=(zs, walls) if zs is not None else None, symmetry=symmetry)


SYMMETRY_TOL = 0.02          # guide_symmetry: at most this fraction of a body's solid voxels may differ from their mirror image
TENSOR_TOL = 0.02            # ... and a homogenized tensor's off-diagonal terms at most this fraction of its diagonal


def guide_symmetry(stack, s):
    """((sx, sy), why): whether the sample as placed in the guide is mirror-symmetric about x = a/2 (sx) and y = b/2
    (sy), so that a half or quarter of the guide gives the whole guide's S (RectWaveguide symmetry). A homogenized
    part (a uniform slab) needs a tensor without the couplings the plane would flip; a lattice or an object needs a
    voxel grid equal to its mirror image (within SYMMETRY_TOL of its solid voxels) about a mirror plane that is the
    guide's centre line (a lattice: a cell centre or cell boundary on it, lattice_align "centre" makes it so; an
    object: centred). why: the first reason a plane fails, for the log."""
    A, B = s.a_mm * 1e-3, s.b_mm * 1e-3
    ok = [True, True]
    why = ["", ""]
    names = ("x = a/2", "y = b/2")

    def fail(ax, text):
        if ok[ax]:
            ok[ax], why[ax] = False, text
    for k, it in enumerate(stack.items):
        tag = f"part {k + 1}: " if len(stack.items) > 1 else ""
        if it.get("eff") is not None:                         # a homogenized lattice: a uniform layer across the guide
            # the cell solve leaves off-diagonal terms of ~3e-4 of the diagonal on a symmetric cell (numerical); a
            # coupling changes TE10's S only at second order (the field is E_y alone), so up to TENSOR_TOL is kept
            ts = [np.asarray(it["eff"][0], complex)] + ([np.asarray(it["eff"][1], complex)] if it["eff"][1] is not None else [])
            for T in ts:
                sc = float(np.abs(np.diag(T)).max()) or 1.0
                c = lambda i, j: max(abs(T[i, j]), abs(T[j, i]))          # noqa: E731
                if max(c(0, 1), c(0, 2)) > TENSOR_TOL * sc:
                    fail(0, f"{tag}its homogenized eps couples x to y or z ({max(c(0, 1), c(0, 2)) / sc:.1%})")
                if max(c(0, 1), c(1, 2)) > TENSOR_TOL * sc:
                    fail(1, f"{tag}its homogenized eps couples y to x or z ({max(c(0, 1), c(1, 2)) / sc:.1%})")
            continue
        for lat, _ in it["bodies"]:
            occ = lat.occ
            if not occ.any() or (occ.all() and not it["obj"]):       # empty, or a solid block: uniform across the guide
                continue
            for ax, L in ((0, A), (1, B)):
                if not ok[ax]:
                    continue
                if getattr(lat, "periodic", True) and not it["obj"]:
                    q = (L / 2 - lat.origin[ax]) / (lat.cell[ax] / 2)
                    if abs(q - round(q)) > 1e-6:
                        fail(ax, f"{tag}the lattice is not centred on {names[ax]} (lattice position: centred makes it so)")
                        continue
                elif abs(lat.origin[ax] + lat.cell[ax] / 2 - L / 2) > 1e-6 * L:
                    fail(ax, f"{tag}the object is not centred on {names[ax]}")
                    continue
                off = np.count_nonzero(occ != np.flip(occ, axis=ax)) / max(np.count_nonzero(occ), 1)
                if off > SYMMETRY_TOL:
                    fail(ax, f"{tag}the shape is not mirror-symmetric about {names[ax]} ({off:.1%} of its solid voxels differ)")
    return (ok[0], ok[1]), "; ".join(f"{names[ax]}: {why[ax]}" for ax in (0, 1) if not ok[ax])


def expected_copies(parts, s):
    """Before meshing: 4 when the run is sure to solve a quarter of the guide (guide_symmetry): every part is a
    homogeneous block, or a lattice under the conforming model (a uniform homogenized layer); else 1, also when
    it may still turn out symmetric (a sub-cell averaged lattice or an object: decided from its shape at the run)."""
    if getattr(s, "wg_symmetry", "auto") == "off" or unit_cell_guide(s)             or getattr(s, "excitation", "waveguide") == "floquet":
        return 1
    for p in parts:
        obj = p.get("placement", s.placement) == "object"
        if p.get("box_filled", False) and (not obj or p.get("fit", s.fit) == "fill"):
            continue
        if s.averaging == "conforming" and not obj:
            continue
        return 1
    return 2 if getattr(s, "wg_symmetry", "auto") in ("x", "y") else 4


def _symmetry_mode(sym, why, s):
    """The planes the settings allow: "auto" every plane the sample is symmetric about, "x" only x = a/2 (half the
    guide, PMC wall), "y" only y = b/2 (half, PEC wall), "quarter" both (when the sample allows)."""
    mode = getattr(s, "wg_symmetry", "auto")
    if mode == "x" and sym[1]:
        return (sym[0], False), (why + "; " if why else "") + "y = b/2: not used (half guide x <= a/2 chosen)"
    if mode == "y" and sym[0]:
        return (False, sym[1]), (why + "; " if why else "") + "x = a/2: not used (half guide y <= b/2 chosen)"
    return sym, why


def symmetry_text(sym):
    return {(True, True): "a quarter of the guide (x <= a/2, y <= b/2)", (True, False): "half the guide (x <= a/2)",
            (False, True): "half the guide (y <= b/2)"}.get(tuple(sym), "the whole guide")


def coating_text(m, f):
    """'R_s ...' or 'film sigma ..., t ... (Z_s ... at f)' of a coated material."""
    if m.coating_sigma > 0 and m.coating_um > 0:
        z = complex(m.coating_rs(f))
        return (f"film sigma {m.coating_sigma:g} S/m, {m.coating_um:g} um thick (Z_s {z.real:.4g} {'+' if z.imag >= 0 else '-'} "
                f"j{abs(z.imag):.3g} ohm/sq at {f / 1e9:.2f} GHz)")
    return f"{m.coating_ohm:g} ohm/sq"


def coating_sheets(stack, mesh, labels):
    """[(faces, R_s)] on the conforming mesh: the faces between elements of a coated material and any other."""
    if labels is None:
        return []
    from .cellhom import interface_faces
    out = []
    for k, m in enumerate(stack.materials):
        if m.coated:
            faces = interface_faces(mesh.tets, labels, k)
            if len(faces):
                out.append((faces, m.coating_rs))                  # f -> sheet impedance (complex ohm per square)
    return out


FILL_FRACTION = 0.97          # an object covering this much of the opening counts as a full-width sample
VOXEL_BUDGET = 40e6           # voxels for a whole object (memory: ~25 bytes each while smoothing)


def box_filled(part):
    """True when the part is one solid body filling its own bounding box (a block or slab):
    the mesh then follows all its faces, so no elements are needed to resolve its shape."""
    if len(part.bodies) != 1 or part.bodies[0][0] is None:
        return False
    t = np.asarray(part.bodies[0][0], float)
    lo, hi = t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0)
    vol = abs(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6
    return bool(vol >= 0.999 * np.prod(hi - lo))


def cell_slab_h(s, thickness_mm, n_eff):
    """Element size (mm) of a homogenized lattice slab: the wavelength in the effective medium."""
    lam = C0 / (s.f_max_ghz * 1e9) / max(float(n_eff), 1.0) * 1e3
    epc = s.elements_per_cell
    h = lam / (PPW[_order(s)] * epc / 6)
    return min(h, thickness_mm * 1.5 / epc) if _order(s) == 1 else min(h, thickness_mm)


MIN_PER_WALL = 3.0           # elements across the thinnest wall wherever walls are meshed (conforming cell, objects)
# Sub-cell averaged lattices: the element size also resolves the wavelength in the densest material of the cell,
# so the longest edges (about 2 x the target in gmsh meshes) stay below lambda / RESOLUTION_PER_LAMBDA
# at Medium. Coarse and fitted meshes scale with elements_per_cell like everything else.
PPW_LATTICE = {1: 22.0, 2: 11.0, 3: 7.5, 4: 6.5}


def lattice_h(cell_mm, s, part=None):
    """Element size (mm) of a sub-cell averaged periodic part: the cell over elements_per_cell, and at most the
    wavelength (at f_max) in the part's densest material over PPW_LATTICE x elements_per_cell / 6."""
    cell = np.asarray(cell_mm, float)
    h = cell.min() / s.elements_per_cell
    if getattr(s, "averaging", "") != "conforming":
        n_max = _wave_index(part.materials, s.f_max_ghz * 1e9) if part else np.sqrt(abs(s.eps_solid))
        lam = C0 / (s.f_max_ghz * 1e9) / n_max * 1e3
        cap = lam / (PPW_LATTICE[_order(s)] * s.elements_per_cell / 6)
        if cap < h:
            h = cap
    return float(h)


def sample_layout(cell_mm, settings, part=None, filled=None, n_eff=None):
    """Where a shape goes in the guide (all lengths in mm).

    Placement, fit, cells and materials come from `part` when given, else from the
    (single-material) settings. `filled` (default: box_filled(part)) relaxes the shape
    resolution limit for orders >= 2. Returns dict: thickness, h (sample element size),
    scale (x, y), offset (x, y), size (placed x, y, z), cover (fraction of a, b covered),
    fills (bool), error (str or None).
    """
    s = settings
    placement = part.placement if part else s.placement
    fit = part.fit if part else s.fit
    cells = part.cells_thick if part else s.cells_thick
    n_max = _wave_index(part.materials, s.f_max_ghz * 1e9) if part else np.sqrt(abs(s.eps_solid))
    cell = np.asarray(cell_mm, float)
    a, b = s.a_mm, s.b_mm
    if placement != "object":
        h = lattice_h(cell, s, part)
        if getattr(s, "averaging", "") == "conforming":       # a homogeneous slab after homogenization
            h = cell_slab_h(s, cells * cell[2], n_eff if n_eff else n_max)
        gx, gy = (float(v) for v in getattr(s, "side_gap_mm", (0.0, 0.0)))
        error = None
        if 2 * gx >= a or 2 * gy >= b or gx < 0 or gy < 0:
            error = f"side gaps {gx} x {gy} mm do not leave a sample in the {a} x {b} mm opening"
        cover = (max(a - 2 * gx, 0.0) / a, max(b - 2 * gy, 0.0) / b)
        return {"thickness": cells * cell[2], "h": h, "scale": (1.0, 1.0), "offset": (gx, gy),
                "size": (a - 2 * gx, b - 2 * gy, cells * cell[2]), "cover": cover,
                "fills": True, "error": error}              # side gaps: still the slab a measurement treats
    scale = (a / cell[0], b / cell[1]) if fit == "fill" else (1.0, 1.0)
    size = np.array([cell[0] * scale[0], cell[1] * scale[1], cell[2]])
    error = None
    if fit != "fill" and (size[0] > a * (1 + 1e-6) or size[1] > b * (1 + 1e-6)):
        error = (f"the object ({size[0]:.3f} x {size[1]:.3f} mm across the guide) does not fit the "
                 f"{a} x {b} mm opening; rotate it, choose 'Stretch to fill', or use a bigger waveguide")
    offset = ((a - size[0]) / 2, (b - size[1]) / 2)
    cover = (min(size[0] / a, 1.0), min(size[1] / b, 1.0))
    # element size: resolve the wavelength in the densest material and the object itself
    lam = C0 / (s.f_max_ghz * 1e9) / n_max * 1e3
    epc = s.elements_per_cell
    h = lam / (PPW[_order(s)] * epc / 6)
    if filled is None:
        filled = box_filled(part) if part else False
    if getattr(s, "averaging", "") == "conforming":   # the cut mesh follows the shape, refined near it
        filled = True
    if _order(s) == 1 or not filled:          # resolve the object's shape (voxel-averaged)
        h = min(h, size.min() * 1.5 / epc)
    else:                                     # a conforming block: wavelength and thickness only
        h = min(h, size[2])
    return {"thickness": float(size[2]), "h": float(h), "scale": scale, "offset": offset, "size": tuple(size),
            "cover": cover, "fills": bool(min(cover) >= FILL_FRACTION), "error": error}


def estimate(cell_mm, settings):
    """Rough unknown count and run time of a single-material study (see estimate_stack)."""
    return estimate_stack([{"cell_mm": cell_mm}], settings)


def estimate_stack(parts, settings):
    """Rough unknown count and run time before meshing (calibrated on WR-90 gyroid runs).

    `parts`: list of dicts with cell_mm and optionally placement, fit, cells_thick,
    air_before_mm, materials ([{"eps": .., "mu": ..}]); missing keys come from settings.
    """
    s = resolved(settings)
    if getattr(s, "adaptive", False) and not getattr(s, "convergence", False) and mesher(s) == "gmsh":
        return _estimate_adaptive(parts, s)               # (structured meshes skip adaptive refinement)
    if getattr(s, "convergence", False):                 # Coarse + Medium + Fine (convergence.py)
        from dataclasses import replace as _replace
        levels = [estimate_stack(parts, _replace(s, elements_per_cell=lv, convergence=False,
                                                 h_air_mm=s.h_air_mm * air_scale_for_level(s, lv)))
                  for lv in (4, 6, 8)]
        out = dict(levels[-1])
        out["seconds"] = float(sum(e["seconds"] for e in levels))
        out["levels"] = [{"unknowns": e["unknowns"], "seconds": e["seconds"]} for e in levels]
        return out
    lays, spacer = [], 0.0
    for k, p in enumerate(parts):
        mats = [Material.from_dict(m) for m in p.get("materials", [])] or [Material("solid", s.eps_solid)]
        part = Part(bodies=[(None, m) for m in mats], placement=p.get("placement", s.placement),
                    fit=p.get("fit", s.fit), cells_thick=int(p.get("cells_thick", s.cells_thick)))
        n_eff = None
        if s.averaging == "conforming" and part.placement != "object":
            f = float(p.get("solid_fraction", 0.3))
            body, fill = mats[0], (mats[1] if len(mats) > 1 else AIR)
            n_eff = np.sqrt(abs((f * complex(body.eps) + (1 - f) * complex(fill.eps))
                                * (f * complex(body.mu) + (1 - f) * complex(fill.mu))))
        lays.append(sample_layout(p["cell_mm"], s, part, filled=bool(p.get("box_filled", False)), n_eff=n_eff))
        if k:
            spacer += float(p.get("air_before_mm", 0.0))
    h = min(l["h"] for l in lays)
    a, b = s.a_mm, s.b_mm
    o = _order(s)
    kind = mesher(s)
    axes = []
    for p, l in zip(parts, lays):
        mats = [Material.from_dict(m) for m in p.get("materials", [])] or [Material("solid", s.eps_solid)]
        part = Part(bodies=[(None, m) for m in mats], placement=p.get("placement", s.placement), fit=p.get("fit", s.fit),
                    cells_thick=int(p.get("cells_thick", s.cells_thick)))
        axes.append(tuple(h_air_mesh(s, ax) * 1e3 if v is None else v
                          for ax, v in enumerate(axis_h_mm(p["cell_mm"], l, part, s, solid=bool(p.get("box_filled", False))))))

    def structured_unknowns(ls, air_len):
        ha, hza = h_air_mesh(s, 0) * 1e3, h_air_mesh(s, 2) * 1e3
        ids = [next(k for k, l2 in enumerate(lays) if l2 is l) for l in ls]
        nx = ny = 0.0
        for k in ids:                                   # the finest part sets the grid lines across its width
            cx, cy = (min(c, 1.0) for c in lays[k]["cover"])
            nx = max(nx, a * cx / min(axes[k][0], ha) + a * (1 - cx) / ha)
            ny = max(ny, b * cy / min(axes[k][1], ha) + b * (1 - cy) / ha)
        nz = sum(np.ceil(lays[k]["thickness"] / axes[k][2]) for k in ids) + air_len / hza
        per_cell = STRUCTURED_DOFS[kind] * (DOF_FACTOR[o] if kind == "voxel" else 1.0)
        return per_cell * np.ceil(nx) * np.ceil(ny) * nz

    def unknowns_of(ls, air_len):
        if kind != "gmsh":
            return structured_unknowns(ls, air_len)
        # fitted to WR-90 gyroid runs: 53k / 133k / 286k unknowns at 4 / 6 / 8 elements per cell,
        # times the unknowns per tet of the element order
        n = sum(5.0 * a * b * l["thickness"] / l["h"]**3 + 10.7 * (2 * a * b + 2 * (a + b) * l["thickness"]) / l["h"]**2
                for l in ls)
        return DOF_FACTOR[o] * (n + 3.0 * a * b * air_len / (h_air(s) * 1e3)**3)

    per = lambda n: 2.8 * COST_FACTOR[o] * MESHER_COST[kind] * (n / 133e3) ** 1.5   # s per frequency, two excitations
    # solves per sweep: a fast sweep needs ~10-15 whatever n_freq; field maps add up to one
    nfs = (min(s.n_freq, 14) if getattr(s, "fast_sweep", False) else s.n_freq) + (1 if getattr(s, "field_maps", True) else 0)
    one = getattr(s, "ports", 2) == 1
    unknowns = unknowns_of(lays, (1 if one else 2) * s.gap_mm + spacer + (pml_plan(s)[0] * 1e3 if uses_pml(s) else 0.0))
    # gmsh grades the size across an interface between touching parts: about one coarse
    # element's depth of the coarser part is meshed at the finer size (fitted to a stack run)
    for k in range(1, len(lays) if kind == "gmsh" else 1):
        if not float(parts[k].get("air_before_mm", 0.0)):
            hf, hc = sorted((lays[k - 1]["h"], lays[k]["h"]))
            if hc > 1.2 * hf:
                unknowns += DOF_FACTOR[o] * 5.0 * a * b * hc / hf**3
    fills = all(l["fills"] for l in lays)
    n_check = min(14, check_frequencies(s).size) if s.check_metal_backed and fills and not one else 0
    total = (nfs + 0.55 * n_check) * per(unknowns) + 12
    if s.averaging == "conforming":
        # one conforming cell solve per periodic part
        total += 25.0 * sum(1 for p in parts if p.get("placement", s.placement) != "object")
        # objects are cut along their surface, with elements of half the size in a band around it
        # (band ~ 4 interface sizes thick, x3.2 for gmsh grading; fitted to block and sphere runs)
        extra = 0.0
        for l, p in zip(lays, parts):
            if p.get("placement", s.placement) == "object" and p.get("surface_mm2") and kind == "gmsh":
                sx, sy = (l["size"][0] / p["cell_mm"][0], l["size"][1] / p["cell_mm"][1])
                area = p["surface_mm2"] * max(sx, sy)
                hi = l["h"] / 2
                extra += 3.2 * DOF_FACTOR[o] * 1.2 * (area * 4 * hi) / (hi**3 / 6.5)
        if extra:
            unknowns += extra
            total += (nfs + 0.55 * n_check) * (per(unknowns) - per(unknowns - extra))
    if fills and len(lays) > 1 and not one:              # each layer homogenized on its own
        total += sum(nfs * per(unknowns_of([l], 2 * s.gap_mm)) + 6 for l in lays)
    copies = expected_copies(parts, s)                   # a run certain to be cut by the symmetry planes
    if copies > 1:
        total -= (nfs + 0.55 * n_check) * (per(unknowns) - per(unknowns / copies))
        unknowns /= copies
    memory_gb = memory_gb_for(unknowns, o, kind)
    errors = [f"part {k + 1}: {l['error']}" if len(lays) > 1 else l["error"] for k, l in enumerate(lays) if l["error"]]
    return {"unknowns": int(unknowns), "seconds": float(total), "memory_gb": float(memory_gb), "mesher": kind,
            "grid_mm": [[float(v) for v in ax] for ax in axes] if kind != "gmsh" else None,
            "h_mm": float(h), "gap_mm": float(s.gap_mm), "gap_required_mm": required_gap_mm(s), "thickness_mm": float(sum(l["thickness"] for l in lays) + spacer),
            "fills": fills, "cover": lays[0]["cover"] if len(lays) == 1 else [min(l["cover"][i] for l in lays) for i in (0, 1)],
            "symmetry_copies": copies,
            "placed_mm": [float(v) for v in lays[0]["size"]], "error": "; ".join(errors) or None,
            "parts": [{"thickness_mm": float(l["thickness"]), "h_mm": float(l["h"]), "fills": l["fills"],
                       "cover": [float(c) for c in l["cover"]], "placed_mm": [float(v) for v in l["size"]],
                       "error": l["error"]} for l in lays]}


ADAPT_GROWTH = 1.5             # typical growth of the unknowns per adaptive pass (30 % of the elements, edge x 0.7)
ADAPT_PASSES = 5               # passes assumed in the estimate (the loop usually converges within 3 to 6)


def _estimate_adaptive(parts, s):
    """estimate_stack for an adaptive run: the passes start from a mesh ADAPT_START times coarser and grow by
    ADAPT_GROWTH per pass, up to about the chosen density (which the loop is not expected to exceed by much);
    the final sweep runs on the last mesh. A guess: where the error is decides how far it really goes."""
    from dataclasses import replace as _replace
    from .adaptive import solution_freqs
    plain = estimate_stack(parts, _replace(s, adaptive=False))
    o = _order(s)
    n0 = float(plain["unknowns"]) / ADAPT_START**3        # every element size x ADAPT_START: 1/8 of the elements (measured 7.8)
    passes = min(max(2, int(s.adaptive_max_passes)), ADAPT_PASSES)
    per = lambda n: 2.8 * COST_FACTOR[o] * (n / 133e3) ** 1.5            # s per frequency, two excitations
    n_final = min(float(plain["unknowns"]), n0 * ADAPT_GROWTH ** (passes - 1))
    passes_s = sum(len(solution_freqs(s)) * per(min(plain["unknowns"], n0 * ADAPT_GROWTH ** k)) + 3 for k in range(passes))
    out = dict(plain)
    out["unknowns"] = int(n_final)
    out["memory_gb"] = float(memory_gb_for(n_final, o))
    out["seconds"] = float(plain["seconds"] * (n_final / max(plain["unknowns"], 1.0)) ** 1.5 + passes_s)
    out["adaptive"] = {"start_unknowns": int(n0), "passes": passes, "plain_unknowns": int(plain["unknowns"])}
    return out


def check_frequencies(settings):
    """Output frequencies (Hz) of the full-wave metal-backed check (0 = the run's own frequencies). The check is
    solved adaptively (fastsweep: about 10-15 FEM solves), so a dense grid costs little and resolves its
    absorption peak (at least 10 points across the -10 dB band)."""
    n = settings.check_points
    if n <= 0:
        return settings.freqs
    return np.linspace(settings.f_min_ghz, settings.f_max_ghz, max(n, 2)) * 1e9


def _cap(text):
    return text[:1].upper() + text[1:]


class _Stack:
    """The parts voxelized and placed along z from z_start; material labels and interface normals."""

    def __init__(self, parts, s, z_start, say=lambda m: None, note=lambda m: None):
        """note(msg): the status line while a long step runs (the cell homogenization can take minutes)."""
        self.materials, self._index = [AIR], {AIR.key: 0}
        self.items = []
        self.s = s
        self.say = say
        a, b = s.a_mm * 1e-3, s.b_mm * 1e-3
        z = z_start
        for k, part in enumerate(parts):
            tag = f"Part {k + 1}{f' ({part.name})' if part.name else ''}: " if len(parts) > 1 else ""
            lo, hi = part.bounds()
            cell = hi - lo
            lay = sample_layout(cell * 1e3, s, part)
            if lay["error"]:
                raise ValueError(tag + lay["error"])
            obj = part.placement == "object"
            if obj:
                t, h = lay["thickness"] * 1e-3, lay["h"] * 1e-3
            else:
                # in metres exactly as before: gmsh meshes change with the last bits of h
                t, h = part.cells_thick * cell[2], lattice_h(cell * 1e3, s, part) * 1e-3
            if k:
                z += part.air_before_mm * 1e-3
            z0, z1 = z, z + t
            # Sample points are weighted sums of node coordinates, so points on the sample faces can
            # round to z0 - 1e-18; without a tolerance they count as air and the faces look porous.
            tol = 1e-6 * t
            bodies, infos, placed = [], [], []
            if obj:
                lo_o = np.array([lay["offset"][0] * 1e-3, lay["offset"][1] * 1e-3, z0])
                hi_o = lo_o + np.array(lay["size"]) * 1e-3
                scale = np.array([lay["scale"][0], lay["scale"][1], 1.0])
                voxel = max(h / 12, (np.prod(hi_o - lo_o) * len(part.bodies) / VOXEL_BUDGET) ** (1 / 3))
                region = (lambda lo_o, hi_o, tol: lambda p: np.all((p >= lo_o - tol) & (p <= hi_o + tol), axis=-1))(lo_o, hi_o, tol)
                for tri, mat in part.bodies:
                    tri = (np.asarray(tri, float) - lo) * scale + lo_o
                    placed.append(tri)
                    lat, info = lattice_from_triangles(tri, origin=lo_o, periodic=False, voxel=voxel, box=(lo_o, hi_o))
                    lat.region = region
                    bodies.append((lat, self._material(mat)))
                    infos.append(info)
                size = hi_o - lo_o
                how = " (stretched to fill the opening)" if part.fit == "fill" else ", centred"
                say(_cap(f"{tag}object {size[0] * 1e3:.3f} x {size[1] * 1e3:.3f} x {size[2] * 1e3:.3f} mm{how}, "
                    f"{sum(i['triangles'] for i in infos)} triangles, voxel grid {' x '.join(map(str, infos[0]['grid']))} "
                    f"({voxel * 1e6:.0f} um)"))
                say(_cap(f"{tag}covers {lay['cover'][0]:.1%} x {lay['cover'][1]:.1%} of the {s.a_mm} x {s.b_mm} mm opening"))
            else:
                gx, gy = (float(v) * 1e-3 for v in getattr(s, "side_gap_mm", (0.0, 0.0)))
                if gx or gy:                         # a sample narrower than the guide: air at the side walls
                    region = (lambda z0, z1, tol, gx, gy: lambda p: (p[..., 2] >= z0 - tol) & (p[..., 2] <= z1 + tol)
                              & (p[..., 0] >= gx - tol) & (p[..., 0] <= a - gx + tol)
                              & (p[..., 1] >= gy - tol) & (p[..., 1] <= b - gy + tol))(z0, z1, tol, gx, gy)
                else:
                    region = (lambda z0, z1, tol: lambda p: (p[..., 2] >= z0 - tol) & (p[..., 2] <= z1 + tol))(z0, z1, tol)
                ox = oy = 0.0
                if getattr(s, "lattice_align", "wall") == "centre":    # a cell centred in the guide
                    ox, oy = (a / 2 - cell[0] / 2) % cell[0], (b / 2 - cell[1] / 2) % cell[1]
                for tri, mat in part.bodies:
                    lat, info = lattice_from_triangles(np.asarray(tri, float), s.voxels_per_cell, origin=(ox, oy, z0),
                                                       box=(lo, hi))
                    lat.region = region
                    bodies.append((lat, self._material(mat)))
                    infos.append(info)
                say(_cap(f"{tag}unit cell {cell[0] * 1e3:.3f} x {cell[1] * 1e3:.3f} x {cell[2] * 1e3:.3f} mm, "
                    f"{sum(i['triangles'] for i in infos)} triangles, solid {sum(i['surface_fraction'] for i in infos):.1%}"))
                say(_cap(f"{tag}{'sample' if not tag else 'layer'} {s.a_mm} x {s.b_mm} x {t * 1e3:.3f} mm = "
                    f"{a / cell[0]:.2f} x {b / cell[1]:.2f} x {part.cells_thick} cells"))
            for (lat, _), info, (_, mat) in zip(bodies, infos, part.bodies):
                if not info["watertight"]:
                    say(f"Warning: {tag}the {mat.name} body is not watertight; voxelized with a 3-axis majority vote "
                        f"(solid {info['voxel_fraction']:.1%} of its voxel grid). Check the solid fraction.")
                if info["voxel_fraction"] == 0 and len(part.bodies) > 1:
                    say(f"Warning: {tag}the {mat.name} body has no inside at this voxel size (too thin, or an "
                        "open sheet); it is left out")
            if all(i["voxel_fraction"] == 0 for i in infos):
                raise ValueError(f"{tag}the shape has no inside (an open sheet or a surface with no volume); "
                                 "export it as a closed solid")
            coated = [m.name for _, m in part.bodies if m.coated]
            if coated and (s.averaging != "conforming" or getattr(s, "excitation", "waveguide") == "floquet"):
                raise ValueError(f"{tag}the conductive coating on {', '.join(coated)} needs the conforming material model "
                                 "of a whole sample in the guide (an impedance sheet on the real surface); sub-cell "
                                 "averaging and the unit-cell model cannot represent a sheet")
            fill = self._material(part.fill)
            eff = eff_fn = cell_mesh = None
            if s.averaging == "conforming" and not obj:
                e_eps, e_mu, eff_fn, cell_mesh = self._homogenize(part, bodies, cell, s, tag, say, note)
                eff = [e_eps, e_mu]
                n_eff = np.sqrt(abs(np.trace(eff[0]) / 3 * (np.trace(eff[1]) / 3 if eff[1] is not None else 1)))
                h = cell_slab_h(s, t * 1e3, n_eff) * 1e-3
            box = (lo_o, hi_o) if obj else None
            self.items.append({"part": part, "lay": lay, "z0": z0, "z1": z1, "t": t, "h": h, "cell": cell,
                               "origin": (0.0, 0.0) if obj else (float(ox), float(oy)),
                               "region": region, "bodies": bodies, "infos": infos, "fill": fill, "obj": obj,
                               "eff": eff, "eff_fn": eff_fn, "box": box, "tris": placed, "cell_mesh": cell_mesh})
            z = z1
        self.z_end = z
        self.h = min(it["h"] for it in self.items)
        hs = [it["h"] for it in self.items]
        self.h_sample = hs[0] if len(hs) == 1 else hs        # gmsh: one size per part box

    @staticmethod
    def _homogenize(part, bodies, cell, s, tag, say, note=lambda m: None):
        """(eps_eff, mu_eff) tensors of a periodic part from a conforming unit-cell mesh."""
        from .cellhom import homogenize_part
        from .conform import wall_thickness
        per = max(MIN_PER_WALL, {4: 3.0, 6: 5.0, 8: 7.0}.get(s.elements_per_cell, s.elements_per_cell * 5 / 6))
        # walls of the real bodies (empty or air bodies, e.g. markers that set the cell, do not count)
        walls = [w for (lat, _), (_, m) in zip(bodies, part.bodies)
                 if lat.occ.any() and m.key != AIR.key and (w := wall_thickness(lat)) > 0]
        h = min(min(walls) / per if walls else cell.min() / 20, cell.min() / 20)
        h = max(h, cell.min() / 120)                      # keep one cell solvable (~10M tets at most)
        # coarsest allowed: MIN_PER_WALL elements across the thinnest wall (the verification rule; eps was
        # already converged to 0.03 % at 1.75 in the design-law mesh study), and never coarser than cell / 20
        h_max = min(min(walls) / MIN_PER_WALL if walls else cell.min() / 20, cell.min() / 20)
        coats = [m.coating_rs if m.coated else 0.0 for _, m in part.bodies]
        # a coating's sheet admittance goes as 1 / f: the homogenized eps is then dispersive by itself
        disp = any(m.dispersive for m in part.materials) or any(coats)
        fk = dispersion_freqs(s) if disp else []
        sets = [([m.eps_at(f) for _, m in part.bodies], [m.mu_at(f) for _, m in part.bodies],
                 (part.fill.eps_at(f), part.fill.mu_at(f)), f) for f in fk]
        f_mid = 0.5 * (s.f_min_ghz + s.f_max_ghz) * 1e9
        while True:
            note(f"{tag}Cell homogenization: meshing the unit cell (h = {h * 1e6:.0f} um)")
            try:
                eps_eff, mu_eff, info = homogenize_part(
                    [(lat, part.bodies[k][1].eps, part.bodies[k][1].mu) for k, (lat, _) in enumerate(bodies)],
                    cell, h, fill=(part.fill.eps, part.fill.mu), extra_sets=sets, coatings=coats, f=f_mid,
                    note=lambda m: note(f"{tag}Cell homogenization: {m}"))
                break
            except FactorTooLarge as exc:                 # does not fit the free memory: coarser cell mesh
                if h >= h_max * 0.999:
                    raise ProblemTooLarge(f"Too large for this PC: the unit-cell homogenization {exc}, even at "
                                          f"{min(walls) / h if walls else 0:.1f} elements across the thinnest wall. "
                                          "Close other programs to free memory, or use the sub-cell averaging "
                                          "material model.") from None
                # memory ~ unknowns^1.4 ~ h^-4.2: jump to the size that fits 80 % of the free memory
                fit = (exc.need_gb / (0.8 * exc.avail_gb)) ** (1 / 4.2) if exc.need_gb and exc.avail_gb else 1.3
                h_new = min(h * max(fit, 1.15), h_max)
                say(f"{tag}cell mesh at h = {h * 1e6:.0f} um: {exc}; coarsening to h = {h_new * 1e6:.0f} um "
                    f"({min(walls) / h_new if walls else 0:.1f} elements across the thinnest wall)")
                h = h_new
        d = np.diag(eps_eff)
        say(_cap(f"{tag}cell homogenization on a conforming mesh ({info['tets']} tets, h = {h * 1e6:.0f} um, "
                 f"walls {(min(walls) if walls else 0) * 1e3:.3f} mm): eps_eff = {d[0]:.4f} / {d[1]:.4f} / {d[2]:.4f} (x / y / z)"
                 + (f", mu_eff = {np.diag(mu_eff)[0]:.4f}" if mu_eff is not None else "")))
        if disp:
            fn = _tensor_interpolant(fk, [e for e, _ in info["sets"]])
            fn_mu = _tensor_interpolant(fk, [m for _, m in info["sets"]]) if any(m is not None for _, m in info["sets"]) else None
            ends = [np.diag(e)[1] for e, _ in (info["sets"][0], info["sets"][-1])]
            if any(coats):
                say(_cap(f"{tag}conductive coating: " + ", ".join(f"{m.name} {coating_text(m, f_mid)}" for _, m in part.bodies
                                                                   if m.coated)
                         + f" on {info['coated_faces']} surface triangles of the cell mesh"))
            say(_cap(f"{tag}dispersive materials: the cell solved at {len(fk)} frequencies, eps_eff (y) "
                     f"{ends[0]:.4f} at {fk[0] / 1e9:.2f} GHz to {ends[1]:.4f} at {fk[-1] / 1e9:.2f} GHz"))
            return eps_eff, mu_eff, (fn, fn_mu), {"h": h, "wall": min(walls) if walls else 0.0}
        return eps_eff, mu_eff, None, {"h": h, "wall": min(walls) if walls else 0.0}

    def _material(self, m):
        if m.key not in self._index:
            check_passive(m, self.s.freqs)
            self._index[m.key] = len(self.materials)
            self.materials.append(m)
        return self._index[m.key]

    @property
    def eps_table(self):
        return np.array([complex(m.eps) for m in self.materials])

    @property
    def mu_table(self):
        return np.array([complex(m.mu) for m in self.materials])

    def eps_table_at(self, f):
        return np.array([complex(m.eps_at(f)) for m in self.materials])

    def mu_table_at(self, f):
        return np.array([complex(m.mu_at(f)) for m in self.materials])

    @property
    def magnetic(self):
        return bool(np.any(self.mu_table != 1)) or any(m.models.get("mu") for m in self.materials)

    @property
    def dispersive(self):
        # a homogenized part with a frequency-dependent tensor (dispersive or coated bodies: a coating's sheet
        # admittance goes as 1 / f) needs the per-frequency assembly too
        return any(m.dispersive for m in self.materials) or any(it.get("eff_fn") for it in self.items)

    def _owners(self, p):
        """Index of the part each tet belongs to, from the sample points (tets, points, 3).

        The mesh follows the part boxes, so a tet lies in one part; all its points (also
        those on a face shared with the next part) must take that part's materials.
        Tets outside every part get -1.
        """
        zc = p[..., 2].mean(axis=1)
        owner = np.full(len(zc), -1)
        for k, it in enumerate(self.items):
            owner[(zc > it["z0"]) & (zc < it["z1"])] = k
        return owner

    def labels(self, p):
        out = np.zeros(p.shape[:-1], dtype=np.int64)
        owner = self._owners(p) if len(self.items) > 1 else np.zeros(len(p), int)
        for k, it in enumerate(self.items):
            rows = owner == k
            if not rows.any():
                continue
            q, lab = p[rows], out[rows]
            if it["fill"]:
                lab[it["region"](q)] = it["fill"]
            for lat, idx in it["bodies"]:
                lab[lat(q)] = idx
            out[rows] = lab
        return out

    def _object_phis(self):
        """[(phi_fn, label, h_int, item)] of the object bodies (their own signed distance:
        outside the voxel grid it is positive, so no clipping box is needed)."""
        from .conform import sdf_lattice, wall_thickness
        if getattr(self, "_phis", None) is None:
            self._phis = []
            per = max(MIN_PER_WALL, {4: 3.0, 6: 5.0, 8: 7.0}.get(self.s.elements_per_cell, self.s.elements_per_cell * 5 / 6))
            for it in self.items:
                if not it["obj"]:
                    continue
                for lat, idx in it["bodies"]:
                    # near the surface: half the bulk size, and fine enough for thin walls
                    h_int = min(it["h"] / 2, max(wall_thickness(lat) / per, 1e-5))
                    self._phis.append((sdf_lattice(lat), idx, h_int, it))
        return self._phis

    def size_fn(self):
        """Element size cap near the object surfaces (for gmsh), or None."""
        phis = self._object_phis()
        if not phis:
            return None

        # the bodies' distance functions are exact only on their voxel grid (outside it they return a small
        # positive value, not the distance), so the true distance to the object's box decides first; without
        # this the whole air line was meshed at the interface size (2.2 M instead of 0.3 M tets with 51.5 mm gaps)
        boxes = [(np.asarray(it["box"][0], float), np.asarray(it["box"][1], float)) if it.get("box") is not None else None
                 for _, _, _, it in phis]

        def fn(x, y, z):
            p = np.array([[x, y, z]])
            h = 1e9
            for (phi, _, h_int, _), box in zip(phis, boxes):
                if box is not None and np.linalg.norm(np.maximum(np.maximum(box[0] - p[0], p[0] - box[1]), 0.0)) >= 2 * h_int:
                    continue
                if abs(float(phi(p)[0])) < 2 * h_int:
                    h = min(h, h_int)
            return h
        return fn

    def curving(self):
        """True when the cut objects get curved (second-order) interface elements."""
        s = self.s
        return bool(getattr(s, "curved", False)) and _order(s) >= 2

    def conform(self, mesh, in_sample):
        """Cut the mesh along every object body (and, see curving(), lift the cut surface onto the
        bodies' triangles with curved elements). Returns (mesh, in_sample, labels)."""
        from .conform import cut_mesh
        from .curving import CURVED_SNAP, Surface, curve_interfaces
        from .mesh import TetMesh
        nodes, tets = mesh.nodes, mesh.tets
        c = mesh.centroids
        labels = np.zeros(len(tets), int)
        for it in self.items:
            if it["obj"] and it["fill"]:
                lo, hi = it["box"]
                labels[in_sample & np.all((c > lo) & (c < hi), axis=1)] = it["fill"]
        curve = self.curving()
        for phi, idx, _, _ in self._object_phis():
            nodes, tets, parent, inside = cut_mesh(nodes, tets, phi(nodes), phi_fn=phi,
                                                   **({"snap": CURVED_SNAP} if curve else {}))
            labels = np.where(inside, idx, labels[parent])
            in_sample = in_sample[parent]
        if len(tets) != len(mesh.tets) or curve:
            mesh = TetMesh(nodes, tets)
        if curve:
            surfaces = {}
            for it in self.items:
                if it["obj"]:
                    for (_, idx), tri in zip(it["bodies"], it["tris"]):
                        surfaces[idx] = np.concatenate([surfaces[idx], tri]) if idx in surfaces else tri
            st = curve_interfaces(mesh, labels, {k: Surface(v) for k, v in surfaces.items()})
            if st:
                self.say(f"Curved elements: the cut surface lifted onto the object's triangles: {st['vertices_moved']} "
                         f"vertices moved (mean {st['vertex_move_mean_um']:.1f} um), {st['curved_edges']} interface edges "
                         f"curved (bulge up to {st['bulge_max_um']:.0f} um), {st['curved_tets']} second-order tets"
                         + (f"; {st['limited']} moves reduced to keep elements valid" if st["limited"] else ""))
        return mesh, in_sample, labels

    def normals(self):
        """Gradient field across the interfaces: each body's smoothed-indicator gradient
        (smoothed over a quarter of its part's element size), weighted by its contrast
        with the part's fill."""
        eps, mu = self.eps_table, self.mu_table
        terms = []
        for k, it in enumerate(self.items):
            for lat, idx in it["bodies"]:
                w = abs(eps[idx] - eps[it["fill"]]) + abs(mu[idx] - mu[it["fill"]])
                if w > 0:
                    terms.append((lat.surface_normals(it["h"] / 4), w, k))

        def gradient(p):
            g = np.zeros(p.shape)
            owner = self._owners(p) if len(self.items) > 1 else np.zeros(len(p), int)
            for fn, w, k in terms:
                rows = owner == k
                if rows.any():
                    g[rows] += w * fn(p[rows])
            return g
        return gradient

    def boxes(self, a, b):
        """gmsh part boxes in the meshed region x in [0, a], y in [0, b] (the whole guide, or its symmetric half /
        quarter: side gaps are those of the whole guide)."""
        gx, gy = (float(v) * 1e-3 for v in getattr(self.s, "side_gap_mm", (0.0, 0.0)))
        A, B = self.s.a_mm * 1e-3, self.s.b_mm * 1e-3

        def box(occ, it):
            if it["obj"] or not (gx or gy):
                return occ.addBox(0, 0, it["z0"], a, b, it["t"])
            return occ.addBox(gx, gy, it["z0"], min(A - gx, a) - gx, min(B - gy, b) - gy, it["t"])
        return lambda occ: [(3, box(occ, it)) for it in self.items]


def axis_h_mm(cell_mm, lay, part, s, n_eff=None, solid=None):
    """Element sizes (hx, hy, hz) in mm of a part on a structured mesh: the rules of lattice_h, cell_slab_h and
    sample_layout applied along each axis on its own, wavelength terms scaled by STRUCTURED_H. None across the
    guide (hx, hy) for a homogeneous layer filling the opening (a homogenized lattice, or a solid block): only the
    guide's own modes exist across it, so it needs the air's size there and is fine through its thickness only
    (bricks and prisms; flat voxel tetrahedra lose accuracy, so they stay isotropic). solid: the part is one body
    filling its box (default: box_filled(part), when the part has its triangles)."""
    o, epc = _order(s), s.elements_per_cell
    kt, kz = STRUCTURED_H[mesher(s)]
    f = s.f_max_ghz * 1e9
    gaps = any(float(v) for v in getattr(s, "side_gap_mm", (0.0, 0.0))) or mesher(s) not in ("hex", "prism")
    if solid is None:
        solid = bool(part.bodies and part.bodies[0][0] is not None and box_filled(part))
    if part.placement != "object":
        if getattr(s, "averaging", "") == "conforming":          # the homogenized slab
            n = n_eff if n_eff else _wave_index(part.materials, f)
            hl = C0 / f / max(float(n), 1.0) * 1e3 / (PPW[o] * epc / 6)
            t = float(lay["thickness"])
            hz = min(kz * hl, t * 1.5 / epc) if o == 1 else min(kz * hl, t)
            return (kt * hl, kt * hl, hz) if gaps else (None, None, hz)
        lam = C0 / f / _wave_index(part.materials, f) * 1e3
        cap = lam / (PPW_LATTICE[o] * epc / 6)
        h = [min(float(c) / epc, k * cap) for c, k in zip(np.asarray(cell_mm, float), (kt, kt, kz))]
        if solid and not gaps:                               # a solid cell: a homogeneous layer filling the guide
            h[0] = h[1] = None
        return tuple(h)
    hl = C0 / f / _wave_index(part.materials, f) * 1e3 / (PPW[o] * epc / 6)
    size = lay["size"]
    filled = getattr(s, "averaging", "") == "conforming" or solid
    if o == 1 or not filled:
        h = [min(k * hl, float(v) * 1.5 / epc) for v, k in zip(size, (kt, kt, kz))]
    else:
        h = [kt * hl, kt * hl, min(kz * hl, float(size[2]))]
    if solid and min(lay["cover"]) >= 0.999 and mesher(s) in ("hex", "prism"):   # a solid block filling the opening
        h[0] = h[1] = None
    return tuple(h)


def _n_eff(it):
    if it.get("eff") is None:
        return None
    e, m = it["eff"]
    return float(np.sqrt(abs(np.trace(e) / 3 * (np.trace(m) / 3 if m is not None else 1))))


def _structured_regions(stack, s, a, b):
    """Per part: (x0, x1, y0, y1, z0, z1, hx, hy, hz) in m: where it lies in the guide and its element sizes."""
    gx, gy = (float(v) * 1e-3 for v in getattr(s, "side_gap_mm", (0.0, 0.0)))
    A, B = s.a_mm * 1e-3, s.b_mm * 1e-3                 # the whole guide (a, b: the meshed region, maybe a half / quarter)
    out = []
    ha = [h_air_mesh(s, ax) for ax in range(3)]
    for it in stack.items:
        hx, hy, hz = (ha[ax] if v is None else v * 1e-3
                      for ax, v in enumerate(axis_h_mm(it["cell"] * 1e3, it["lay"], it["part"], s, _n_eff(it))))
        if it["obj"]:
            (x0, y0, _), (x1, y1, _) = it["box"]
            x1, y1 = min(x1, a), min(y1, b)
        else:
            x0, x1, y0, y1 = gx, min(A - gx, a), gy, min(B - gy, b)
        out.append((float(x0), float(x1), float(y0), float(y1), it["z0"], it["z1"], hx, hy, hz))
    return out


def _structured_grid(regions, s, a, b, L, tail=None):
    """Grid planes (xs, ys, zs) of a structured mesh: through every part boundary, with each interval's spacing the
    finest of the parts it crosses (along that axis) and the air size elsewhere; the PML tail beyond L."""
    def spacing(axis):
        ha = h_air_mesh(s, axis)

        def fn(lo, hi):
            mid, h = 0.5 * (lo + hi), ha
            for r in regions:
                if r[2 * axis] - 1e-12 <= mid <= r[2 * axis + 1] + 1e-12:
                    h = min(h, r[6 + axis])
            return h
        return fn
    xs = axis_coords([0.0, a] + [v for r in regions for v in r[0:2]], spacing(0))
    ys = axis_coords([0.0, b] + [v for r in regions for v in r[2:4]], spacing(1))
    zs = axis_coords([0.0, L] + [v for r in regions for v in r[4:6]] + ([L + tail] if tail else []), spacing(2))
    return xs, ys, zs


def _prism_section(stack, s, a, b, regions):
    """Triangle mesh of the cross-section for prisms: graded to each part's in-plane size, its edges following the
    part boxes and the outlines of every part that is an extrusion along z (structured.section_outlines).
    Returns ((nodes2, tris), names of the parts whose outlines it follows)."""
    ha = h_air_mesh(s, 0)
    lines = []
    for r in regions:                                       # part boxes strictly inside the opening
        x0, x1, y0, y1 = r[:4]
        if x0 > 1e-9 or y0 > 1e-9 or x1 < a - 1e-9 or y1 < b - 1e-9:
            lines.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]))
    followed = []
    for k, (it, r) in enumerate(zip(stack.items, regions)):
        g = max(min(r[6], r[7]) / 3, max(a, b) / 1200)
        try:
            ol = section_outlines(lambda P: stack.labels(P[:, None, :])[:, 0], a, b, it["z0"], it["z1"], g)
        except Exception:                                    # noqa: BLE001 - then the triangles just don't follow it
            ol = None
        if ol:
            lines += ol
            followed.append(it["part"].name or f"part {k + 1}")

    def size(x, y):
        h = ha
        for r in regions:
            if r[0] - 1e-12 <= x <= r[1] + 1e-12 and r[2] - 1e-12 <= y <= r[3] + 1e-12:
                h = min(h, r[6], r[7])
        return h
    h_min = min([ha] + [min(r[6], r[7]) for r in regions])
    try:
        return cross_section_mesh(a, b, size, ha, h_min / 4, lines), followed
    except Exception as exc:                                 # noqa: BLE001
        stack.say(f"Warning: the prism cross-section could not follow the sample outlines ({exc}); meshed without them")
        return cross_section_mesh(a, b, size, ha, h_min / 4), []


def element_word(mesh, plural=True):
    k = getattr(mesh, "kind", "tet")
    return {"hex": "bricks", "prism": "prisms"}.get(k, "tets") if plural else {"hex": "brick", "prism": "prism"}.get(k, "tet")


def _mesh_structured(stack, s, a, b, L, tail=None):
    """Structured mesh of the guide with the stack (mesher "voxel", "hex" or "prism"). Returns
    (mesh, in_sample, labels or None) like _mesh_stack."""
    kind = mesher(s)
    conform_obj = s.averaging == "conforming" and any(it["obj"] for it in stack.items)
    if conform_obj and kind != "voxel":
        raise ValueError("Conforming objects are cut along their surface, which needs tetrahedra: choose the gmsh or "
                         "voxel tetrahedra in Mesh & solver, or the sub-cell averaging material model")
    regions = _structured_regions(stack, s, a, b)
    xs, ys, zs = _structured_grid(regions, s, a, b, L, tail)
    section, followed = (None, [])
    if kind == "prism":
        section, followed = _prism_section(stack, s, a, b, regions)
    mesh = grid_mesh(kind, xs, ys, zs, section)
    c = mesh.centroids
    gx, gy = (float(v) * 1e-3 for v in getattr(s, "side_gap_mm", (0.0, 0.0)))
    A, B = s.a_mm * 1e-3, s.b_mm * 1e-3
    in_sample = np.zeros(len(c), bool)
    for it in stack.items:
        sel = (c[:, 2] > it["z0"]) & (c[:, 2] < it["z1"])
        if not it["obj"] and (gx or gy):
            sel &= (c[:, 0] > gx) & (c[:, 0] < A - gx) & (c[:, 1] > gy) & (c[:, 1] < B - gy)
        in_sample |= sel
    hz = [f"{r[8] * 1e3:.3f}" for r in regions]
    if kind == "prism":
        tri = len(section[1])
        stack.say(f"Structured mesh ({MESHER_NAMES[kind]}): cross-section of {tri:,} triangles"
                  + (f" following the outlines of {', '.join(followed)} (extruded along z)" if followed else "")
                  + f", {len(zs) - 1} layers (sample layers {' / '.join(hz)} mm thick) = {len(mesh.tets):,} prisms")
    else:
        stack.say(f"Structured mesh ({MESHER_NAMES[kind]}): grid {len(xs) - 1} x {len(ys) - 1} x {len(zs) - 1} bricks "
                  f"(sample {' / '.join(f'{r[6] * 1e3:.3f} x {r[7] * 1e3:.3f} x {r[8] * 1e3:.3f}' for r in regions)} mm, "
                  f"air {h_air_mesh(s, 0) * 1e3:.3f} x {h_air_mesh(s, 2) * 1e3:.3f} mm)" + (", 6 tets per brick" if kind == "voxel" else ""))
    if conform_obj:
        sec = mesh.section
        mesh, in_sample, labels = stack.conform(mesh, in_sample)
        mesh.section, mesh.kind = sec, "voxel"
        return mesh, in_sample, labels
    return mesh, in_sample, None


def _mesh_stack(stack, s, a, b, L, refine=None, min_factor=4.0, coarsen=1.0, tail=None):
    """gmsh mesh of the guide with the stack; conforming mode cuts it along the objects.
    refine: adaptive.SizeField (or any (x, y, z) -> element size) that makes the mesh finer where it asks.
    coarsen: every requested element size is multiplied by this (the adaptive loop starts coarse).
    tail: PML thickness (m) behind z = L (meshed like the air), or None.
    Returns (mesh, in_sample, labels or None). A structured mesher (s.mesher) meshes a grid instead (_mesh_structured;
    refine and coarsen apply to gmsh only: adaptive runs use gmsh)."""
    if mesher(s) != "gmsh" and refine is None:
        return _mesh_structured(stack, s, a, b, L, tail)
    conforming = s.averaging == "conforming"
    size_fn = stack.size_fn() if conforming else None
    if size_fn is not None and coarsen != 1.0:
        fine = size_fn
        size_fn = lambda x, y, z: coarsen * fine(x, y, z)                   # noqa: E731
    if refine is not None:
        near = size_fn
        size_fn = refine if near is None else (lambda x, y, z: min(near(x, y, z), refine(x, y, z)))
    hs = stack.h_sample
    hs = [h * coarsen for h in hs] if isinstance(hs, (list, tuple)) else hs * coarsen
    mesh, in_sample = waveguide_with_sample(a, b, L, stack.boxes(a, b), h_air=h_air(s) * coarsen, h_sample=hs,
                                            size_fn=size_fn, min_factor=min_factor * coarsen,
                                            tail=(tail, h_air(s) * coarsen) if tail else None)
    if conforming and any(it["obj"] for it in stack.items):
        return stack.conform(mesh, in_sample)
    return mesh, in_sample, None


ADAPT_MIN_FACTOR = 16.0        # adaptive refinement may make elements this much smaller than the requested size
ADAPT_START = 2.0              # the first adaptive mesh is this much coarser than the chosen density (like HFSS, which
                               # starts coarse): the loop then refines where the error is, and the Delta S target,
                               # not the density, sets the accuracy
LONG_SHRINK = 0.7             # an element longer than the wavelength rule is asked to shrink to this fraction of the
                               # limit (the mesher follows a size field loosely: 0.85 left a third of them too long)
LONG_TOL = 1.1                # ... and a converged Delta S is accepted once no element is more than 10 % over the rule
                               # (a rule of thumb; a handful of edges a per cent over it do not justify a pass)
ADAPT_SHARE = 0.4              # share of the main study's progress bar that the adaptive passes use


def adaptive_settings_ok(s):
    """The adaptive settings with limits applied: (target Delta S, passes, % refined per pass)."""
    return (max(float(s.adaptive_delta_s), 1e-6), max(2, int(s.adaptive_max_passes)),
            min(100.0, max(1.0, float(s.adaptive_refine_pct))))


def _adapt_stack(stack, s, a, b, L, ports, say, report, check, span, sym=(False, False)):
    """Adaptive mesh refinement of the waveguide section (adaptive.py). Each pass meshes, solves at the
    solution frequencies, estimates the error of the field in every element and marks the worst ones; the
    next mesh is finer there. Stops when Delta S = max |S(N) - S(N-1)| is below the target, at the maximum
    number of passes, when the mesh cannot get finer, or when the next one would not fit the memory.
    Returns (mesh, in_sample, labels, history) of the last pass that was solved."""
    from . import adaptive as ad
    tol, max_passes, pct = adaptive_settings_ok(s)
    pml = pml_plan(s) if uses_pml(s, ports) else None
    freqs = ad.solution_freqs(s)
    tr = ad.Tracker(tol, max_passes, freqs)
    h_min = min([h_air(s)] + [float(h) for h in np.atleast_1d(stack.h_sample)]) / ADAPT_MIN_FACTOR
    total = sysinfo.memory_gb()[1]
    say(f"Adaptive mesh refinement: Delta S target {tol:g}, at most {max_passes} passes, {pct:g} % of the elements "
        f"refined per pass, solved at {', '.join(f'{f / 1e9:.2f}' for f in freqs)} GHz")
    word = lambda k, msg: f"Adaptive pass {k}/{max_passes}: {msg}"          # noqa: E731
    # stopped by memory on the second pass: the result is the starting mesh, coarser than the chosen density
    first_only = lambda k: (f", the starting mesh ({ADAPT_START:g}x coarser than the chosen density, which needs more "  # noqa: E731
                            "memory still): free memory, or lower the element order or the density") if k == 2 else ""
    field, kept, coarse_only = None, None, False
    for k in range(1, max_passes + 1):
        check()
        t0 = time.time()
        lo = span[0] + (span[1] - span[0]) * (k - 1) / max_passes
        report(lo, word(k, "meshing"))
        mesh, in_sample, labels = _mesh_stack(stack, s, a, b, L, refine=field, min_factor=ADAPT_MIN_FACTOR,
                                              coarsen=ADAPT_START, tail=pml[0] if pml else None)
        n_est = DOF_FACTOR[_order(s)] * mesh.n_edges
        need = memory_gb_for(n_est, _order(s))
        if kept is None and total and need > too_large_factor(s) * total:
            raise ProblemTooLarge(too_large_message(n_est, need, total, f"the mesh has {len(mesh.tets):,} elements, "))
        # the budget of a later pass: FIT_RAM of the PC's memory (the fitted estimate). What is free right now is
        # checked by the solver with its own exact figure when it factorizes: caught below
        budget = FIT_RAM * total if total else None
        if kept is not None and budget and need > budget:
            tr.stop(f"the next mesh ({len(mesh.tets):,} elements, about {need:.1f} GB) would not fit this PC's memory "
                    f"budget of {budget:.1f} GB")
            coarse_only = k == 2
            say("Warning: " + tr.reason + f"; using pass {k - 1}" + ("" if coarse_only else first_only(k)))
            break
        frac, eps, mu = _material_tensors(stack, mesh, in_sample, s, labels)
        wg = None
        try:
            wg = make_waveguide(mesh, eps, mu, s, terminate="pml" if pml else "port" if ports == 2 else "short",
                                sheets=coating_sheets(stack, mesh, labels), pml=(L, *pml) if pml else None,
                                walls=(s.gap_mm * 1e-3, stack.z_end), symmetry=sym)
            values, eta2, rel = [], np.zeros(len(mesh.tets)), 0.0
            for i, f in enumerate(freqs):
                check()
                report(lo + (span[1] - span[0]) / max_passes * (0.2 + 0.8 * i / len(freqs)),
                       word(k, f"solving at {f / 1e9:.2f} GHz ({len(mesh.tets):,} elements)"))
                Sf, x = wg.sparams_x(f)
                e2, n2 = ad.residual_estimate(wg.space, x, f, eps, mu)
                values.append(Sf.ravel())
                eta2 += e2 / n2
                rel = max(rel, float(np.sqrt(e2.sum() / n2)))
            unknowns = wg.n_free
        except MemoryError as exc:                   # (FactorTooLarge: the factorization does not fit the free memory)
            if kept is None:
                raise
            tr.stop(f"pass {k} ({len(mesh.tets):,} elements) did not fit the free memory ({exc})")
            coarse_only = k == 2
            say("Warning: " + tr.reason + f"; using pass {k - 1}" + ("" if coarse_only else first_only(k)))
            break
        finally:
            if wg is not None:
                wg.release()
        edges = ad.edge_lengths(mesh)
        delta = tr.record(len(mesh.tets), unknowns, np.concatenate(values), rel, time.time() - t0,
                          {"h_mean_mm": float(edges.mean() * 1e3), "h_min_mm": float(edges.min() * 1e3)})
        say(f"Adaptive pass {k}: {len(mesh.tets):,} elements, {unknowns:,} unknowns, "
            + ("first solution" if delta is None else f"Delta S = {delta:.3g}") + f", error indicator {rel:.3g}")
        kept = (mesh, in_sample, labels)
        # wavelength refinement (HFSS's lambda refinement): the starting mesh is coarse, so elements longer than the
        # resolution rule of their medium are refined to it whatever their error indicator, and the loop does not
        # stop on a small Delta S while some are left
        ratio = edges.max(axis=1) / _edge_limits(stack, mesh, in_sample, s)
        long = ratio > 1 + 1e-9
        if tr.converged and ratio.max() > LONG_TOL and k < max_passes:
            tr.converged, tr.reason = False, ""
            say(f"Adaptive pass {k}: Delta S is below the target, but {int((ratio > LONG_TOL).sum()):,} elements are longer "
                f"than the wavelength rule (up to {ratio.max():.2f} x the limit): one more pass")
        if tr.done:
            break
        marked = ad.mark(eta2, pct, eligible=edges.mean(axis=1) > ad.FLOOR_FACTOR * h_min)
        if long.any():
            marked = np.union1d(marked, np.flatnonzero(long))
        if not len(marked):
            tr.stop("no element can be refined further")
            break
        field = ad.SizeField(mesh, marked, scale=np.where(long, LONG_SHRINK / ratio, 1.0) if long.any() else None)
    hist = tr.history()
    say(("Adaptive refinement converged: " if hist["converged"] else "Warning: adaptive refinement stopped without converging: ")
        + f"{hist['reason']} after {len(hist['passes'])} passes ({hist['tets']:,} elements, {hist['unknowns']:,} unknowns)")
    if coarse_only:
        # only the starting mesh (ADAPT_START x coarser than the chosen density) was solved: its S is less accurate than
        # a plain run's. Use the chosen density instead when that passes the plain run's own size check (the adaptive
        # budget is stricter than what the solver needs, out-of-core included): measured on a whole Schwarz P sample in
        # WR-90, the starting mesh was 0.004-0.005 off in |S|, the chosen density 0.0005 (the full guide stopped here,
        # its quarter refined, so full and quarter runs disagreed)
        mesh, in_sample, labels = _mesh_stack(stack, s, a, b, L, tail=pml[0] if pml else None)
        n_est = DOF_FACTOR[_order(s)] * mesh.n_edges
        need = memory_gb_for(n_est, _order(s), mesher(s))
        if not (total and need > too_large_factor(s) * total):
            hist["fallback"] = {"tets": int(len(mesh.tets)), "memory_gb": float(need),
                                "text": "refinement did not fit the memory budget after the coarse starting mesh, so the run "
                                        "used the chosen mesh density (as a run without adaptive refinement)"}
            say(f"Adaptive refinement: the starting mesh is {ADAPT_START:g}x coarser than the chosen density, so the sweep uses "
                f"the chosen density instead ({len(mesh.tets):,} elements, about {need:.1f} GB), as a run without adaptive "
                "refinement would; no mesh error bars")
            return mesh, in_sample, labels, hist
        say("Warning: the chosen mesh density does not fit this PC either: the sweep uses the coarse starting mesh"
            + first_only(2))
    return (*kept, hist)


def _material_tensors(stack, mesh, in_sample, s, labels=None):
    """(fractions, eps, mu) per element: arrays, or for a dispersive stack callables f -> per-element
    tensors (the waveguide assembles them at each frequency)."""
    if stack.dispersive:
        return _material_tensors_dispersive(stack, mesh, in_sample, s, labels)
    if labels is not None:                       # conforming: one material per element
        eps_t, mu_t = stack.eps_table, stack.mu_table
        eye = np.eye(3)
        eps = eps_t[labels][:, None, None] * eye
        mu = mu_t[labels][:, None, None] * eye if stack.magnetic else None
        frac = np.zeros((len(labels), len(eps_t)))
        frac[np.arange(len(labels)), labels] = 1.0
        zc = mesh.centroids[:, 2]
        for it in stack.items:
            if it.get("eff") is None:
                continue
            sel = in_sample & (zc > it["z0"]) & (zc < it["z1"])
            eps[sel] = it["eff"][0]
            if it["eff"][1] is not None:
                if mu is None:
                    mu = np.zeros((len(eps), 3, 3), complex)
                    mu[:] = eye
                mu[sel] = it["eff"][1]
            # volume fractions of a homogenized part from its labels (sampled at element centroids)
            frac[sel] = 0.0
            lab = stack.labels(mesh.centroids[sel][:, None, :])[:, 0]
            frac[np.flatnonzero(sel), lab] = 1.0
        return frac, eps, mu
    return _material_tensors_averaged(stack, mesh, in_sample, s)


def _material_tensors_dispersive(stack, mesh, in_sample, s, labels):
    """Dispersive materials: the shape is sampled once; eps(f), mu(f) re-evaluate the per-element
    tensors from the material values at f (homogenized parts from their interpolated cell tensors)."""
    eye = np.eye(3)
    zc = mesh.centroids[:, 2]
    hom = [(in_sample & (zc > it["z0"]) & (zc < it["z1"]), it) for it in stack.items if it.get("eff") is not None]
    if labels is not None:
        frac = np.zeros((len(labels), len(stack.materials)))
        frac[np.arange(len(labels)), labels] = 1.0
        geom = (np.zeros((len(labels), 3, 3)), np.zeros(len(labels), bool))
        for sel, _ in hom:
            frac[sel] = 0.0
            lab = stack.labels(mesh.centroids[sel][:, None, :])[:, 0]
            frac[np.flatnonzero(sel), lab] = 1.0
    else:
        gradient = stack.normals() if s.averaging in ("anisotropic", "conforming") else (lambda p: np.zeros(p.shape))
        frac, _, _, geom = subcell_tensors(mesh, stack.labels, gradient, stack.eps_table,
                                           stack.mu_table if stack.magnetic else None, samples=6, mask=in_sample,
                                           geometry=True)

    def tensors(table, which):
        def fn(f):
            t = subcell_eval(frac, geom, table(f))
            for sel, it in hom:
                eff = it["eff_fn"][which] if it.get("eff_fn") else None
                val = eff(f) if eff is not None else it["eff"][which]
                t[sel] = val if val is not None else eye
            return t
        return fn
    eps = tensors(stack.eps_table_at, 0)
    mu = tensors(stack.mu_table_at, 1) if stack.magnetic else None
    return frac, eps, mu


def _tensor_interpolant(freqs, tensors):
    """f -> 3x3 tensor, quadratic (or linear) in f through the cell tensors at freqs."""
    if tensors[0] is None:
        return None
    F = np.asarray(freqs, float) / 1e9
    T = np.array(tensors).reshape(len(F), -1)
    deg = min(len(F) - 1, 2)
    coef = np.polyfit(F, T, deg)

    def fn(f):
        x = float(f) / 1e9
        return sum(c * x**(deg - i) for i, c in enumerate(coef)).reshape(3, 3)
    return fn


def dispersion_freqs(s):
    """Frequencies at which a dispersive lattice cell is homogenized (interpolated in between)."""
    return np.linspace(s.f_min_ghz, s.f_max_ghz, 3) * 1e9


def _material_tensors_averaged(stack, mesh, in_sample, s):
    if stack.dispersive:
        return _material_tensors_dispersive(stack, mesh, in_sample, s, None)
    if s.averaging in ("anisotropic", "conforming"):
        gradient = stack.normals()
    else:
        gradient = lambda p: np.zeros(p.shape)               # no normal: isotropic arithmetic mean
    frac, eps, mu = subcell_tensors(mesh, stack.labels, gradient, stack.eps_table,
                                    stack.mu_table if stack.magnetic else None, samples=6, mask=in_sample)
    zc = mesh.centroids[:, 2]
    for it in stack.items:
        if it.get("eff") is None:
            continue
        sel = in_sample & (zc > it["z0"]) & (zc < it["z1"])
        eps[sel] = it["eff"][0]
        if it["eff"][1] is not None:
            if mu is None:
                mu = np.zeros((len(eps), 3, 3), complex)
                mu[:] = np.eye(3)
            mu[sel] = it["eff"][1]
    return frac, eps, mu


def _tet_volumes(mesh):
    return element_volumes(mesh)


def _two_port(parts, s, say, report, check, span, label="", ports=2, fields=False, adapt=False):
    """Mesh the stack, sweep both ports, de-embed to the sample faces. Returns (S, info dict).
    ports=1: the guide ends in a metal short at the back face of the last part (one-port: S21 = S12 =
    S22 = 0 in the returned S). adapt: refine the mesh adaptively first (_adapt_stack), then sweep on the
    final mesh."""
    a, b = s.a_mm * 1e-3, s.b_mm * 1e-3
    z1 = s.gap_mm * 1e-3
    freqs = s.freqs
    nf = len(freqs)
    check_mesher(s)
    check_walls(s)
    stack = _Stack(parts, s, z1, say, note=lambda m: report(span[0], m))
    z2 = stack.z_end
    L = z2 + s.gap_mm * 1e-3 if ports == 2 else z2
    pml = pml_plan(s) if uses_pml(s, ports) else None          # (d, alpha_max) of the PML behind port 2's plane
    sym = (False, False)
    if getattr(s, "wg_symmetry", "auto") != "off":
        sym, why = guide_symmetry(stack, s)
        sym, why = _symmetry_mode(sym, why, s)
        if any(sym):
            say(f"Symmetry{label}: the sample is mirror-symmetric about "
                + " and ".join(n for n, on in (("x = a/2", sym[0]), ("y = b/2", sym[1])) if on)
                + f", as TE10 is: only {symmetry_text(sym)} is meshed and solved"
                + (", with a PMC wall on x = a/2" if sym[0] else "") + (", with a PEC wall on y = b/2" if sym[1] else "")
                + f". The S-parameters are those of the whole guide (exact by symmetry), with about {2 ** sum(sym)}x fewer unknowns"
                + (f"; not the other plane, {why}" if why else ""))
        else:
            say(f"Symmetry{label}: the whole guide is solved ({why})")
    am, bm = (a / 2 if sym[0] else a), (b / 2 if sym[1] else b)    # the meshed region
    check()
    adaptive = None
    if adapt:
        cut = span[0] + ADAPT_SHARE * (span[1] - span[0])
        mesh, in_sample, labels, adaptive = _adapt_stack(stack, s, am, bm, L, ports, say, report, check, (span[0], cut), sym=sym)
        span = (cut, span[1])
    else:
        report(span[0], f"Meshing the waveguide section ({'gmsh' if mesher(s) == 'gmsh' else MESHER_NAMES[mesher(s)]}){label}"
               + (f", {symmetry_text(sym)}" if any(sym) else ""))
        mesh, in_sample, labels = _mesh_stack(stack, s, am, bm, L, tail=pml[0] if pml else None)
    frac, eps, mu = _material_tensors(stack, mesh, in_sample, s, labels)
    vol = _tet_volumes(mesh)
    v_sample = sum(am * bm * it["t"] for it in stack.items)
    fractions = [{"name": m.name, "fraction": float((frac[:, i] * vol * in_sample).sum() / v_sample)}
                 for i, m in enumerate(stack.materials)]
    filled = float(sum(f["fraction"] for f in fractions[1:]))
    hs = " / ".join(f"{it['h'] * 1e3:.3f}" for it in stack.items)
    resolution = _resolution(stack, mesh, in_sample, s, slack=LONG_TOL - 1 if adaptive else 0.0)
    for r in resolution["parts"]:
        if not (r["wavelength_ok"] and r["walls_ok"]):
            say(f"Warning: mesh resolution{label} of {r['part']} ({r['model']}): longest edge {r['max_edge_mm']:.3f} mm "
                f"(limit {r['limit_mm']:.3f} mm)" + (f", {r['elements_across_wall']:.2f} elements across the "
                                                    f"{r['wall_mm']:.3f} mm walls (need {MIN_PER_WALL:g})" if r["elements_across_wall"] is not None else ""))
    say(f"Mesh{label}: {len(mesh.tets)} {element_word(mesh)} ({int(in_sample.sum())} in the sample, h = {hs} mm), "
        f"meshed solid fraction {filled:.1%}")
    n_est = DOF_FACTOR[_order(s)] * mesh.n_edges          # unknowns before assembly (order 1: one per edge)
    need, (_, total) = memory_gb_for(n_est, _order(s), mesher(s)), sysinfo.memory_gb()
    if total and need > too_large_factor(s) * total:
        raise ProblemTooLarge(too_large_message(n_est, need, total, f"the mesh has {len(mesh.tets):,} elements, "))
    check()
    report(span[0] + 0.06 * (span[1] - span[0]), f"Assembling the waveguide FEM{label}")
    sheets = coating_sheets(stack, mesh, labels)
    if sheets:
        say(f"Conductive coatings{label}: impedance sheets on {sum(len(fc) for fc, _ in sheets)} surface triangles")
    wg = make_waveguide(mesh, eps, mu, s, terminate="pml" if pml else "port" if ports == 2 else "short", sheets=sheets,
                        pml=(L, *pml) if pml else None, walls=(z1, z2), symmetry=sym)
    unknowns = wg.n_free
    walls = wall_info(s, float(freqs[nf // 2]), z2 - z1)
    if walls:
        say(f"Metal walls{label}: {wall_text(walls)}. A surface impedance on the walls between the sample faces"
            + (" and on the short behind the sample" if ports == 1 else "")
            + f"; the air lines stay lossless, as a calibration to the sample faces removes their loss. An empty holder "
              f"{walls['length_mm']:.3f} mm long loses {walls['empty_loss_db']:.4f} dB (TE10, analytic); NRW counts the "
              f"wall loss of the filled holder in eps'' and mu'', as a measurement does")
    if pml:
        say(f"Port 2 replaced by a PML{label}: {pml[0] * 1e3:.1f} mm of graded loss (alpha_max {pml[1]:.2f}, design "
            f"reflection {float(s.pml_reflection):.0e} for TE10 at {s.f_min_ghz} GHz) closed by metal; S21 is read where it "
            f"starts, and port 2 is driven from that plane by a TE10 current sheet (S12 and S22 are solved, same factorization)")
    say(f"Waveguide FEM{label} (order {_order(s)}): {unknowns} unknowns" + (f" ({symmetry_text(sym)})" if any(sym) else "")
        + f", {len(wg.modes)} port modes" + (f" (the symmetric ones of the lowest {s.port_modes})" if any(sym) else "")
        + f", {nf} frequencies"
        + ("" if ports == 2 else ", one port (metal short behind the sample)") + (", PML behind the sample" if pml else ""))
    S = np.zeros((nf, 2, 2), dtype=complex)
    fields = fields and getattr(s, "field_maps", True)
    kept = {}                                             # frequency -> port-1 solution, for the field maps
    amps = {}                                             # frequency -> |outgoing mode amplitudes| (TE10 incident at port 1)
    targets = {float(freqs[0]), float(freqs[nf // 2]), float(freqs[-1])} if fields else set()
    word = "Two" if ports == 2 else "One"

    def solve(f):
        check()
        Sf, x = wg.sparams_x(f)
        if float(f) in targets:
            kept[float(f)] = x
        amps[float(f)] = np.abs(wg.mode_amplitudes(x))
        return Sf.ravel()
    sweep_info = None
    if getattr(s, "fast_sweep", False):
        from .fastsweep import adaptive_sweep
        cap = max(8, nf)

        def prog(k, msg):
            report(span[0] + (span[1] - span[0]) * (0.08 + 0.92 * min(k / min(cap, 24), 0.98)),
                   f"{word}-port fast sweep{label}: solve {k + 1} at {msg}")
        vals, sweep_info = adaptive_sweep(solve, freqs, tol=getattr(s, "sweep_tol", 5e-4), progress=prog)
        S = vals.reshape(nf, 2, 2)
        say(f"Fast sweep{label}: {sweep_info['solves']} FEM solves for {nf} frequencies, rational interpolation "
            f"in between (estimated |dS| {sweep_info['error']:.1e}{'' if sweep_info['converged'] else ', not converged'})")
    else:
        for i, f in enumerate(freqs):
            report(span[0] + (span[1] - span[0]) * (0.08 + 0.92 * i / nf),
                   f"{word}-port solve{label} {i + 1}/{nf} at {f / 1e9:.2f} GHz")
            S[i] = solve(f).reshape(2, 2)
    field_data = None
    if fields:
        A = 1 - np.abs(S[:, 0, 0])**2 - (np.abs(S[:, 1, 0])**2 if ports == 2 else 0)
        f_peak = float(freqs[int(np.argmax(A))])
        for f in sorted(targets | {f_peak}):
            if f not in kept:
                report(span[1], f"Field maps{label}: solving at {f / 1e9:.2f} GHz")
                kept[f] = wg.sparams_x(f)[1]
        field_data = {"solutions": kept, "f_peak": f_peak}
    space = getattr(wg, "space", None)
    fa = sorted(amps)
    try:
        floor = wg.projection_floor(0) if hasattr(wg, "projection_floor") else None
    except Exception:                                     # noqa: BLE001  (a diagnostic only)
        floor = None
    port_modes = {"names": [m.name for m in wg.modes], "f_ghz": [f / 1e9 for f in fa],
                  "port1": [amps[f][0].tolist() for f in fa],
                  "port2": [amps[f][1].tolist() for f in fa] if amps and len(amps[fa[0]]) > 1 else None,
                  "floor": floor}
    wg.release()
    # (an adaptive mesh starts with air elements ADAPT_START coarser, yet the calibration at the chosen size is the
    # one to use: on slabs with an exact solution, calibrating at the coarser size over-corrected the phase, |dS21|
    # 0.0009 against 0.0003 at order 2 and 0.02 against 0.002 at order 1; the passes refine the air lines too)
    beta_air = air_line_beta(s, freqs, say, label, mesh, sym=sym)
    S = deembed(freqs, a, S, z1, L - z2, beta_air)        # reference planes on the sample faces
    return S, {"stack": stack, "mesh": mesh, "in_sample": in_sample, "eps": eps, "mu": mu, "filled": filled,
               "fractions": fractions, "unknowns": unknowns, "z1": z1, "z2": z2, "sweep": sweep_info,
               "fields": field_data, "space": space, "labels": labels, "frac": frac, "port_modes": port_modes,
               "beta_air": beta_air, "walls": walls,
               "sheets": sheets, "resolution": resolution, "adaptive": adaptive, "sym": sym}


def _item_index(it, s):
    """Largest refractive index of the medium a part is meshed with, at f_max: of its homogenized tensor
    (conforming periodic part), else of its materials."""
    if it.get("eff") is not None:
        ev = np.linalg.eigvals(np.asarray(it["eff"][0], complex))
        mu = it["eff"][1]
        return float(np.sqrt(np.abs(ev).max() * (np.abs(np.linalg.eigvals(np.asarray(mu, complex))).max() if mu is not None else 1.0)))
    return float(_wave_index(it["part"].materials, s.f_max_ghz * 1e9))


def _edge_limits(stack, mesh, in_sample, s):
    """Longest edge (m) the wavelength rule allows each element: lambda / RESOLUTION_PER_LAMBDA of its medium at
    f_max (air, or the densest medium of the part it lies in: what _resolution checks)."""
    lam0 = C0 / (s.f_max_ghz * 1e9)
    lam = np.full(len(mesh.tets), lam0)
    zc = mesh.centroids[:, 2]
    for it in stack.items:
        lam[in_sample & (zc > it["z0"]) & (zc < it["z1"])] = lam0 / max(_item_index(it, s), 1.0)
    return lam / RESOLUTION_PER_LAMBDA[_order(s)]


def _resolution(stack, mesh, in_sample, s, slack=0.0):
    """Mesh resolution of each part against the verification rules: longest element edge <= lambda/10 (order 1)
    or lambda/5, 3.5, 3 (orders 2, 3, 4) in the part's densest meshed medium at f_max, and >= MIN_PER_WALL elements across
    the thinnest wall where walls are meshed. slack: an edge may be this fraction over the wavelength limit (an
    adaptive mesh, whose Delta S states the accuracy: LONG_TOL). Returns {"parts": [...], "ok": bool}."""
    from .conform import wall_thickness
    o = _order(s)
    per_lam = RESOLUTION_PER_LAMBDA[o]
    E = mesh.nodes[mesh.edges]
    edge_len = np.linalg.norm(E[:, 1] - E[:, 0], axis=1)
    zc = mesh.centroids[:, 2]
    per = max(MIN_PER_WALL, {4: 3.0, 6: 5.0, 8: 7.0}.get(s.elements_per_cell, s.elements_per_cell * 5 / 6))
    out = []
    vertical = np.abs(E[:, 1, 2] - E[:, 0, 2]) > 1e-12
    for k, it in enumerate(stack.items):
        sel = in_sample & (zc > it["z0"]) & (zc < it["z1"])
        if not sel.any():
            continue
        if it["obj"] and getattr(mesh, "section", None) is not None:   # a grid: the air beside an object has the air size
            lo_b, hi_b = (np.asarray(v, float) for v in it["box"])
            inbox = sel & np.all((mesh.centroids > lo_b) & (mesh.centroids < hi_b), axis=1)
            sel = inbox if inbox.any() else sel
        ids = np.unique(mesh.tet_edges[sel].ravel())
        if (getattr(mesh, "kind", "") in ("hex", "prism")
                and axis_h_mm(it["cell"] * 1e3, it["lay"], it["part"], s, _n_eff(it))[0] is None):
            ids = ids[vertical[ids]]          # a full-width homogeneous layer: only its thickness is resolved
        e = edge_len[ids] * 1e3
        homog = it.get("eff") is not None
        n = _item_index(it, s)
        if homog:                                  # the macro mesh holds the homogenized tensor
            model = "homogenized (conforming unit cell)"
        else:
            model = "conforming object" if (s.averaging == "conforming" and it["obj"]) else "sub-cell averaging"
        lam = C0 / (s.f_max_ghz * 1e9) / max(n, 1.0) * 1e3
        walls = [wall_thickness(lat) for lat, mi in it["bodies"] if lat.occ.any() and stack.materials[mi].key != AIR.key]
        wall = min([w for w in walls if w > 0], default=0.0) * 1e3
        if homog and it.get("cell_mesh") and it["cell_mesh"]["wall"]:
            across = it["cell_mesh"]["wall"] / it["cell_mesh"]["h"]        # the unit-cell mesh actually used
            wall = it["cell_mesh"]["wall"] * 1e3
        elif model == "conforming object" and wall:
            across = wall / (min(it["h"] / 2, max(wall * 1e-3 / per, 1e-5)) * 1e3)   # interface band size
        elif homog or model == "conforming object":
            across = None
        else:
            across = wall / (it["h"] * 1e3) if wall else None
        out.append({"part": it["part"].name or f"part {k + 1}", "model": model, "n_max": round(n, 3),
                    "lambda_mm": round(lam, 3), "limit_mm": round(lam / per_lam, 3),
                    "max_edge_mm": round(float(e.max()), 3), "p95_edge_mm": round(float(np.percentile(e, 95)), 3),
                    "wavelength_ok": bool(e.max() <= lam / per_lam * (1 + slack + 1e-9)),
                    "wall_mm": round(wall, 4) if wall else None,
                    "elements_across_wall": None if across is None else round(float(across), 2),
                    "walls_ok": bool(across is None or across >= MIN_PER_WALL - 1e-9)})
    air = ~in_sample
    if air.any():
        e = edge_len[np.unique(mesh.tet_edges[air].ravel())] * 1e3
        lam = C0 / (s.f_max_ghz * 1e9) * 1e3
        out.append({"part": "air (gaps)", "model": "air", "n_max": 1.0, "lambda_mm": round(lam, 3),
                    "limit_mm": round(lam / per_lam, 3), "max_edge_mm": round(float(e.max()), 3),
                    "p95_edge_mm": round(float(np.percentile(e, 95)), 3),
                    "wavelength_ok": bool(e.max() <= lam / per_lam * (1 + slack + 1e-9)), "wall_mm": None,
                    "elements_across_wall": None, "walls_ok": True})
    return {"parts": out, "ok": all(p["wavelength_ok"] and p["walls_ok"] for p in out),
            "rule": f"longest edge <= lambda/{per_lam:g} (order {o}); >= {MIN_PER_WALL:g} elements across walls"}


def air_scale_for_level(s, level):
    """Air element scale of a convergence level: refined with the sample (6 / level), so every element in the model
    shrinks by the same ratio. Keeping the air fixed was tried: the air-line calibration leaves a small residual
    (about 0.2 deg of S21 phase over 2 x 51.5 mm) that then does not shrink with the level, and Richardson
    extrapolation reported a wrong order (3.9) and an error band smaller than the true error."""
    return 6.0 / level


_AIR_CAL = {}


def air_line_beta(s, freqs, say=lambda m: None, label="", mesh=None, sym=(False, False)):
    """Phase constant (rad/m) of the TE10 mode on the run's own air mesh, at freqs: the analytic beta
    corrected by the numerical dispersion of an empty guide meshed like the air lines (same element size,
    order and ports), solved at 5 frequencies across the band. De-embedding long air lines with the analytic
    beta adds their phase error (0.03 % of beta at 1 mm order-1 elements: 0.9 deg over 2 x 51.5 mm at
    12.4 GHz); with this calibration the reference planes land on the sample faces. On a structured mesh the empty
    guide has the run's own cross-section (grid lines or triangles: the air line's dispersion depends on them)."""
    a, b = s.a_mm * 1e-3, s.b_mm * 1e-3
    f = np.asarray(freqs, float)
    beta = _propagation_constant((2 * np.pi * f / C0)**2 - (np.pi / a)**2).real
    if s.gap_mm < 10.0:                          # short lines: the analytic value is accurate enough
        return beta
    kind = mesher(s) if mesh is not None and getattr(mesh, "section", None) is not None else "gmsh"
    sec = mesh.section if kind != "gmsh" else None
    sig = () if sec is None else tuple(round(float(np.sum(v)), 9) for v in (sec[0], sec[1])) + (len(sec[0]), len(sec[1]))
    key = (round(s.a_mm, 6), round(s.b_mm, 6), round(s.f_min_ghz, 6), round(s.f_max_ghz, 6), round(s.gap_mm, 6),
           round(h_air(s), 9), _order(s), s.port_modes, kind, sig, tuple(sym))
    if key not in _AIR_CAL:
        Lc = max(2 * s.gap_mm * 1e-3, 0.02)
        h = h_air(s)
        if kind != "gmsh":
            h = h_air_mesh(s, 2)
            from .mesh import grid_coords
            cal = with_new_z(mesh, grid_coords([0.0, Lc], h))
        else:
            am, bm = (a / 2 if sym[0] else a), (b / 2 if sym[1] else b)       # the same cut as the run's own mesh
            cal, _ = waveguide_with_sample(am, bm, Lc, lambda occ: [(3, occ.addBox(0, 0, Lc / 2 - h / 2, am, bm, h))], h_air=h, h_sample=h)
        wg = make_waveguide(cal, 1.0, 1.0, s, symmetry=sym)
        fc = np.linspace(s.f_min_ghz, s.f_max_ghz, 5) * 1e9
        bc = _propagation_constant((2 * np.pi * fc / C0)**2 - (np.pi / a)**2).real
        s21 = np.array([wg.sparams(fi)[1, 0] for fi in fc])
        wg.release()
        ratio = 1 - np.angle(s21 * np.exp(1j * bc * Lc)) / (bc * Lc)          # beta_mesh / beta
        _AIR_CAL[key] = (fc, ratio)
        say(f"Air-line calibration{label}: the mesh's TE10 phase constant is {np.mean(ratio - 1) * 100:+.4f} % of the "
            f"analytic one ({len(fc)} solves of a {Lc * 1e3:.0f} mm empty guide); de-embedding uses the calibrated value")
    fc, ratio = _AIR_CAL[key]
    coef = np.polyfit(fc / 1e9, ratio, 2)
    return beta * np.polyval(coef, f / 1e9)


def empty_guide(s, terminations=("port", "pml"), say=lambda m: None, report=lambda frac, msg: None,
                check=lambda: None):
    """The guide with no sample: how much each termination of port 2 reflects. The guide is two air lines of the
    run's air gap (no sample between them), meshed and solved with the run's element size, order and port modes;
    S is de-embedded to the middle, where an ideal guide gives S11 = 0 and S21 = 1. terminations: "port" (the
    modal wave port) and/or "pml" (pml_plan). Returns {"freq_ghz", "results": {term: {...}}}."""
    s = resolved(s)
    check_mesher(s)
    a, b = s.a_mm * 1e-3, s.b_mm * 1e-3
    freqs = s.freqs
    gap = s.gap_mm * 1e-3
    L = 2 * gap
    h = h_air(s) if mesher(s) == "gmsh" else h_air_mesh(s, 2)
    kind = mesher(s)
    out = {"freq_ghz": (freqs / 1e9).tolist(), "a_mm": s.a_mm, "b_mm": s.b_mm, "gap_mm": s.gap_mm, "h_mm": h * 1e3,
           "order": _order(s), "port_modes": s.port_modes, "mesher": kind, "mesher_name": MESHER_NAMES[kind], "results": {}}
    section = None
    if kind != "gmsh":
        from .mesh import grid_coords
        ht = h_air_mesh(s, 0)
        xs, ys = grid_coords([0.0, a], ht), grid_coords([0.0, b], ht)
        section = (xs, ys) if kind != "prism" else cross_section_mesh(a, b, lambda x, y: ht, ht, ht / 4)
        probe = grid_mesh(kind, xs, ys, np.array([0.0, h]), section if kind == "prism" else None)
        beta = air_line_beta(s, freqs, say, "", probe)
    else:
        beta = air_line_beta(s, freqs, say)
    n = len(terminations)
    for k, term in enumerate(terminations):
        t0 = time.time()
        check()
        pml = pml_plan(s) if term == "pml" else None
        report(k / n, f"Empty guide, {'PML' if pml else 'wave port'} behind: meshing")
        if kind != "gmsh":
            zs = axis_coords([0.0, L] + ([L + pml[0]] if pml else []), lambda lo, hi: h)
            mesh = grid_mesh(kind, section[0] if kind != "prism" else None, section[1] if kind != "prism" else None, zs,
                             section if kind == "prism" else None)
        else:
            mesh, _ = waveguide_with_sample(a, b, L, lambda occ: [], h_air=h, tail=(pml[0], h) if pml else None)
        wg = make_waveguide(mesh, 1.0, 1.0, s, terminate="pml" if pml else "port", pml=(L, *pml) if pml else None)
        S = np.zeros((len(freqs), 2, 2), complex)
        for i, f in enumerate(freqs):
            check()
            report((k + (i + 1) / len(freqs)) / n, f"Empty guide, {'PML' if pml else 'wave port'} behind: "
                                                     f"{i + 1}/{len(freqs)} at {f / 1e9:.2f} GHz")
            S[i] = wg.sparams_x(f)[0]
        unknowns = wg.n_free
        wg.release()
        S = deembed(freqs, a, S, gap, gap, beta)
        s11, s21 = S[:, 0, 0], S[:, 1, 0]
        res = {"S11": {"re": s11.real.tolist(), "im": s11.imag.tolist()}, "S21": {"re": s21.real.tolist(), "im": s21.imag.tolist()},
               "S11_dB": (20 * np.log10(np.maximum(np.abs(s11), 1e-15))).tolist(),
               "S21_err_dB": (20 * np.log10(np.maximum(np.abs(s21), 1e-15))).tolist(),
               "S21_phase_deg": np.degrees(np.angle(s21)).tolist(),
               "power_err": (1 - np.abs(s11)**2 - np.abs(s21)**2).tolist(),
               "unknowns": int(unknowns), "seconds": round(time.time() - t0, 2), "tets": int(len(mesh.tets))}
        if pml:
            res["pml_mm"], res["alpha_max"], res["design_reflection_dB"] = pml[0] * 1e3, pml[1], 20 * np.log10(float(s.pml_reflection))
        res["worst_S11_dB"] = float(max(res["S11_dB"]))
        out["results"][term] = res
        say(f"Empty guide, {'PML ' + format(pml[0] * 1e3, '.1f') + ' mm' if pml else 'wave port'} behind: |S11| at most "
            f"{res['worst_S11_dB']:.1f} dB, |S21| within {max(abs(v) for v in res['S21_err_dB']):.4f} dB of 1, "
            f"{unknowns:,} unknowns, {res['seconds']:.1f} s")
    return out


def _mode_report(pm):
    """Outgoing mode amplitudes at the port planes in dB relative to the incident TE10 (port1 / port2 lists per
    frequency), with each mode's projection floor in dB: a higher-mode value near its floor is numerical (the
    analytic modes are not exactly orthogonal on the port mesh), one well above it is real content reaching
    the port (an air line too short for it to decay)."""
    if not pm or not pm["f_ghz"]:
        return pm
    db = lambda v: (20 * np.log10(np.maximum(np.asarray(v, float), 1e-15))).round(2).tolist()      # noqa: E731
    out = {"names": pm["names"], "f_ghz": pm["f_ghz"], "port1_db": db(pm["port1"]),
           "port2_db": db(pm["port2"]) if pm.get("port2") is not None else None,
           "floor_db": db(pm["floor"]) if pm.get("floor") else None,
           "planes": "port planes"}
    return out


def _interface_density(parts):
    """Solid-air interface area per volume (1/m) of a single periodic part, cap faces left out."""
    tri = np.asarray(parts[0].bodies[0][0], float)
    lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
    cell = hi - lo
    t = tri - lo
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    nrm = np.abs(cr) / np.maximum(2 * area, 1e-300)[:, None]
    cap = np.zeros(len(t), bool)
    tol = 2e-3 * cell.max()
    for ax in range(3):
        for plane in (0.0, cell[ax]):
            cap |= (nrm[:, ax] > 0.999) & np.all(np.abs(t[:, :, ax] - plane) < tol, axis=1)
    return float(area[~cap].sum() / np.prod(cell))


def _field_report(main, s, S, say):
    """Field maps and absorbed power by part and material at the kept solutions (fields.py)."""
    from .fields import Locator, guide_planes, solution_report
    stack, mesh, space = main["stack"], main["mesh"], main["space"]
    a, b = s.a_mm * 1e-3, s.b_mm * 1e-3
    zc = mesh.centroids[:, 2]
    groups = {}
    for k, it in enumerate(stack.items):
        name = it["part"].name or f"part {k + 1}"
        groups[f"part:{name}"] = (zc > it["z0"]) & (zc < it["z1"])
    frac = main["frac"]
    planes = guide_planes(a, b, main["z1"], main["z2"], min(s.gap_mm * 1e-3, 2e-3))
    from .structured import make_locator
    loc = make_locator(mesh)
    sym = main.get("sym", (False, False))
    if any(sym):                                 # a half / quarter guide: points beyond a symmetry plane at their image
        from .fields import FoldedLocator
        loc = FoldedLocator(loc, x_plane=a / 2 if sym[0] else None, y_plane=b / 2 if sym[1] else None)
    copies = 2 ** sum(sym)                       # the solved part absorbs 1 / copies of the whole
    freqs = s.freqs
    out = []
    from .assembly import assemble_surface_mass
    from .fields import incident_power
    coat_m = [(assemble_surface_mass(space, faces), rs) for faces, rs in main.get("sheets") or []]
    views = None
    t3 = time.time()
    try:                                         # 3-D views (fields3d.py): optional, never fail the run
        from .fields3d import Views
        z_end = main["z2"] + s.gap_mm * 1e-3 if s.ports == 2 else main["z2"]
        views = Views(space, loc, stack, a, b, main["z1"], main["z2"], z_end)
    except Exception as exc:                     # noqa: BLE001
        say(f"Warning: 3-D field views skipped ({exc})")
    t3 = time.time() - t3
    v3 = []
    for f, x in sorted(main["fields"]["solutions"].items()):
        eps = main["eps"](f) if callable(main["eps"]) else main["eps"]
        mu = main["mu"](f) if callable(main["mu"]) else main["mu"]
        tab = np.abs(stack.eps_table_at(f).imag)
        wts = frac * tab[None, :]
        for k, it in enumerate(stack.items):     # a homogenized lattice is lossy in every element (void ones too):
            if it.get("eff") is not None:        # share its loss by the part's material mix, not the element's
                sel = main["in_sample"] & (zc > it["z0"]) & (zc < it["z1"])
                wts[sel] = wts[sel].sum(axis=0)
        tot = wts.sum(axis=1)
        g = dict(groups)
        for i, m in enumerate(stack.materials):
            if tab[i] > 0:
                g[f"material:{m.name}"] = np.where(tot > 0, wts[:, i] / np.where(tot > 0, tot, 1), 0.0)
        rep_f = solution_report(space, x, f, a, b, eps, mu, g, planes, loc, density=views is not None)
        if copies > 1:
            for k in ("absorbed", "electric", "magnetic"):
                rep_f[k] *= copies
            rep_f["groups"] = {k: v * copies for k, v in rep_f["groups"].items()}
        if coat_m:                               # sheet currents of the coatings: P = |E_t|^2 / (2 R_s) over the sheet
            pc = sum(0.5 * float(np.real(np.vdot(x, M @ x))) * float(np.real(1 / complex(rs(f) if callable(rs) else rs)))
                     for M, rs in coat_m) / incident_power(f, a, b) * copies
            rep_f["groups"]["coating"] = pc
            rep_f["absorbed"] += pc
        i = int(np.argmin(np.abs(freqs - f)))
        A = 1 - abs(S[i, 0, 0])**2 - (abs(S[i, 1, 0])**2 if s.ports == 2 else 0)
        rep_f["A_sparams"] = float(A)
        rep_f["peak"] = bool(abs(f - main["fields"]["f_peak"]) < 1)
        dens = rep_f.pop("_density", None)
        if views is not None:
            t0 = time.time()
            try:
                lossy_m = tab > 0
                share = (frac[:, lossy_m].sum(axis=1) / np.maximum(frac.sum(axis=1), 1e-300)) if lossy_m.any() else None
                mixed = None if share is None else (share > 0.02) & (share < 0.98)
                v3.append({"f_ghz": f / 1e9, "peak": rep_f["peak"], "absorbed": rep_f["absorbed"],
                           **views.at(f, x, dens, None if mu is None or np.isscalar(mu) and mu == 1 else mu, mixed)})
            except Exception as exc:             # noqa: BLE001
                say(f"Warning: 3-D field views at {f / 1e9:.2f} GHz skipped ({exc})")
            t3 += time.time() - t0
        out.append(rep_f)
        say(f"Absorbed power at {f / 1e9:.2f} GHz: {rep_f['absorbed']:.4f} of the incident power from the fields "
            f"(1 - |S11|^2 - |S21|^2 = {A:.4f})" + "".join(f"; {k.split(':', 1)[1]} {v:.3f}"
                                                         for k, v in rep_f["groups"].items() if k.startswith("part:") and len(groups) > 1))
    volume = None
    if views is not None and v3:
        homog = [k + 1 for k, it in enumerate(stack.items) if it.get("eff") is not None]
        unres = homog or s.averaging != "conforming" and any(not it["obj"] for it in stack.items)
        meta = views.meta(stack, resolved=not unres)
        if coat_m:
            meta["surface"]["notes"] = list(meta["surface"]["notes"]) + [
                "Conductive coatings absorb in their sheets, which the 3-D density does not show: see the absorbed-power "
                "table (Coating) for their share."]
        meta["homogenized_parts"] = homog
        from .fields3d import at_meta, field_blobs
        meta["at"] = [at_meta(r) for r in v3]
        blobs = views.geometry_blobs()
        for k, r in enumerate(v3):
            blobs += field_blobs(k, r)
        volume = {"meta": meta, "blobs": blobs}
        say(f"3-D field views: {meta['surface']['faces']:,} surface triangles, absorption grid "
            f"{' x '.join(map(str, meta['volume']['n']))}, arrow grid {' x '.join(map(str, meta['vectors']['n']))}, "
            f"{sum(len(r['lines']['n']) for r in v3)} power-flow lines at {len(v3)} frequencies ({t3:.0f} s)")
    return {"planes": {k: {"u": v[0].tolist(), "v": v[1].tolist()} for k, v in planes.items()},
            "z_sample_mm": [main["z1"] * 1e3, main["z2"] * 1e3], "a_mm": s.a_mm, "b_mm": s.b_mm,
            "parts": [{"name": it["part"].name or f"part {k + 1}", "z0_mm": it["z0"] * 1e3, "z1_mm": it["z1"] * 1e3}
                      for k, it in enumerate(stack.items)],
            "at": out, "volume": volume}


def _one_port_eps(parts, stack, main, S, s, thickness, magnetic, notes, report, say):
    """eps_eff from the one-port reflection (short-circuited line method, mu = 1), and the layer list
    for the RCS; (None, None) with a note when the sample is not one full-width non-magnetic layer."""
    freqs, a = s.freqs, s.a_mm * 1e-3
    it = stack.items[0]
    if len(parts) > 1 or not it["lay"]["fills"] or magnetic:
        why = ("a stack of parts" if len(parts) > 1
               else "a magnetic sample (one port cannot separate eps and mu)" if magnetic
               else "an object that does not span the guide opening")
        notes.append(f"One-port run of {why}: S11, return loss and absorption are complete; eps_eff and the "
                     "coated-plate RCS need a single full-width non-magnetic layer (or a two-port run).")
        say("Note: " + notes[-1])
        return None, None
    report(0.9, "eps_eff from the one-port reflection")
    # start on the physical branch: the middle of the Wiener bounds of the meshed solid fraction
    f_s = main["filled"]
    e_s = complex(np.mean([complex(b[1].eps) for b in parts[0].bodies]))
    lo, hi = 1 / (f_s / e_s + (1 - f_s)), f_s * e_s + (1 - f_s)
    eps1 = shorted_eps(freqs, a, S[:, 0, 0], thickness, (lo + hi) / 2)
    bad = int(np.isnan(eps1).sum())
    notes.append("One-port run: the sample sits on a metal short (short-circuited line). eps_eff is the "
                 "non-magnetic permittivity that reproduces S11 (mu = 1 assumed)"
                 + (f"; it has no solution at {bad} of {len(freqs)} frequencies." if bad else "."))
    if bad == len(freqs):
        return None, None
    layers = None if bad else [{"name": parts[0].name or "sample", "thickness_m": thickness, "eps": eps1,
                                "mu": np.ones(len(freqs), complex)}]
    return eps1, layers


def _interp(fx, f, y):
    y = np.asarray(y)
    return np.interp(fx, f, y.real) + 1j * np.interp(fx, f, y.imag)


def _uncertainty(s, hist, S, ports):
    """Mesh-convergence error bars of a run from its adaptive passes, or None when fewer than two were solved.

    S11 .. S22: one bar each (adaptive.error_bars: the change of that S-parameter between the last two passes,
    largest over the solution frequencies, times the factor for the element order; a bound on |dS|, so it holds
    for the real and the imaginary part, and de-embedding, a pure phase, does not change it). R, T, A: per
    frequency, from d|S|^2 <= 2 |S| u + u^2. eps and mu bars are added by the extraction (_extraction_bars).
    They state the discretization error only: not the material data, the geometry, or the ports."""
    from . import adaptive as ad
    bars = ad.error_bars(hist, 4, _order(s))
    if bars is None:
        return None
    u = bars.reshape(2, 2)
    two = ports == 2
    power = lambda col, x: 2 * np.abs(col) * x + x**2                    # noqa: E731
    dR = power(S[:, 0, 0], u[0, 0])
    dT = power(S[:, 1, 0], u[1, 0]) if two else None
    return {"source": "adaptive", "passes": len(hist["passes"]), "converged": bool(hist["converged"]),
            "factor": ad.BAR_FACTOR.get(_order(s), ad.BAR_FACTOR_HIGH),
            "S11": float(u[0, 0]), "S21": float(u[1, 0]) if two else None,
            "S12": float(u[0, 1]) if two else None, "S22": float(u[1, 1]) if two else None,
            "R": dR, "T": dT, "A": dR + (dT if two else 0.0),
            "eps1": None, "eps2": None, "mu1": None, "mu2": None}


def _extraction_bars(fn, args, bars):
    """Error bars of the arrays fn(*args) returns (eps, mu from S-parameters), from the bars of its complex
    arguments: each argument is moved by its bar along the real and the imaginary axis; the two changes add in
    quadrature (a bound for a linear map, whatever the phase of the error), and the arguments add up (worst case).
    Non-linear where the extraction is ill-conditioned (a sample of half a guided wavelength): the bar is large
    there, as the error is."""
    ref = fn(*args)
    out = [np.zeros(len(r)) for r in ref]
    for k, u in enumerate(bars):
        if not u:
            continue
        sq = [np.zeros(len(r)) for r in ref]
        for ph in (1.0, 1j):
            moved = list(args)
            moved[k] = args[k] + u * ph
            with np.errstate(all="ignore"):
                val = fn(*moved)
            for q, v, r in zip(sq, val, ref):
                q += np.abs(np.asarray(v) - r)**2
        for o, q in zip(out, sq):
            o += np.sqrt(q)
    return out


def _bar_text(name, bar, value):
    """'eps_eff +-0.012 (0.31 %)': the largest bar over the band and its size relative to the value there."""
    k = int(np.nanargmax(bar))
    return f"{name} +-{bar[k]:.2g} ({bar[k] / max(abs(value[k]), 1e-12):.2%})"


def run_study(geometry, settings=None, progress=None, cancel=None, log=None):
    """Run every step. `geometry` is triangles (n, 3, 3) in metres (one body of settings.eps_solid,
    placed by settings.placement), or a list of Part (several layers, bodies and materials).
    Uses at most settings.threads CPU cores. Returns a dict (see the module docstring)."""
    s = resolved(settings or StudySettings())
    from .linsolve import out_of_core
    with threads.limit(s.threads) as n, gpu.use(getattr(s, "compute", "auto"), log), \
            out_of_core(getattr(s, "out_of_core", "auto"), log) as ooc:
        if log:
            log(f"Using {n} CPU core{'s' if n > 1 else ''} (MKL PARDISO, BLAS)")
            if gpu.POLICY.mode != "cpu" and gpu.detect()["present"]:
                log("Compute: " + gpu.detect()["text"] + f" Mode: {gpu.POLICY.mode}.")
            if ooc.mode == "on":
                log("Out-of-core factorization on: the matrix factors are kept on disk (less memory, slower)")
        res = _run_study(geometry, s, progress, cancel, log)
        if isinstance(res, dict) and ooc.used:
            res["out_of_core"] = list(ooc.used)
            res.setdefault("notes", []).append(
                f"Out-of-core: {len(ooc.used)} matrix factorization(s) ({ooc.used[0]['unknowns']:,} unknowns, "
                f"{ooc.used[0]['in_core_gb']:.1f} GB in memory) were kept on disk with about {ooc.used[0]['core_gb']:.1f} GB in memory.")
        return res


def _run_study(geometry, s, progress, cancel, log):
    parts = _as_parts(geometry, s)
    say = log or (lambda msg: None)
    report = progress or (lambda frac, msg: None)
    stop = cancel or (lambda: False)
    t0 = time.time()
    a = s.a_mm * 1e-3
    freqs = s.freqs
    nf = len(freqs)
    multi = len(parts) > 1

    def check():
        if stop():
            raise Cancelled()

    if multi and parts[0].air_before_mm:
        say("Note: the air spacer before part 1 is ignored (the air gap to port 1 is set separately).")

    # budget of the progress bar: main sweep, one sweep per layer (stacks), metal-backed check
    probe = [sample_layout((np.subtract(*p.bounds()[::-1])) * 1e3, s, p) for p in parts]
    fills = all(l["fills"] for l in probe)
    one = s.ports == 1
    # a one-port run is itself the full-wave metal-backed case: no separate check, no per-layer runs
    fc = check_frequencies(s) if s.check_metal_backed and fills and not one else np.array([])
    w_main, w_layer, w_check = nf, (0.6 * nf if multi and fills and not one else 0), 0.55 * min(len(fc), 14)
    total = w_main + len(parts) * w_layer + w_check
    edges = np.cumsum([0, w_main] + [w_layer] * (len(parts) if w_layer else 0) + [w_check]) / total * 0.9 + 0.02

    # 1-3. geometry, mesh, two-port sweep of the whole sample ----------------------
    report(0.01, "Voxelizing the shape" + ("s" if multi else ""))
    adapt = bool(getattr(s, "adaptive", False))
    if adapt and mesher(s) != "gmsh":
        say(f"Note: adaptive mesh refinement re-meshes with gmsh: this run uses the {MESHER_NAMES[mesher(s)]} mesh as chosen "
            "and has no mesh error bars (the convergence study gives them).")
        adapt = False
    S, main = _two_port(parts, s, say, report, check, (edges[0], edges[1]), ports=s.ports, fields=True, adapt=adapt)
    stack = main["stack"]
    thickness = main["z2"] - main["z1"]
    say(f"{'One' if one else 'Two'}-port sweep done ({time.time() - t0:.0f} s)")
    notes = []
    if any(main["sym"]):
        notes.append(f"Symmetry: the sample is mirror-symmetric in the guide, so {symmetry_text(main['sym'])} was solved "
                     "(PMC wall on x = a/2, PEC wall on y = b/2 where cut); S, eps_eff and the field maps are those of the "
                     "whole guide.")
    magnetic = stack.magnetic
    unc = _uncertainty(s, main["adaptive"], S, s.ports) if main["adaptive"] else None

    fields = None
    if main["fields"]:
        report(edges[1], "Field and absorbed-power maps")
        fields = _field_report(main, s, S, say)

    # 4. homogenization: NRW of the sample, or of each layer on its own ------------
    eps1 = eps2 = mu1 = mu2 = eps1_nrw = eps1_gap = None
    layers = None
    if one:
        eps1, layers = _one_port_eps(parts, stack, main, S, s, thickness, magnetic, notes, report, say)
        if unc and eps1 is not None and np.all(np.isfinite(eps1)):
            unc["eps1"] = _extraction_bars(lambda g: (shorted_eps(freqs, a, g, thickness, eps1[0]),), [S[:, 0, 0]],
                                           [unc["S11"]])[0]
    elif fills:
        nrw_kw = dict(d=thickness, inv_lc2=1 / (2 * a)**2, magnetic=magnetic)
        if not multi:
            report(edges[1], "NRW extraction")
            eps1, mu1, eps1_nrw, n_branch = extract(freqs, S[:, 0, 0], S[:, 1, 0], **nrw_kw)
            eps2, mu2, _, _ = extract(freqs, S[:, 1, 1], S[:, 0, 1], **nrw_kw)
            _extraction_notes(eps1, eps1_nrw, n_branch, magnetic, notes, say)
            if unc:
                fn = lambda r, t: extract(freqs, r, t, **nrw_kw)[:2]                 # noqa: E731
                unc["eps1"], m1 = _extraction_bars(fn, [S[:, 0, 0], S[:, 1, 0]], [unc["S11"], unc["S21"]])
                unc["eps2"], m2 = _extraction_bars(fn, [S[:, 1, 1], S[:, 0, 1]], [unc["S22"], unc["S12"]])
                if magnetic:
                    unc["mu1"], unc["mu2"] = m1, m2
            layers = [{"name": parts[0].name or "sample", "thickness_m": thickness, "eps": eps1, "mu": mu1}]
            it = stack.items[0]
            if it["obj"] and min(it["lay"]["cover"]) < 0.999:
                notes.append(f"The object covers {it['lay']['cover'][0]:.1%} x {it['lay']['cover'][1]:.1%} of the opening; "
                             "the air gaps at the walls lower eps_eff, as they do in a real measurement.")
            gx, gy = (float(v) * 1e-3 for v in getattr(s, "side_gap_mm", (0.0, 0.0)))
            if not it["obj"] and (gx > 0 or gy > 0) and not magnetic:
                eps1_gap = gap_correct(eps1, a, s.b_mm * 1e-3, gx, gy, freqs=freqs)
                mid = nf // 2
                notes.append(f"Side gaps {gx * 1e3:g} / {gy * 1e3:g} mm per side (x / y walls): eps_eff {eps1[mid]:.3f} is what a "
                             f"measurement would give; the air-gap correction (exact transverse resonance for the y gaps, TE10-weighted for the x gaps) gives "
                             f"{eps1_gap[mid]:.3f} at {freqs[mid] / 1e9:.2f} GHz for the sample itself.")
        else:
            layers = []
            for k, (part, it) in enumerate(zip(parts, stack.items)):
                if k and part.air_before_mm:
                    layers.append({"name": "air spacer", "thickness_m": part.air_before_mm * 1e-3,
                                   "eps": np.ones(nf, complex), "mu": np.ones(nf, complex)})
                lone = Part(part.bodies, part.placement, part.fit, part.cells_thick, part.fill, 0.0, part.name)
                label = f" (layer {k + 1}/{len(parts)})"
                Sk, _ = _two_port([lone], s, lambda m: None, report, check, (edges[1 + k], edges[2 + k]), label)
                report(edges[2 + k], f"NRW extraction{label}")
                # a layer without magnetic material has mu_eff = 1 (sub-wavelength dielectric structure)
                mag_k = any(complex(m.mu) != 1 or m.models.get("mu") for m in part.materials)
                ek, mk, _, _ = extract(freqs, Sk[:, 0, 0], Sk[:, 1, 0], d=it["t"], inv_lc2=1 / (2 * a)**2, magnetic=mag_k)
                layers.append({"name": part.name or f"part {k + 1}", "thickness_m": it["t"], "eps": ek, "mu": mk})
                mid = nf // 2
                say(f"Layer {k + 1}{f' ({part.name})' if part.name else ''}: eps_eff {ek[mid]:.3f}"
                    + (f", mu_eff {mk[mid]:.3f}" if mag_k else "") + f" at {freqs[mid] / 1e9:.2f} GHz")
            notes.append("Each layer was homogenized on its own (NRW of that layer alone in the guide); "
                         "the RCS uses these layers as a stack, and the metal-backed check tests that model "
                         "against the full-wave stack.")
    else:
        bad = [k + 1 for k, l in enumerate(probe) if not l["fills"]]
        notes.append(("Part " + ", ".join(map(str, bad)) + " does" if multi else "The object does")
                     + " not span the guide opening, so the sample is not a slab: eps_eff (NRW), the metal-backed "
                       "check and the coated-plate RCS are not computed. S-parameters and R/T/A are complete.")
        say("Note: " + notes[-1])

    if unc:
        txt = ", ".join(f"{k} +-{unc[k]:.2g}" for k in ("S11", "S21", "S12", "S22") if unc[k] is not None)
        ext = [_bar_text(n, unc[k], v) for n, k, v in (("eps_eff", "eps1", eps1), ("mu_eff", "mu1", mu1))
               if unc[k] is not None and np.isfinite(unc[k]).any()]
        say(f"Mesh error bars (change over the last two adaptive passes x {unc['factor']:g}): {txt}"
            + (f"; {', '.join(ext)} at most over the band" if ext else "")
            + ("" if unc["converged"] else "; the refinement did not reach its target, so the bars are wide"))
    elif adapt:
        say("Note: no mesh error bars: only one adaptive pass was solved.")

    # 5. metal-backed check ----------------------------------------------------------
    check_data = None
    if len(fc):
        start = edges[-2]
        report(start, "Meshing the metal-backed check")
        b = s.b_mm * 1e-3
        sym = main.get("sym", (False, False))
        mesh_b, in_b, labels_b = _mesh_stack(stack, s, a / 2 if sym[0] else a, b / 2 if sym[1] else b, main["z2"])
        _, eps_b, mu_b = _material_tensors(stack, mesh_b, in_b, s, labels_b)
        wg_b = make_waveguide(mesh_b, eps_b, mu_b, s, terminate="short", sheets=coating_sheets(stack, mesh_b, labels_b),
                              walls=(main["z1"], main["z2"]), symmetry=sym)
        beta = _propagation_constant((2 * np.pi * fc / C0)**2 - (np.pi / a)**2)
        from .fastsweep import adaptive_sweep

        def solve_b(f):
            check()
            return np.array([wg_b.solve(f)[0]])
        n_max = min(len(fc), 24)
        vals, info_b = adaptive_sweep(solve_b, fc, tol=getattr(s, "sweep_tol", 5e-4), max_solves=n_max,
                                      progress=lambda k, msg: report(start + (edges[-1] - start) * min(k / 14, 0.98),
                                                                     f"Metal-backed check: solve {k + 1} at {msg}"))
        g = vals[:, 0]
        wg_b.release()
        say(f"Metal-backed check: {info_b['solves']} FEM solves for {len(fc)} points (rational interpolation, "
            f"estimated |dGamma| {info_b['error']:.1e}{'' if info_b['converged'] else ', not converged'})")
        g_fem = g * np.exp(2j * air_line_beta(s, fc, say, " (check)", main["mesh"], sym=main.get("sym", (False, False))) * main["z1"])
        bounce = np.degrees(np.arcsin(C0 / fc / (2 * a)))
        model = [(_interp(fc, freqs, L["eps"]), _interp(fc, freqs, L["mu"]), L["thickness_m"]) for L in layers]
        g_model = multilayer_metal_backed_reflection(fc, model, bounce[:, None], "TE")[:, 0]
        check_data = {"freqs": fc, "gamma_fem": g_fem, "gamma_model": g_model, "bounce_deg": bounce}
        say(f"Metal-backed check: max |dGamma| = {np.abs(g_fem - g_model).max():.4f}")

    # 6. RCS --------------------------------------------------------------------------
    rcs = None
    if layers is not None:
        report(0.98, "Computing RCS (physical optics)")
        lx, ly = s.panel_mm[0] * 1e-3, s.panel_mm[1] * 1e-3
        stack_f = [(L["eps"], L["mu"], L["thickness_m"]) for L in layers]
        bare0 = plate_rcs(freqs, lx, ly, 0.0)[:, 0]
        gamma0 = multilayer_metal_backed_reflection(freqs, stack_f, 0.0, "TE")[:, 0]
        coated0 = bare0 * np.abs(gamma0)**2
        angles = np.linspace(-s.rcs_angle_max, s.rcs_angle_max, s.rcs_angle_points)
        patterns = {}
        for fg in s.patterns():
            at = [(_interp(fg * 1e9, freqs, e), _interp(fg * 1e9, freqs, m), d) for e, m, d in stack_f]
            bare = plate_rcs(fg * 1e9, lx, ly, angles)
            te = bare * np.abs(multilayer_metal_backed_reflection(fg * 1e9, at, angles, "TE"))**2
            tm = bare * np.abs(multilayer_metal_backed_reflection(fg * 1e9, at, angles, "TM"))**2
            patterns[float(fg)] = {"bare": bare[0], "te": te[0], "tm": tm[0]}
        rcs = {"bare": bare0, "coated": coated0, "gamma": gamma0,
               "reduction_db": dbsm(coated0) - dbsm(bare0), "angles": angles, "patterns": patterns}

    # 7. validity of the effective-medium description, Kramers-Kronig consistency ---------
    validity = kk = None
    if eps1 is not None and np.all(np.isfinite(eps1)):
        from . import dispersion, validity as vmod
        it0 = stack.items[0]
        periodic = not it0["obj"] and not multi
        cell = it0["cell"]
        validity = vmod.check(freqs, S, eps1, thickness, cell[2], max(cell[0], cell[1]), a=a, mu=mu1 if magnetic else None,
                              eps2=eps2, magnetic=magnetic, periodic=periodic)
        say(f"Effective-medium check: {validity['verdict']}" + (f" ({'; '.join(validity['reasons'])})" if validity["reasons"] else ""))
        kp = float(max(np.max(validity["kp_z"]), np.max(validity["kp_t"])))
        if periodic and it0["eff"] is not None and kp >= vmod.KP_OK:
            notes.append(f"Warning: the conforming model replaces the lattice by the quasi-static eps/mu tensor of its unit "
                         f"cell (exact walls), which holds while the cell is small against the wavelength in it; here the "
                         f"cell is up to {kp:.2f} rad of phase (k p, limit {vmod.KP_OK:g}), so spatial dispersion is missing "
                         "from these S-parameters. Run the anisotropic sub-cell averaging model (the lattice itself is then "
                         "solved full-wave) or a plane-wave run, and compare.")
            say(notes[-1])
        try:
            kk = dispersion.kk_check(freqs, eps1)
            say(f"Kramers-Kronig check of eps_eff: {kk['verdict']} (eps' from eps'' within {kk['rms_rel_kk']:.1%} rms; "
                f"causal fit {kk['causal_describe']}, {kk['causal_rms_rel']:.1%} rms)")
        except Exception as exc:                               # a fit can fail on odd data; not fatal
            say(f"Kramers-Kronig check skipped: {exc}")

    # Hashin-Shtrikman bounds: a two-phase sample (one material in air)
    single = not multi and len(parts[0].bodies) == 1 and parts[0].fill.key == AIR.key
    hs = hashin_shtrikman(main["filled"], complex(parts[0].bodies[0][1].eps)) if single else None
    table = power_table(freqs, S, eps_eff=eps1, ports=s.ports)
    elapsed = time.time() - t0
    report(1.0, f"Done in {elapsed:.0f} s")
    say(f"Done in {elapsed:.0f} s")
    it0 = stack.items[0]
    infos = [i for it in stack.items for i in it["infos"]]
    part_rows = [{"name": p.name or f"part {k + 1}", "placement": p.placement, "fit": p.fit, "cells_thick": p.cells_thick,
                  "thickness_m": it["t"], "z0_m": it["z0"] - main["z1"], "cell_m": it["cell"], "cover": it["lay"]["cover"],
                  "fills": it["lay"]["fills"], "size_mm": it["lay"]["size"], "fill": p.fill.name,
                  "air_before_mm": p.air_before_mm if k else 0.0,
                  "bodies": [{"material": m.name, "triangles": i["triangles"], "watertight": i["watertight"]}
                             for (_, m), i in zip(p.bodies, it["infos"])]}
                 for k, (p, it) in enumerate(zip(parts, stack.items))]
    return {
        "settings": s,
        "freqs": freqs, "S": S, "table": table,
        "eps1": eps1, "eps2": eps2, "mu1": mu1 if magnetic else None, "mu2": mu2 if magnetic else None,
        "eps1_nrw": eps1_nrw if eps1_nrw is not None and eps1 is not None and np.nanmax(np.abs(eps1_nrw - eps1)) > 1e-6 else None,
        "eps1_gap": eps1_gap,
        "hs": hs, "filled": main["filled"],
        "cell_m": it0["cell"], "thickness_m": thickness, "triangles": sum(i["triangles"] for i in infos),
        "solid_fraction_stl": float(sum(i["surface_fraction"] for i in it0["infos"])) if not multi else main["filled"],
        "watertight": all(i["watertight"] for i in infos),
        "placement": parts[0].placement if not multi else "stack", "layout": it0["lay"], "notes": notes,
        "materials": [m.to_dict() for m in stack.materials], "material_fractions": main["fractions"],
        "parts": part_rows, "layers": layers, "magnetic": magnetic,
        "unknowns": main["unknowns"], "tets": len(main["mesh"].tets), "elapsed_s": elapsed,
        "symmetry": {"x": bool(main["sym"][0]), "y": bool(main["sym"][1]), "copies": 2 ** sum(main["sym"]),
                     "text": symmetry_text(main["sym"])},
        "mesher": mesher(s), "mesher_name": MESHER_NAMES[mesher(s)], "elements": element_word(main["mesh"]),
        "walls": main["walls"], "port2_solved": s.ports == 2,
        "adaptive": main["adaptive"], "uncertainty": unc, "compute": gpu.summary(), "rcs": rcs, "check": check_data, "ports": s.ports, "sweep": main["sweep"], "fields": fields,
        "port_modes": _mode_report(main["port_modes"]), "gap_mm": s.gap_mm, "resolution": main["resolution"],
        "validity": validity, "kk": kk, "sv_per_m": _interface_density(parts) if single and parts[0].placement != "object" else None,
        "eps_solid": complex(parts[0].bodies[0][1].eps) if single else None,
    }
