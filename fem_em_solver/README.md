# femsolver: a 3-D frequency-domain FEM solver for Maxwell's equations

A finite element solver for the vector wave equation, written in
Python/NumPy/SciPy with Intel MKL PARDISO. It solves:

- **Two-port rectangular waveguide S-parameters** with modal wave ports, e.g. a
  material sample in WR-90 across X-band. This is the simulated counterpart of a
  waveguide VNA measurement, and the output feeds directly into NRW extraction.
- **Resonant modes of closed PEC cavities**, and the **Bloch band structure** of periodic cells.
- **Metal-backed absorber design** from the TPMS design law, with angle × frequency maps.

Features: first-, second- and third-order Nédélec edge elements, curved (second-order geometry)
tetrahedra, multi-mode ports,
full 2×2 S-matrices with Touchstone export, dispersive and anisotropic
materials, factorization reuse across frequency sweeps, gmsh meshes of CAD
samples, lattice samples from unit cells or TPMS formulas, and whole objects
from any mesh or CAD file (STL, OBJ, PLY, OFF, 3MF, GLB, STEP, IGES), with any number
of materials (complex ε and μ) as stacked parts, bodies and fills. Every piece is
checked against exact solutions (see *Verification*).

## Quick start

```bash
pip install -r requirements.txt
python tests/test_solver.py          # core verification, ~15 s
python tests/test_nrw_roundtrip.py   # FEM -> nrw_conductivity.nrw() -> same eps, mu
python tests/test_geometry.py        # gmsh meshes + implicit (TPMS) materials
python tests/test_shapes.py          # file formats, open meshes, whole-object placement
python tests/test_multimaterial.py   # magnetic layers, stacks, multi-body parts, fill materials
python tests/test_conforming.py      # level-set cut meshes, unit-cell homogenization, conforming studies
python tests/test_highorder.py       # order-3 elements, curved tets (CAD mid-nodes, cut surfaces lifted onto an STL)
python tests/test_bands.py           # Bloch band structure vs folded light lines and a 1-D crystal
python tests/test_absorber.py        # stack reflection, absorber optimizer, angle maps
python tests/test_rcs.py             # metal-backed reflection and plate RCS
python examples/waveguide_slab.py    # X-band sweep of a slab, FEM vs exact
python examples/cavity_modes.py      # cavity resonances + mode plots
python examples/convergence.py       # error vs mesh size: h^2 (order 1), h^4 (order 2)
python examples/multimode_ports.py   # why ports near a sample need several modes
python examples/tpms_sample.py       # gyroid lattice in WR-90 -> S-params -> NRW eps_eff
python examples/stl_lattice_sample.py  # unit cell (e.g. nTop) or whole object in WR-90 -> results/<LABEL>/: S, R/T/A, eps_eff, RCS
python examples/power_balance.py some.s2p  # linear R, T, A, A_eff, |S|, SE from ANY .s2p (FEM or VNA)
python examples/compare_s2p.py ref.s2p other.s2p --labels ref,other  # overlay + differences + xlsx
```

For a graphical interface to all of this, see **ShapeSpro** (`../ShapeSpro`).

Mesh noise: re-meshing the same sample changes |S| by ~3e-3 and ε_eff by
~0.2% (A by ~1e-3). Treat differences smaller than that as "the same result".

Plots go to `examples/out/`.

```python
import numpy as np
from femsolver import RectWaveguide, box_mesh, grid_coords
a, b = 22.86e-3, 10.16e-3
h = a / 10
mesh = box_mesh(grid_coords([0, a], h), grid_coords([0, b], h),
                grid_coords([0, 15e-3, 20e-3, 35e-3], h))      # breakpoints = interfaces
in_slab = (mesh.centroids[:, 2] > 15e-3) & (mesh.centroids[:, 2] < 20e-3)
wg = RectWaveguide(mesh, eps_r=np.where(in_slab, 6 - 1.5j, 1.0), order=2)
freqs = np.linspace(8.2e9, 12.4e9, 22)
s11, s21 = wg.sweep(freqs)               # ~0.5 s per frequency
S = wg.sweep_sparams(freqs)              # (n, 2, 2): S11 S12 / S21 S22, both ports excited
```

`femsolver.waveguide.deembed` moves the reference planes onto the sample faces,
and `write_touchstone` writes an `.s2p` that `nrw_conductivity.py` reads directly.

`eps_r` / `mu_r` can be scalars, per-tet arrays, or functions of frequency
(`eps_r=lambda f: ...`) for dispersive materials.

Conventions: SI units, time dependence `e^{+jωt}`, lossy materials
`ε_r = ε' − jε''`, z along the guide, broad wall along x. S-parameters are
referenced to the port planes (the mesh ends), the same as `nrw()` with `L1`/`L2` set.

## Element order

`StudySettings(order=1..3)`: first-kind Nédélec elements; higher orders let denser layers and air use far
larger elements (`study.PPW`, `study.AIR_SCALE`).

| Exact slab (ε 6−1.5j, μ 1.4−0.3j), h = a/10 | Unknowns | \|ΔS\| |
|---|---|---|
| Order 1 | 4k | 5.3e-2 |
| Order 2 | 23k | 1.0e-3 |
| Order 3 | 69k | 9.8e-6 |

**Lattice accuracy.** On a lossy sphere lattice (ε 8−4j) the averaging path converges
to the conforming reference from above:

| Voxel path (ShapeSpro) | ε_eff | vs reference |
|---|---|---|
| Order 1, 4 / 6 / 8 elements per cell | 1.986−0.334j / 1.893−0.250j / 1.852−0.217j | ε′ +13 / +8 / +6 % |
| Order 2, 4 / 6 elements per cell | 1.853−0.226j / 1.800−0.180j | ε′ +6 / +3 % |
| Reference: exact spheres, conforming curved mesh | 1.752−0.143j | (h 0.5 → 0.35 mm: −0.6 %) |

## Conforming meshes (exact walls)

Material model **Conforming mesh** (`StudySettings(averaging="conforming")`) removes the
sub-cell averaging error. The meshes come from level-set cutting (`femsolver/conform.py`):
a signed distance of each body is computed from its voxels, and every element the
surface passes through is split along it, so element faces follow the walls (exactly
conforming, no hanging faces). This works for any imported shape: STL, OBJ, 3MF or STEP,
open meshes, tiled or clipped.

- **Lattices (periodic parts): conforming unit-cell homogenization** (`femsolver/cellhom.py`).
  One unit cell is meshed conformingly (elements ~1/5 of the wall thickness) and the
  periodic quasi-static cell problem gives the exact effective ε and μ tensors of the real
  geometry. The part is then a homogeneous anisotropic slab in the waveguide, meshed by the
  wavelength. This is fast (the cell solve takes ~10–30 s) and valid while the cell is well below
  the wavelength.
- **Whole objects:** the waveguide mesh is cut along the object's surface, with elements
  refined near it, and solved full-wave. Use element order 2: larger high-order
  elements represent a curved surface too coarsely.

Why not mesh the whole tiled lattice? The nTop gyroid's walls are 0.256 mm thick and need
~0.12 mm elements; one cell is ~96k elements, but the WR-90 sample (~76 cells) would be
~7 million, beyond 16 GB of RAM. The unit cell holds all the information.

| Check | Result |
|---|---|
| Laminate (layers thinner than anything), cell homogenization | arithmetic and harmonic means exact (1e-9) |
| Sphere lattice ε 8−4j: cell homogenization vs full-wave conforming curved reference | 1.748−0.135j vs 1.752−0.143j (0.2 % in ε′); voxel order 1 Medium: 1.893−0.250j |
| Periodic part in a study: NRW of the full-wave run vs the cell tensor | equal to 0.1 %, metal-backed check \|ΔΓ\| 0.0000 |
| Cut mesh of a sphere | conforming (no hanging faces), volume conserved to 1e-16 |
| Centred block / sphere objects, ε 8−4j (order 2) | \|ΔS\| 0.0022 / 0.0037 vs references (averaging order 2: 0.0092 / 0.0050), at 4–12× the unknowns |

**nTop gyroid (29.9 % solid), conforming unit cell**, compared with the averaging path:

| | Conforming cell (reference) | Averaging, order 1 Medium | Averaging, order 2 Medium |
|---|---|---|---|
| PLA (2.7 − 0.03j) | **1.419 − 0.0067j** | 1.427 − 0.0084j | 1.415 − 0.0066j |
| Carbon PLA (8 − 4j) | **2.538 − 0.819j** | 2.548 − 0.807j | 2.482 − 0.756j |

The averaging path is within about ±2–3 % but in a geometry- and material-dependent
direction. For lattices, use the conforming model with order 2 or 3. (Order 1 adds its own
loss artefact even on a homogeneous slab: PLA ε″ 0.0082 instead of 0.0067.)

## One-port (metal-backed) waveguide studies

`StudySettings(ports=1)` closes the guide with a PEC short right behind the last part.
- **The run:** a one-port, short-circuited-line simulation of a metal-backed sample. Port 1
  faces the material, and S₁₁ is moved to the sample's front face.
- **Results:** S₂₁ = S₁₂ = S₂₂ = 0, T = 0 and A = 1 − |S₁₁|².
- **ε<sub>eff</sub>:** `nrw.shorted_eps` solves the exact shorted-layer reflection
  (`waveguide.shorted_layer_reflection`) for a non-magnetic ε<sub>eff</sub>. It uses Newton's
  method per frequency, each started from the previous root, and rejects active or
  non-converged points. That ε<sub>eff</sub> feeds the coated-plate RCS.
- **Outputs:** a Touchstone `.s1p`, and the workbook and figure show the one-port quantities.

Check: a 3 mm block, ε = 4 − 0.4j, order 2, matches the exact S₁₁ to 0.0009 and gives back
ε = 3.999 − 0.400j (`tests/test_oneport.py`).

## Physics and accuracy tools

All of these work on any waveguide study (`run_study`), and most also work on its saved outputs.

**Dispersive materials** (`dispersion.py`): `Material(..., model=...)` holds a causal ε(f) and/or μ(f).
- **Models:** Debye (any number of poles), Cole–Cole, Lorentz, Drude, plus a conductivity term
  −jσ/ωε₀, or a measured table.
- **Fitting:** `fit()` fits one model and `best_fit()` picks the simplest model within 1 % of the
  best one.
- **Kramers–Kronig check:** `kk_check()` predicts ε′ from ε″ with the singly subtractive KK
  relation. It uses the data inside the band and causal-fit tails outside, so a NRW branch jump
  or a calibration error shows up.
- **In a study:** the waveguide assembles the material at each frequency. Sub-cell averaging
  keeps the sampled geometry and recomputes only the tensors (`materials.subcell_eval`).
  Homogenized lattices solve their conforming cell at the band edges and centre (one mesh) and
  interpolate in between.

**Fast frequency sweep** (`fastsweep.py`, `StudySettings(fast_sweep=True)`):
- It solves at 5 frequencies, fits AAA rational interpolants and adds the frequency where
  successive fits disagree most.
- It stops when two successive fits agree within `sweep_tol` (default |ΔS| < 5e-4).
- A 201-point WR-90 sweep takes 10–12 FEM solves.

**Fields and absorbed power** (`fields.py`, `field_maps=True`):
- **Maps:** |E| and absorbed-power density on the E-plane, H-plane and mid-sample cross-section,
  at the band edges, centre and peak absorption. They are written to `fields.json`.
- **Power by part and material:** the absorbed power per part and per material, integrated
  exactly element by element (element mass matrices with the loss tensors −Im ε and Im μ⁻¹).
- **Check:** the absorbed powers sum to 1 − |S₁₁|² − |S₂₁|².

**Effective-medium validity** (`validity.py`), checked per frequency:
- **Phase per cell:** k·p. It is valid below 1 rad; a 2.47 mm gyroid at k·p = 1.0 matched its
  full-wave check within 1 %.
- **Apparent permeability:** |μ_app − 1| from an unconstrained NRW of a non-magnetic sample
  (spatial dispersion).
- **Port asymmetry:** port 1 vs port 2 ε.
- **Sample thickness:** d/λg, for the NRW branch choice.
- **Passivity** of the extracted values.

**Mesh convergence** (`convergence.py`, `convergence=True`):
- It runs Coarse / Medium / Fine, with the air elements refined by the same ratio.
- It reports the observed order, a Richardson-extrapolated curve and Roache's GCI error band on
  the Fine result.
- If the observed order is above 2 × element order, the nominal order is used, which is
  conservative.

**Tolerance analysis** (`tolerance.py`) is a Monte Carlo on the homogenized sample through exact
fixture models. It varies:
- the solid's ε′ and loss tangent, through the lattice's fixed position ζ between the Wiener
  bounds;
- the wall thickness (solid fraction + S<sub>v</sub>·dt/2);
- the sample thickness;
- air gaps to the guide walls (series along E, field-weighted parallel across it).

It returns 5–95 % bands and a one-at-a-time sensitivity ranking.

**Other fixtures** (`fixtures.py`): the run's ε<sub>eff</sub> and μ<sub>eff</sub> in:
- WR-187 … WR-28 waveguides;
- GPC-14, APC-7/N and 3.5 mm coaxial airlines (TEM);
- free space at any angle (TE/TM), with or without a metal plate behind.

Outside the run's band it uses a causal fit, flagged, and it warns about higher-order modes and
large cells.

**Free-space ε from plane-wave runs:** a free-standing Floquet run at 0° also gives ε (and μ) by
NRW with no cutoff (`eps_fs`).

**Design-law error bars and active learning** (`learn.py`):
- **Error bar:** `DesignLaw.predict` returns a 1σ relative error per axis. It is the kernel RMS of
  the training errors near the features, scaled by the leave-one-family-out ratio, and it grows
  outside the fitted ranges.
- **Your own cell solves:** `cell_solve()` (conforming cell homogenization) rows passed to
  `set_user_rows()` correct the law locally and shrink the error bar.
- **Where to solve next:** `suggest()` ranks cells by uncertainty.
- The training errors are in `data/zeta_law_residuals.json` (`build_residuals`).
- **Refit:** `refit(out_dir, user_rows, validate=True, weight=5)` fits a new law on
  `data/tpms_dataset.csv` (a copy of the 567-row dataset) plus the user's cell solves (weighted).
  It optionally validates leave-one-family-out, writes a candidate law with its error model, and
  compares it with the current law. `install()` makes it active and keeps the old law.
  From the command line:
  `python -m femsolver.learn refit --out DIR [--user rows.json] [--no-validate] [--iterations N]`
  (prints `PROGRESS` / `LOG` lines, then `DONE` or `FAILED`).

Checks are in `tests/test_physics.py`.

## Floquet ports: infinite arrays under a plane wave

`femsolver/floquet.py` solves **one unit cell of an infinite periodic array** (an absorber, lattice
or metasurface) under a **plane wave at any angle and polarization**. This is the case that
free-space and arch (NRL) measurements represent, and it needs no waveguide and no
homogenization.

- **Bloch-periodic side walls.** On a structured periodic mesh, the unknowns on the x = dx and
  y = dy faces are eliminated: E(x + dx) = E(x)·e^(−j kx0 dx), with kx0 = k0 sin θ cos φ, and the
  same in y. The reduced system Qᴴ A Q is complex and non-symmetric at oblique incidence.
- **Floquet ports** at z_min and z_max. These carry the TE and TM harmonics (m, n) with
  kt = (kx0 + 2πm/dx, ky0 + 2πn/dy) and kz = √(k0² − |kt|²).
  - The lowest `orders` harmonics of both polarizations are treated exactly, and the rest
    with j·k0, like the multi-mode waveguide ports.
  - Grating lobes (propagating orders other than (0,0)) are included in R and T.
- **Backing:** z_max can be a **metal plate** (`terminate="short"`), for a metal-backed absorber.
- **Outputs:** for TE and TM incidence, the complex (0,0) reflection and transmission at the
  array faces, plus R, T and A summed over all propagating orders.

| Check (order 2, `tests/test_floquet.py`) | Result |
|---|---|
| Lossy slab ε = 4 − 0.4j, θ = 0 / 30 / 60°, TE and TM, vs transfer matrix | r, t equal to 4 decimals; cross-polarization < 10⁻⁵ |
| Metal-backed magnetic slab ε = 6 − 1.5j, μ = 2 − j at (θ, φ) = (45°, 45°) and (70°, 20°) | r equal to 4 decimals |
| Lossless grating, period 1.5 λ, (θ, φ) = (25°, 30°): 6 propagating orders | R + T = 1 to 5·10⁻⁵; 5 % of the power in diffracted orders |
| Cubic sphere lattice, normal incidence | TE = TM to 4·10⁻⁴ (symmetry) |

**Lattice study.** `floquet_study(parts, settings, angles_deg, phi_deg, backing)` voxelizes the
unit cell, puts the parts on a periodic mesh with anisotropic sub-cell averaging, and sweeps
angles × frequencies × both polarizations. One symbolic factorization is reused for every angle.
- `write_floquet_outputs` writes a CSV, a JSON and a figure.
- `examples/floquet_absorber.py` runs it from the command line:

      python examples/floquet_absorber.py "ShapeSpro/examples/n top gyroid_30k.stl" --eps 8-4j --cells 2

The unit cell is small, so Coarse / Medium / Fine use 6 / 8 / 12 elements across it. Sub-cell
averaging converges slowly. Results for the nTop gyroid in carbon PLA (2 cells, metal-backed,
normal incidence, 8.2 GHz, order 2):

| Elements per cell | 6 | 8 | 12 | Conforming cell → homogenized slab |
|---|---|---|---|---|
| Reflectance | 0.377 | 0.370 | 0.361 | 0.337 |

Use Fine for final numbers. Medium takes about 10 s per angle and frequency. The remaining few
percent is plausibly the cell's size relative to the wavelength (about λ/6 in the material),
which the homogenized slab ignores. Oblique incidence follows the homogenized slab's trend: at
60° TE absorbs more and TM less.

## Third-order and curved elements

**Order 3** (`elements.py`, `space.py`): the complete cubic Nédélec space, 45 functions per tet,
hierarchical on top of order 2 (orders 1 to 3 share one numbering, so an order-3 solution
contains the lower ones). Per edge it adds the gradient of λ<sub>a</sub>λ<sub>b</sub>(λ<sub>b</sub> − λ<sub>a</sub>);
per face, the gradient of the face bubble λ<sub>i</sub>λ<sub>j</sub>λ<sub>k</sub> and three rotational bubbles;
inside each tet, three interior bubbles. The rotational bubbles are chosen once, by vertex role,
for linear independence, so neighbouring elements always share the same functions.
The discrete gradient stays exact (cavity and band solvers keep their null-space removal), and
waveguide, Floquet, cavity and band solvers all take `order=3`. A lossy slab in WR-90 at
order 3 is 100× more accurate than at order 2 with fewer unknowns (\|ΔS\| 2e-5 at 18k unknowns,
vs 2.7e-3 at 21k).

**Curved tets** (`TetMesh.set_midpoints`, `elements.curved_tet_matrices`): edges may carry a
mid-node off the chord, which makes their tets 10-node quadratic elements. They are integrated
by Gauss quadrature through the quadratic map with the covariant Piola transform
(N = J<sup>−T</sup>N̂, curl N = J curl N̂ / det J); straight tets keep the exact closed form. Two sources:

- **CAD geometry** (`gmsh_io.occ_mesh`, `waveguide_with_sample(curved=True)`): gmsh second-order
  meshes put the mid-nodes on the true surfaces.
- **Cut meshes of objects** (`curving.curve_interfaces`): the level-set cut surface is lifted onto
  the object's own triangles. Interface vertices move to the closest surface point and interface
  edges get a mid-node on it. Every move is limited and checked so no element folds.
  `study.py` does this for objects with the conforming material model at order ≥ 2 on the
  built-in solver (`StudySettings.curved`, on by default).

The faceting error of straight elements does not shrink with element order, but curved elements
remove it:

| Case | Straight | Curved |
|---|---|---|
| Rod-loaded cylindrical cavity, TM010 (exact Bessel solution), gmsh mesh h = 2 mm | 8.1e-3 | 4.5e-5 |
| Same rod, level-set cut mesh lifted onto an STL of the rod, h = 1.6 mm | 7.3e-3 | 1.2e-3 |
| Dielectric sphere (ε 6 − 0.6j) in WR-90, Coarse vs a Medium curved reference, max \|ΔS\| | 2.7e-2 | 5.0e-3 |

## Band structure (Bloch modes)

`bandstructure.py` finds the photonic bands f<sub>n</sub>(k) of one periodic cell: the curl-curl
eigenproblem with Bloch-periodic walls in x, y and z (DOFs on the max faces eliminated with their
phases). The gradient null space is removed with a Lagrange multiplier on Bloch-periodic potentials,
as in `eigen.py`. Shift-invert about a small negative shift returns the lowest bands. The ordering
is computed once and only the numeric factorization is redone per wavevector. At Γ one redundant
constraint row is freed.

- `BlochCell(mesh, eps, mu, order)`, `band_structure(cell, "G-Z" | "Z-G-X-M-G-R", n_k, n_bands)`.
- Each mode also carries its polarization and its **plane-wave content**: the fraction of its energy
  in the specular harmonic, i.e. how strongly a normally incident wave excites it. Degenerate modes
  are rotated to separate the polarizations.
- `homogenization_limits`: along Γ–Z, the band a y-polarized wave excites as an effective index
  n(f) = c k / 2πf. Gives its long-wavelength value (ε<sub>eff</sub> = n₀²), the frequencies where n departs
  from n₀ by 1 % and 5 % (spatial dispersion), and the stop band at the zone edge.
- `lattice_cell(part, settings, epc)`: the cell of a study `Part` on a structured mesh with
  anisotropic sub-cell averaging (lossless: ε′, μ′; dispersive materials at the band centre).

Checks: a homogeneous cell gives the folded light lines (order 3: within 2.5e-5). A 1-D crystal
(ε 9 / 1) gives the exact Bloch dispersion: stop band 10.8372–17.8625 GHz vs exact
10.8372–17.8626, and ε<sub>eff</sub> 5.005 vs 5. The nTop PLA gyroid gives ε<sub>eff</sub> 1.417 from the band
slope vs 1.419 from the conforming cell. Its first stop band along z is at about 50 GHz, so it is
homogeneous within 1 % across X band. Cost: about 1.4 s per wavevector at 6 elements per side
(order 2, 8k unknowns).

## Absorber design and angle maps

`absorber.py`:

- `stack_reflection(freqs, layers, theta, pol, incidence, a, backed)`: transfer matrices for
  uniaxial layers (ε<sub>t</sub>, ε<sub>z</sub>, μ). Metal-backed or free-standing; a plane wave in free space
  (TE/TM at θ) or TE10 in a guide of width a. Identical to `floquet.slab_rt` and
  `shorted_layer_reflection` to 1e-12.
- `angle_map(freqs, layers, angles, backed)`: TE and TM reflection (dB) and absorptance over
  angle × frequency.
- `optimize(law, f_min, f_max, eps_s, ...)`: metal-backed sheet-TPMS absorbers from the design law.
  Each layer is a whole number of cubic cells of one family. Its ε<sub>eff</sub>(f) is the law's ζ (at
  the solid's nominal ε) between the Wiener bounds of the solid's ε(f), so dispersive solids are
  followed. For every family, layer count (1–3) and split of the cells, porosities are searched
  on a grid (all designs at once), then the best design per thickness is refined continuously.
  - **Incidence:** WR-90-style TE10 with a short, or a plane wave with a worst-case over chosen
    angles and both polarizations.
  - **Result:** the Pareto front of bandwidth below a reflection target vs total thickness.
    Each design has its layers, reflection, the law's ±1σ band, solid volume, the phase per
    cell k·p, warnings, and an angle map.
  - **Speed:** about 2 s for one family, a few seconds for six (the families' geometry
    tables are cached in `data/family_tables.json`).
  - Quasi-static predictions: verify the chosen design full-wave.

## Design laws (PySR)

A closed-form law for the static ε<sub>eff</sub> of sheet-TPMS lattices, learned by symbolic
regression ([PySR](https://github.com/MilesCranmer/PySR)) from conforming cell
homogenizations, and validated on families it never saw.

**Target.** ζ, where ε<sub>eff</sub> sits between the Wiener bounds:
ε<sub>ii</sub> = ε<sub>harm</sub> + ζ (ε<sub>arith</sub> − ε<sub>harm</sub>).
The mixing physics (solid fraction, contrast, loss) is then exact, and the law only has to
describe what the geometry adds. ζ = 0 is layers across the field and ζ = 1 is layers along it.

**Data** (`femsolver/sweep.py`, `results/design_laws/tpms_dataset.csv`): 6 families
(gyroid, Schwarz P, diamond, Fischer–Koch S, lidinoid, Schoen F-RD) × porosity 0.5–0.8 ×
3 cell shapes (cubic, 6×4×2 and 8×8×2 mm cells, i.e. stretched and compressed) × 3 solids
(PLA 2.7−0.03j, 4−0.4j, carbon 8−4j). Each row is one direction of field. 648 rows; 81 whose
walls got under 1.5 elements are dropped. A mesh study shows ≥ 1.75 elements per wall is
converged to 0.03 %, and 1.16 elements is 0.3–0.7 % low.

**Features** (dimensionless, cheap for any cell):
- porosity
- S<sub>v</sub>L (interface area / volume × cell size)
- genus
- aspect<sub>E</sub> (cell size along E / L)
- fab<sub>E</sub> = 1 − ⟨n<sub>E</sub>²⟩, the area mean over the walls (the ζ of a laminate with the same wall orientation)
- ε′<sub>s</sub> and tan δ<sub>s</sub> of the solid

**Law** (`femsolver/data/zeta_law.json`):

    ζ = sqrt(fab_E − 0.2612 · porosity)

PySR kept wall orientation and porosity and discarded genus, area and contrast. In a cubic
cell fab<sub>E</sub> = 2/3 for every family by symmetry. Stretching a cell along E turns its
walls along the field and raises ζ.

**Validation, leave-one-family-out** (`python -m femsolver.learn`). Each family is predicted by
a law fitted without it. Mean (max) relative error in ε′:

| Held-out family | Law | Hashin–Shtrikman | Bruggeman (N fitted) |
|---|---|---|---|
| diamond | 0.45 % (3.8) | 3.46 % | 3.73 % |
| Fischer–Koch S | 0.39 % (2.1) | 3.43 % | 3.41 % |
| gyroid | 0.52 % (2.8) | 3.81 % | 4.04 % |
| lidinoid | 1.10 % (4.1) | 3.79 % | 3.56 % |
| Schoen F-RD | 1.29 % (8.8) | 2.24 % | 2.40 % |
| Schwarz P | 0.60 % (4.5) | 3.60 % | 3.83 % |
| **pooled** | **0.70 %** | 3.42 % (max 26) | 3.55 % (max 25) |

ε″ pooled: law 2.8 %, HS 10.8 %. For PLA the law is within 0.2–0.5 % for every family.

The largest errors are in strongly compressed cells (aspect<sub>E</sub> 0.61) with carbon. There ζ
also depends on the contrast (up to 9 %), and the predictor warns about it.

An independent check uses the **nTop gyroid STL**, which is not from the training generator.
Its descriptors are measured on the mesh (0.1 s):

| | Law | Conforming cell FEM |
|---|---|---|
| PLA | 1.423 − 0.0070j | 1.419 − 0.0067j |
| carbon | 2.561 − 0.838j | 2.538 − 0.819j |

**Use:**

```python
from femsolver import learn
law = learn.DesignLaw.load(learn.DEFAULT_LAW)
law.predict_family("gyroid", 0.7, (2.5, 2.5, 2.5), 2.7 - 0.03j)   # eps per axis, Wiener bounds, warnings
law.inverse("gyroid", (2.5, 2.5, 2.5), 2.7 - 0.03j, target=1.6)   # porosity for eps'_yy = 1.6
law.predict(learn.shape_descriptors(tri, cell), 8 - 4j)          # any imported periodic cell
```

The predictor warns when:
- an input is outside the fitted range;
- the family is not one of the six fitted, or the cell is skeletal (the law is fitted to sheets);
- the cell is large compared with the wavelength in the solid (the quasi-static limit fails);
- the cell is strongly compressed and the solid is high-contrast.

To rebuild:

    python -m femsolver.sweep results/design_laws/tpms_dataset.csv            # ~30 min
    python -m femsolver.sweep results/design_laws/tpms_dataset.csv interface  # fab_E, S_v L columns
    python -m femsolver.learn results/design_laws/tpms_dataset.csv results/design_laws   # ~10 min

PySR runs with `deterministic=True`, `parallelism="serial"` and `random_state=0`, so it is
reproducible. Laws are stored as SymPy text with their feature ranges, never as pickles. The
first `import pysr` installs Julia (~270 MB) and SymbolicRegression.jl.

## Choosing settings

| Setting | Guidance |
|---|---|
| `order=2` | Default choice. Error falls as h⁴ instead of h², about 10–100× more accurate for the same unknowns. About 4–5 elements per wavelength *in the material* (λ0/√\|εμ\|) give ~1e-3. |
| `order=1` | Volume-fraction (TPMS) materials, where the O(h) geometry blur dominates anyway. |
| `port_modes=1` | Fine when every port is ≥ ~λg/2 (15–20 mm in X-band) from the sample, or when the sample fills the full cross-section (it then excites only TE10). |
| `port_modes=6–20` | Samples that don't fill the cross-section, placed close to a port. See `examples/multimode_ports.py`: at 2 mm, 1 mode gives error 0.6 and 20 modes give 0.01. |
| Mesh | Refine all three directions together. Needle-shaped tets cap the accuracy no matter how fine one direction is. |

## Arbitrary geometry

Two routes, depending on the sample:

- **CAD shapes → gmsh conforming mesh** (`femsolver/gmsh_io.py`). Element faces
  follow every material interface exactly. Good for blocks, posts, irises and
  STEP files of moderate complexity, and combines well with `order=2`.
  ```python
  from femsolver.gmsh_io import waveguide_with_sample, cylinder_post, step_sample
  mesh, in_sample = waveguide_with_sample(a, b, L, cylinder_post(a/2, 0, 0.02, 2e-3, b), h_air=a/8, h_sample=a/16)
  wg = RectWaveguide(mesh, eps_r=np.where(in_sample, 10.0, 1.0), order=2, port_modes=8)
  ```
- **Lattices (TPMS formulas or STL unit cells) → sub-cell averaging**
  (`femsolver/materials.py`, `femsolver/stl_lattice.py`). There is no meshing of
  the thin walls. Each partly filled tet gets an effective permittivity
  *tensor*: the arithmetic mean along the wall and the harmonic mean across it
  (Kottke/Farjadpour averaging, as in Meep). The wall normal comes from the
  geometry gradient. A thin wall inside one tet is a laminate, for which this
  is exact.
  - `examples/tpms_sample.py` uses the formulas in `../gyroid_tpms.py`.
  - **Several materials** (`study.Part`, `study.Material`): parts stacked along z, each with
    bodies of their own material and a `fill` for the empty space. Mixed tets get ε and μ
    tensors (`materials.subcell_tensors`: arithmetic mean along the interface, harmonic
    across it, for any number of materials). A stack is homogenized layer by layer (each
    part simulated alone, then NRW), and the RCS uses `rcs.multilayer_metal_backed_reflection`.
  - `examples/stl_lattice_sample.py` voxelizes a unit cell by ray parity and
    tiles it periodically, or places one whole object (`placement="object"`,
    centred at real size or stretched to fill the opening). Open meshes are
    voxelized with rays along x, y and z and a majority vote. A whole object
    that does not span the opening gets S-parameters and R/T/A only: ε_eff and
    the RCS assume a slab.

  **Check:** a lattice with cubic symmetry, much smaller than λ, must have a
  bulk ε_eff inside the Hashin–Shtrikman bounds (`materials.hashin_shtrikman`).
  Plain isotropic (arithmetic) averaging violates them when walls are thinner
  than the elements. For the nTop sheet gyroid (2.465 mm cell, 29.8% PLA),
  ε_eff at 10.3 GHz is:
  - *mesh refinement:* 1.421 / 1.427 / 1.431 at 4 / 6 / 8 elements per cell
    (isotropic averaging gave ~1.50, outside the bounds);
  - *thickness:* 1.426 / 1.427 / 1.428 for 1 / 2 / 4 cells. That is the HS
    upper bound of 1.426, as expected for a connected sheet TPMS;
  - *air gap / port modes:* gap 5 → 8 mm changes it by 0.1%; 6 → 12 port
    modes by < 1e-4.

  **End-to-end check** (`tests/test_geometry.py`): a 100%-solid STL cell is a
  homogeneous slab, so every output has an exact answer. With the default
  settings (5 mm gaps, 1 mm air elements) the study gives |ΔS| 0.0016, ε within
  0.19%, RCS reduction within 0.03 dB. The earlier defaults (15 mm gaps, 2 mm
  air elements) gave a 1.9% ε error from phase error in the air sections.

## How it works

**Equation.** Weak form of `∇×(μr⁻¹∇×E) − k0² εr E = 0`, giving `(S − k0²T) e = rhs`:

- `S_ij = ∫ μr⁻¹ (∇×N_i)·(∇×N_j) dV`, the curl-curl ("stiffness") term
- `T_ij = ∫ εr N_i·N_j dV`, the mass term

**Elements** (`elements.py`, `space.py`). Hierarchical Nédélec edge elements of
the first kind:

- *Order 1, 6 per tet:* Whitney functions `W_ab = λa∇λb − λb∇λa`.
- *Order 2, 20 per tet:* order 1 plus 6 edge gradients `∇(λaλb)` and 2 bubbles
  per face (`λk W_ij`, `λj W_ik`). This is the complete quadratic space, so it
  reproduces every linear field exactly.

Tangential E is continuous across elements and normal E may jump, as at real
material interfaces. Nodal (Lagrange) elements get this wrong and produce
spurious modes.

Each basis function is stored symbolically as a sum of `c·λ^α·∇λ_m` terms, so
element integrals are exact through `∫λ^α dV = 6V·α!/(|α|+3)!` with no
quadrature. Tets and faces store sorted node indices and every function is
defined from sorted vertices, so neighbouring elements agree with no sign
bookkeeping.

**PEC walls.** Tangential E = 0, so every DOF on a wall triangle is removed.

**Wave ports.** At an air-filled port, an outgoing mode n satisfies
`n×∇×E = γ_n E_t`, with modal admittance `γ = jβ` (TE) or `jk0²/β` (TM). The
first `port_modes` modes are treated exactly and the rest with the TE10
admittance:

`γ10·B + Σ_{n≥2} (γn − γ10)/N_n · P_n P_nᵀ`

Here B is the port tangential mass and `P_n = ∫ N·e_n dS`. The low-rank sum is
added as bordered unknowns, so the matrix stays sparse and complex symmetric.
The incident TE10 wave gives the right-hand side `2γ10·P_10`. S11 and S21 come
from projecting the port fields onto TE10, and `mode_amplitudes()` returns the
higher-mode content.

**Cavity eigenproblem.** `S e = k² T e` has a huge spurious `k = 0` eigenspace:
the gradient fields, which S cannot see. `eigen.py` removes it with a Lagrange
multiplier enforcing `∇·(εE) = 0` weakly, `[[S, TG],[GᵀT, 0]]`. G is the
discrete gradient from P1 potentials, plus edge bubbles at order 2. Shift-invert
about 0 then returns exactly the lowest physical modes.

**Linear solver** (`linsolve.py`). The system is large, sparse, complex
symmetric (`A = Aᵀ`, not Hermitian) and indefinite. ILU preconditioning breaks
down on it, so we call Intel MKL PARDISO directly; pypardiso is used only to
locate MKL. Three choices matter:

- *Complex-symmetric storage* (mtype 6) factors one triangle.
- *METIS* nested-dissection ordering.
- *Phase reuse:* the ordering is computed once per sweep and only the numeric
  factorization repeats at each frequency.

The factorization pattern comes from mesh connectivity, not from values,
because summed entries can round to exactly 0.0 at one frequency and not at
another. Without MKL, the code falls back to SciPy SuperLU with an RCM
ordering, which gives the same answers much more slowly.

| 74k-unknown solve | Time |
|---|---|
| SciPy SuperLU (default ordering) | 144 s |
| pypardiso, real 2×2-block form | 2.3 s |
| PARDISO complex symmetric, first frequency | 0.9 s |
| PARDISO complex symmetric, each further frequency | 0.4 s |

## Code map

| File | Contents |
|---|---|
| `femsolver/mesh.py` | `TetMesh` (edges, faces, boundary), `box_mesh`, `grid_coords` |
| `femsolver/elements.py` | Symbolic order-1/2/3 bases, exact element matrices, quadrature matrices of curved (10-node) tets |
| `femsolver/space.py` | `EdgeSpace`: global DOF numbering (edge, face, interior), discrete gradient |
| `femsolver/curving.py` | Closest-point projection onto triangle surfaces; cut interfaces lifted onto them (curved tets) |
| `femsolver/bandstructure.py` | Bloch cell, band structure along k-paths, plane-wave content, homogenization limits |
| `femsolver/absorber.py` | Uniaxial stack reflection, angle × frequency maps, design-law absorber optimizer (Pareto front) |
| `femsolver/assembly.py` | Sparse global assembly (volume, port surfaces, connectivity pattern) |
| `femsolver/waveguide.py` | `RectWaveguide` (orders, multi-mode ports, sweeps), `RectMode`, `layered_sparams` |
| `femsolver/eigen.py` | `cavity_modes` (mixed formulation) |
| `femsolver/linsolve.py` | MKL PARDISO wrapper with phase reuse; SuperLU fallback |
| `femsolver/postprocess.py` | Field evaluation at points and centroids |
| `femsolver/gmsh_io.py` | gmsh conforming meshes: blocks, posts, STEP import; second-order (curved) meshes |
| `femsolver/materials.py` | Solid fractions, anisotropic sub-cell ε and μ tensors for any number of materials, Hashin–Shtrikman bounds |
| `femsolver/stl_lattice.py` | STL reader, ray-parity voxelizer (3-axis vote for open meshes), periodic lattice / single object with wall normals |
| `femsolver/shape_io.py` | Readers: STL, OBJ, PLY, OFF, GLB/GLTF (trimesh), 3MF (own, with units and transforms), STEP/IGES/BREP (gmsh) |
| `femsolver/rcs.py` | Metal-backed slab reflection (TE/TM, oblique), physical-optics plate RCS |
| `femsolver/power.py` | Linear R, T, A, A_eff, shielding effectiveness tables and plots |
| `femsolver/nrw.py` | Nicolson–Ross–Weir extraction (same equations as `../nrw_conductivity.py`) |
| `femsolver/study.py` | `run_study`: the full pipeline (geometry → FEM → NRW → check → RCS) for a tiled cell, a whole object, or a stack of `Part`s with several `Material`s, with progress/cancel |
| `femsolver/report.py` | Figures, Excel workbook, Touchstone and JSON outputs of a study |
| `femsolver/conform.py` | Signed distance fields of voxelized shapes; level-set cutting into conforming tet meshes |
| `femsolver/cellhom.py` | Periodic conforming unit-cell meshes and quasi-static homogenization (ε, μ tensors) |
| `femsolver/floquet.py` | Floquet unit-cell solver: Bloch-periodic walls, TE/TM Floquet ports, oblique-incidence slab reference, array study and outputs |
| `femsolver/threads.py`, `sysinfo.py` | CPU-core limit for PARDISO/BLAS; physical memory (problems that cannot fit are refused) |
| `femsolver/tpms.py` | Six TPMS families as level sets (microgen conventions), porosity ↔ offset, descriptors (S<sub>v</sub>L, wall, genus) |
| `femsolver/sweep.py` | Design-law dataset: conforming cell homogenization over family × porosity × cell shape × material |
| `femsolver/learn.py` | Design laws: baselines (Wiener, Hashin–Shtrikman, Bruggeman), PySR fit with leave-one-family-out validation, `DesignLaw` predictor and inverse, error bars, user cell solves |
| `femsolver/dispersion.py` | Causal ε(f) models (Debye, Cole–Cole, Lorentz, Drude, σ, table), fitting, Kramers–Kronig check |
| `femsolver/fastsweep.py` | Adaptive AAA rational interpolation of a frequency sweep |
| `femsolver/fields.py` | Field and absorbed-power maps, exact absorbed power per element, part and material |
| `femsolver/validity.py` | Effective-medium validity indicators (k·p, apparent μ, asymmetry, d/λg, passivity) |
| `femsolver/convergence.py` | Coarse/Medium/Fine study, Richardson extrapolation, GCI error bands |
| `femsolver/tolerance.py` | Monte Carlo of manufacturing and fixture tolerances on the homogenized sample |
| `femsolver/fixtures.py` | The sample in other waveguides, coaxial airlines and free space (exact models) |

## Verification

| Check | Result |
|---|---|
| Curl of discrete gradients (orders 1 and 2) | 0 to machine precision |
| Constant-field energy (T and port B matrices) | exact |
| Order-2 projection of an arbitrary linear field | exact (3e-14), curl energy exact |
| Symbolic element matrices vs 3-D Gauss quadrature | agree to 1e-15 |
| WR-90 cavity, 10 lowest modes | order 1: within 0.27% (21k DOFs); order 2: within 0.024% (15k DOFs) |
| Slab S-param convergence (`examples/convergence.py`) | fitted rate 1.8 (order 1), 4.05 (order 2) |
| Lossy magnetic slab S11/S21 (ε = 6−1.5j, μ = 1.4−0.3j) | order 1: 0.018 at 53k DOFs; order 2: 0.0016 at 41k DOFs |
| Dispersive (Debye) material via callable | within 1e-3 of exact |
| Sweep with factorization reuse vs fresh factorizations | identical to 1e-14 |
| Off-centre block 3 mm from ports vs long-gap reference | 1 port mode: error 0.36; 8 modes: < 5e-3 |
| FEM → `nrw()` round trip | order 1 (74k DOFs): ε 1.2%, μ 4.0%; order 2 (30k DOFs): ε 0.24%, μ 0.21% |
| gmsh mesh of the slab | exact sample volume; order 2 S-params within 3e-3 |
| Volume-fraction slab, faces off the mesh planes | error halves from h = a/12 to a/20 |
| Full 2×2 S of an asymmetric two-layer sample | S11, S22, S21 within 3e-3 of exact; S12 = S21 to 1e-10 |
| ε=6/air laminate stacked across E, layers thinner than the mesh | tensor averaging within 0.011 of the exact harmonic-mean slab (arithmetic would be off by 0.47) |
| STL voxelization of the nTop gyroid | 29.86% vs exact 29.81% solid |
| nTop sheet gyroid, PLA, 1 / 2 / 4 cells | ε_eff 1.426 / 1.427 / 1.428, at the HS upper bound of 1.426 |
| 100%-solid STL cell through the whole study (voxels → FEM → NRW → RCS) | ε within 0.19%, \|ΔS\| 0.0016, RCS within 0.03 dB |
| Formula gyroid (50%, ε_s = 3−0.4j) | 1.861, inside the HS bounds 1.756–1.876 (isotropic averaging gave 1.899, outside) |
| SuperLU fallback vs PARDISO | identical to 1e-14 |
| Shorted (metal-backed) waveguide FEM vs exact | within 3e-3 |
| Free-space TE reflection at the TE10 bounce angle vs shorted-waveguide formula | identical to 1e-12 |
| Metal-backed nTop gyroid: full-wave lattice vs homogeneous ε_eff | \|ΔΓ\| ≤ 0.003 for PLA and carbon-loaded PLA |
| Whole object: block stretched to fill / full-width block as is (= slab) | \|ΔS\| 0.0016, ε within 0.17% |
| Whole object: centred 8 mm block vs face-conforming 2nd-order gmsh mesh | \|ΔS\| 0.0015 |
| Open mesh (sphere with holes at both poles), 3-axis vote | within 0.1% of the closed sphere (z-rays alone: −3.8%) |
| STEP / 3MF / OBJ / PLY / OFF / GLB readers | exact volumes, units and 3MF transforms |
| Tensor μ in the curl-curl matrix vs scalar μ (orders 1 and 2) | identical to 1e-14 |
| Multilayer metal-backed reflection vs single-layer formula and shorted waveguide | identical to 1e-16 |
| Magnetic slab through the study: NRW ε and μ | within 0.16% and 0.32% |
| Touching layers, element sizes 0.62 / 0.26 mm (low-ε + ferrite) | \|ΔS\| 0.0045, check \|ΔΓ\| 0.003 |
| Stack (lossy + air + magnetic): per-layer NRW, RCS, full-wave check | ε 0.26%, μ 0.38%, RCS 0.03 dB, \|ΔΓ\| 0.003 |
| Debye fit and Kramers–Kronig check (exact model data; NRW-style branch jump) | fit exact; KK 0.0 % (consistent); the jump is flagged "suspect" |
| Dispersive (Debye) block through the study, fast sweep | \|ΔS\| 1.4e-4 vs exact with 10 solves for 21 points, ε within 1e-3 |
| Dispersive gyroid lattice, conforming cell at 3 frequencies vs constant-material runs | identical to 1e-15 |
| Fast sweep (AAA), 201 points, exact slab models | 10–12 solves, error ≤ 2.5e-7 |
| Absorbed power from the fields vs 1 − \|S₁₁\|² − \|S₂₁\|² | within 0.001 (block), 0.002 (anisotropic lattice) |
| Convergence study, order-1 block | observed order 2.15; extrapolated phase error 0.005° vs 0.051° on Fine; GCI band 0.070° bounds it |
| Free-space NRW of a Floquet slab at 0° (ε = 4 − 0.4j) | within 0.001 |
| Free space at normal incidence vs TEM line; WR-90 fixture vs layered model | identical to 1e-15 |
| Order-3 element matrices vs quadrature through the curved map (straight tet) | identical to 1e-15 |
| Lossy slab in WR-90: order 3 (18k unknowns) vs order 2 (21k) | \|ΔS\| 2.1e-5 vs 2.7e-3 |
| WR-90 cavity, order 3, 4 × 2 × 5 cells | lowest 4 modes within 4.6e-5 |
| Floquet metal-backed slab at 40°, order 3 | TE / TM within 2e-7 of exact |
| Rod-loaded cylindrical cavity (TM010, exact Bessel solution) | straight 8.1e-3, curved (CAD mid-nodes) 4.5e-5 |
| Cut rod lifted onto its STL / sphere in WR-90 at Coarse | 7.3e-3 → 1.2e-3 / \|ΔS\| 2.7e-2 → 5.0e-3 |
| Bloch bands: homogeneous cell / 1-D crystal stop band | folded light lines within 2.5e-5 (order 3) / edges within 1e-5 |
| Band slope of the nTop PLA gyroid vs the conforming cell | ε<sub>eff</sub> 1.417 vs 1.419 |
| Stack reflection vs slab_rt and the shorted-guide formula (TE, TM, free-standing, guide) | identical to 1e-12 |

## Limitations

- **Air-filled ports:** the port planes must be in empty guide. The modal port
  operator uses the modes of an air-filled rectangular guide.
- **Sub-cell averaging** assumes one dominant wall orientation per element.
  Keep at least ~4 elements per unit cell. NRW of a thin lattice (1–2 cells)
  gives a slightly higher ε than the bulk value, which is a real
  finite-thickness effect, not an error.
- **Memory:** direct solvers scale super-linearly. Around 200k unknowns takes a
  few seconds per frequency and a few GB of RAM. Millions of unknowns would need
  iterative solvers with AMS/multigrid preconditioning.
- **Curved elements** are used for the volume matrices and the field values; port and wall
  surfaces must stay plane (they are), and the field maps place points by the straight tet.
- **Band structures** are of the lossless lattice (ε′, μ′), on a sub-cell averaged structured mesh.
- **TE10-to-TE10 S-parameters only** (the full 2×2 matrix). Higher modes are
  available as raw amplitudes (`mode_amplitudes`), not as power-normalised
  S-parameters.

## RCS

`femsolver/rcs.py` gives the monostatic RCS of a rectangular metal plate,
bare or coated, by physical optics: the bare-plate PO pattern times
|Γ(θ, pol)|². Here Γ is the reflection of an infinite metal-backed layer with
the lattice's effective permittivity (from the waveguide FEM + NRW). This is
valid while the lattice cell is much smaller than λ. The step from "lattice"
to "homogeneous ε" is checked full-wave by `stl_lattice_sample.py`: it re-runs
the waveguide with a metal short behind the real lattice. PO ignores edge
diffraction, so it is reliable near normal incidence and to roughly ±40° for
plates several λ wide. Full-wave RCS of a whole panel with every wall
resolved would need tens of millions of unknowns.

## Possible next steps

1. Load measured VNA data next to the simulation for direct comparison
2. Absorbing boundaries / PML for open (radiation, free-space) problems
3. Full-wave coaxial and other port cross-sections (numerical 2-D port mode solver); coax is
   currently an exact TEM model of the homogenized sample (`fixtures.py`)

## References

- J.-M. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley, 2014
- J. P. Webb, "Hierarchal vector basis functions of arbitrary order for triangular and tetrahedral finite elements", IEEE Trans. Antennas Propag. 47(8), 1999
- J. L. Volakis, A. Chatterjee, L. C. Kempel, *Finite Element Method for Electromagnetics*, IEEE Press, 1998
- P. Monk, *Finite Element Methods for Maxwell's Equations*, Oxford, 2003
