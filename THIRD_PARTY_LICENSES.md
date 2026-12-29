# Third-party software

ShapeSpro is released under the **GNU General Public License v3.0 or later** (see `LICENSE`).
The installer bundles the components below, each under its own licence. Versions are those pinned in
`requirements.txt`; the full licence texts ship inside each package's folder in the installation.

| Component | Use | Licence |
|---|---|---|
| [Gmsh](https://gmsh.info) | tetrahedral meshing, STEP/IGES import | GPL-2.0-or-later (the reason ShapeSpro is GPL) |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org) | linear algebra, sparse matrices | BSD-3-Clause |
| [Matplotlib](https://matplotlib.org) | figures | Matplotlib licence (PSF-style) |
| [pandas](https://pandas.pydata.org), [openpyxl](https://openpyxl.readthedocs.io) | tables, Excel export | BSD-3-Clause, MIT |
| [SymPy](https://www.sympy.org) | design-law expressions | BSD-3-Clause |
| [scikit-image](https://scikit-image.org) | marching cubes for the built-in lattice shapes | BSD-3-Clause |
| [trimesh](https://trimesh.org) | mesh loading and repair | MIT |
| [VTK](https://vtk.org) | mesh simplification | BSD-3-Clause |
| [PyPardiso](https://github.com/haasad/PyPardisoProject) | sparse direct solver interface | BSD-3-Clause |
| Intel oneAPI Math Kernel Library (MKL) | PARDISO solver, BLAS | Intel Simplified Software License (redistribution allowed) |
| [pywebview](https://pywebview.flowrl.com), [pythonnet](https://pythonnet.github.io), clr-loader, proxy_tools, bottle | native app window | BSD-3-Clause, MIT, MIT, BSD, MIT |
| [three.js](https://threejs.org) r160 | 3-D viewer (`web/vendor/three`) | MIT |
| [Inter](https://rsms.me/inter/), [JetBrains Mono](https://www.jetbrains.com/lp/mono/) | interface fonts (`web/fonts`) | SIL Open Font License 1.1 |
| Python and the PyInstaller bootloader | runtime / packaging | PSF licence; GPL-2.0 with bootloader exception |
| Microsoft Edge WebView2 runtime | renders the window (part of Windows 10/11, not bundled) | Microsoft licence |

Optional components that are **not** bundled: PySR and Julia (Apache-2.0 / MIT).
Check each package's own licence file for the exact current terms before redistributing.
