# MSU TeSLa THz material data

These are the original spreadsheets of the MSU Electromagnetics Research Group's "THz Characterized Materials" page
(egr.msu.edu/emrg/thz-characterized-materials). Each holds Frequency (Hz), Dielectric Constant and Loss Tangent,
measured by THz time-domain spectroscopy from about 0.2 to 1.7 THz.

Retrieved 2026-10-21 from the Internet Archive's copies, because the live site was unreachable from the IIT Bombay
network:
- 17 files come from the January 2026 snapshot.
- PEEK.xlsx comes from 2025.

`LCP.xlsx` contains exactly the same numbers as `RO3003.xlsx`, in every archived version since 2017. This is
probably a copy error on the source site, so ShapeSpro marks LCP as unverified.

Compile into the ShapeSpro library (`data/materials/msu_thz.json`):

    python -m shapespro.materials build-msu data/msu_thz

The source asks users to cite: J. A. Hejase, P. R. Paladhi, P. Chahal, "Terahertz characterization of dielectric
substrates for component design and nondestructive evaluation of packages," IEEE Trans. Compon. Packag. Manuf.
Technol. 1(11), 1685-1694 (2011).
