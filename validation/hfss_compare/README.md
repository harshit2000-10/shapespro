# ShapeSpro 1.19.1 against Ansys HFSS 2024 R2

Slabs and TPMS lattices in a WR-90 waveguide, 8.2-12.4 GHz, reference planes on the sample faces, the same nominal materials in both codes
(PLA 2.7 - 0.03j, carbon-loaded PLA 8 - 4j). The cases are defined in `cases.py`.

## Results

| File | Content |
|---|---|
| `results/summary.md`, `summary.csv` | largest and median difference of complex S11, S21; ShapeSpro at its **default** settings |
| `results/spectra.csv` | the S-parameters of both codes at every compared frequency |
| `results/hfss_strict_L3.csv` | the metal-backed lattice solved more strictly in HFSS (`hfss_strict.py`) |
| `results_server_fine/` | the same tables with tighter ShapeSpro settings, and whole lattices with every wall meshed |

The `settings` column says which runs are fine: cases L5 and L6 were run at default settings only, so they appear as `default` in both folders.
Three fine unit-cell runs (L2, L3, L4) stopped at the limit of 12 passes and the whole-lattice run L4 at the smallest element size, before their Delta S target.
There is no comparison with measurements here.

## Run it again

    python run_hfss.py                    needs Windows and a licensed HFSS 2024 R2 (geometry also needs pyvista and cadquery-ocp)
    python run_shapespro.py               default settings, a laptop is enough
    python report.py                      writes results/      (--fine: results_server_fine/)

`server/` builds a package for a Linux server or SLURM cluster with the fine runs; see `server/README_RUN.txt`.
Raw runs and HFSS projects go to `runs/`, which is not in the repository.
