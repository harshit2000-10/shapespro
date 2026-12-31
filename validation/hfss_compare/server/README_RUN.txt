SHAPESPRO SIDE OF THE HFSS COMPARISON - SERVER PACKAGE
======================================================
Runs the comparison samples in ShapeSpro with tight accuracy settings, including the jobs too large for a laptop.
HFSS is NOT part of this package: its runs are done separately on a Windows PC, on the same geometry and materials.

WHAT IT RUNS (WR-90, 8.2-12.4 GHz, 8 points; list in validation/hfss_compare/cases.py)
  14 small/medium jobs, 4 at a time
     slabs C1-C4        exact answer known: controls
     lattices L1-L4, G1 as a homogenized layer ("layer") and as one full-wave unit cell ("cell")
  4 big jobs, one at a time with all cores
     lattices L1-L4 with every wall of the whole sample meshed in the guide ("whole"), quarter guide by symmetry
  optional: the whole gyroid sample (no symmetry; estimated about 200 GB): add --gyroid

RUN ON THE CLUSTER (SLURM)
  1. unzip ShapeSpro_hfss_compare_server.zip && cd ShapeSpro_hfss_compare_server
  2. edit env_cluster.sh (conda path and environment), then once, in that environment:
         pip install -r requirements.txt
  3. sbatch run.slurm                    (partition hm, one whole node; change the #SBATCH lines if needed)
     It first solves a slab with a known answer and stops if the environment is not right.
     Submit it again after a time limit or a failure: finished jobs are skipped.

RUN ON A WORKSTATION (no SLURM):   bash run_local.sh

CHECK PROGRESS:   python run_all.py --list          details of a job: logs/<case>_<model>.log

MEMORY: the big jobs refine their mesh until Delta S < 0.005 or the next mesh would need more than 75 % of the node's RAM.
  If that limit stops one, its result is still written, with "converged": false. Do not run other work on the node meanwhile.

SEND BACK:   shapespro_hfss_results.tar.gz          (written at the end; or: bash pack_results.sh)
  On the Windows PC, unpack it inside ShapeSpro\ (its files go to validation\hfss_compare\runs\), then
  python validation\hfss_compare\report.py --fine  makes the tables and the figure against HFSS.

INSIDE: fem_em_solver/femsolver (ShapeSpro 1.19.1's solver, unchanged), gyroid_tpms.py (TPMS surfaces),
  validation/hfss_compare (cases and runner), LICENSE (GPL v3 or later). Source: github.com/harshit2000-10/shapespro
