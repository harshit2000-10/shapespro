"""Build ShapeSpro_hfss_compare_server.zip next to the repository's README (Unix line endings, executable scripts)."""
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CMP = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(CMP, "..", ".."))
NAME = "ShapeSpro_hfss_compare_server"
TEXT = (".py", ".sh", ".slurm", ".txt", ".md", ".json", "")
files = {f: os.path.join(HERE, f) for f in ("README_RUN.txt", "requirements.txt", "env_cluster.sh", "run.slurm", "run_local.sh", "pack_results.sh", "check_env.py", "run_all.py")}
files.update({f: os.path.join(ROOT, f) for f in ("gyroid_tpms.py", "LICENSE")})
files.update({f"validation/hfss_compare/{f}": os.path.join(CMP, f) for f in ("cases.py", "geometry.py", "run_shapespro.py")})
pkg = os.path.join(ROOT, "fem_em_solver", "femsolver")
for d, ds, fs in os.walk(pkg):
    ds[:] = [x for x in ds if x != "__pycache__"]
    for f in fs:
        if not f.endswith(".pyc"):
            p = os.path.join(d, f)
            files["fem_em_solver/femsolver/" + os.path.relpath(p, pkg).replace("\\", "/")] = p
out = os.path.join(ROOT, NAME + ".zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for arc, p in sorted(files.items()):
        data = open(p, "rb").read()
        if os.path.splitext(arc)[1] in TEXT:
            data = data.replace(b"\r\n", b"\n")
        i = zipfile.ZipInfo(f"{NAME}/{arc}", (2026, 12, 29, 0, 0, 0))
        i.compress_type = zipfile.ZIP_DEFLATED
        i.external_attr = (0o755 if arc.endswith((".sh", ".slurm")) else 0o644) << 16
        i.create_system = 3
        z.writestr(i, data)
print(out, f"{os.path.getsize(out) / 1e6:.2f} MB, {len(files)} files")
