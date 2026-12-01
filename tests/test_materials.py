"""Material library: table parsing (xlsx / csv / txt, units, column names), value from a curve,
the MSU TeSLa THz set, and the user library (save, built-in name clash, delete).
Run: python tests/test_materials.py"""
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from shapespro import materials  # noqa: E402


def test_csv_ghz_eps_imag():
    """Header with units and eps'' (not tan d): median over the band."""
    rows = ["Frequency (GHz),eps',eps''"] + [f"{8.2 + 0.21 * i:.2f},{4.1 - 0.02 * i:.3f},{0.52 + 0.005 * i:.4f}" for i in range(21)]
    rec = materials.material_from_file("\n".join(rows).encode(), "nrw.csv", band_ghz=(8.2, 12.4))
    assert abs(rec["eps"][0] - 3.9) < 1e-9 and abs(rec["eps"][1] - 0.57) < 1e-6, rec["eps"]
    assert rec["freq_ghz"] == [8.2, 12.4] and "median over" in rec["basis"]


def test_headerless_hz_and_lowest_points():
    """No header: f, eps', tan d by position; Hz detected from the magnitude; data outside the band
    falls back to the median of the five lowest-frequency points."""
    f = np.linspace(0.2e12, 1.6e12, 50)
    txt = "\n".join(f"{a:.6e}\t{3.0 + 0.1 * (i == 2)}\t{0.01 * (1 + i / 10)}" for i, a in enumerate(f))
    rec = materials.material_from_file(txt.encode(), "thz.txt", band_ghz=(8.2, 12.4))
    assert abs(rec["freq_ghz"][0] - 200) < 1e-6 and "lowest-frequency" in rec["basis"]
    assert abs(rec["eps"][0] - 3.0) < 1e-9 and abs(rec["eps"][1] - 3.0 * 0.012) < 1e-9, rec["eps"]


def test_whitespace_thz_with_mu():
    txt = "# measured\nf[THz]  er  tand  mu'  mu''\n" + "\n".join(
        f"{0.1 * k:.2f} 5.0 0.02 1.8 0.4" for k in range(1, 8))
    rec = materials.material_from_file(txt.encode(), "ferrite.dat")
    assert abs(rec["freq_ghz"][0] - 100) < 1e-9 and rec["mu"] == [1.8, 0.4] and abs(rec["eps"][1] - 0.1) < 1e-9, rec


def test_msu_set():
    """All 18 MSU materials are compiled, with plausible values and the citation; the LCP sheet,
    which duplicates RO3003 at the source, is flagged."""
    lib = json.load(open(materials.MSU_FILE, encoding="utf-8"))
    by = {m["name"].split(materials.MSU_SUFFIX)[0]: m for m in lib}
    assert len(lib) == 18 and all("Hejase" in m["source"] for m in lib)
    assert abs(by["PTFE"]["eps"][0] - 2.09) < 0.03 and abs(by["Quartz"]["eps"][0] - 3.83) < 0.05
    assert abs(by["Silicon (Si)"]["eps"][0] - 11.77) < 0.1 and abs(by["Alumina (Al2O3)"]["eps"][0] - 9.31) < 0.1
    assert by["LCP (liquid crystal polymer)"]["note"].startswith("UNVERIFIED")
    xlsx = os.path.join(materials.paths.APP_DIR, "data", "msu_thz", "PTFE.xlsx")
    if os.path.isfile(xlsx):                                        # the xlsx path of the importer
        with open(xlsx, "rb") as fh:
            rec = materials.material_from_file(fh.read(), "PTFE.xlsx", band_ghz=(8.2, 12.4))
        assert rec["eps"] == by["PTFE"]["eps"] and len(rec["curve"]["f_ghz"]) > 100


def test_user_library():
    with tempfile.TemporaryDirectory() as d:
        old = materials.USER_FILE
        materials.USER_FILE = os.path.join(d, "user.json")
        try:
            materials.save_user({"name": "My PLA", "eps": [2.71, -0.031], "mu": [1, 0], "source": "NRW"})
            names = [m["name"] for m in materials.library() if m["user"]]
            assert names == ["My PLA"] and materials.presets()["My PLA"] == [2.71, 0.031, 1.0, 0.0]
            materials.save_user({"name": "My PLA 2", "eps": [2.8, 0.03]}, replace="My PLA")      # rename
            assert [m["name"] for m in materials.library() if m["user"]] == ["My PLA 2"]
            for bad in ({"name": "PLA", "eps": [3, 0]}, {"name": "x", "eps": [-1, 0]}, {"name": "", "eps": [2, 0]}):
                try:
                    materials.save_user(bad)
                    raise AssertionError(f"accepted {bad}")
                except ValueError:
                    pass
            materials.delete_user("My PLA 2")
            assert not any(m["user"] for m in materials.library())
        finally:
            materials.USER_FILE = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS  {name}")
