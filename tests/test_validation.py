"""Validation against measurement (shapespro/validation.py): NRW of measured S-parameters, and keeping them per run.

    python tests/test_validation.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shapespro import validation  # noqa: E402
from femsolver.waveguide import layered_sparams  # noqa: E402


def test_measured_eps_of_an_exact_slab():
    f = np.linspace(8.2, 12.4, 201)
    eps = 4.2 - 0.35j
    s11, s21 = layered_sparams(f * 1e9, 22.86e-3, [(6e-3, eps, 1.0)])
    pair = lambda z: [[v.real, v.imag] for v in z]                      # noqa: E731
    r = validation.measured_eps({"f_ghz": f.tolist(), "s11": pair(s11), "s21": pair(s21), "d_mm": 6, "a_mm": 22.86})
    e = np.array(r["eps"]["re"]) + 1j * np.array(r["eps"]["im"])
    assert np.max(np.abs(e - eps)) < 1e-6, np.max(np.abs(e - eps))
    assert r["mu"] is None


def test_bad_input_and_storage():
    try:
        validation.measured_eps({"f_ghz": [9.0], "s11": [[0, 0]], "s21": [[1, 0]], "d_mm": 1, "a_mm": 22.86})
    except ValueError:
        pass
    else:
        raise AssertionError("a single frequency was accepted")
    old = validation.DIR
    validation.DIR = tempfile.mkdtemp()
    try:
        assert validation.load("run_1") == {}
        validation.save("run_1", {"files": [{"name": "a.s2p"}], "opts": {"k": 2}})
        assert validation.load("run_1")["opts"]["k"] == 2
        for bad in ("../x", "a/b", ""):
            try:
                validation.load(bad)
            except KeyError:
                pass
            else:
                raise AssertionError(f"run id {bad!r} accepted")
    finally:
        validation.DIR = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
