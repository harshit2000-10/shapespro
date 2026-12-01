"""Publication figures (shapespro/figure.py): symbol typesetting, every export format, exact print size.

    python tests/test_figure.py
"""
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shapespro import figure  # noqa: E402

F = [8.2 + 0.105 * i for i in range(41)]
SPEC = {
    "width_mm": 88.9, "height_mm": 66, "font": "Arial", "font_pt": 8, "panel": "(a)",
    "x": {"label": "Frequency (GHz)", "min": 8.2, "max": 12.4, "step": 1},
    "y": {"label": "|S₁₁| (dB)", "min": -40, "max": 0}, "y2": {"label": "ε″", "min": 0, "max": 1},
    "band": {"lo": -40, "hi": -10, "label": "below −10 dB"},
    "areas": [{"x": F, "lo": [-30] * 41, "hi": [-25] * 41, "color": "#0D9488", "label": "± GCI"}],
    "series": [{"x": F, "y": [-20 + i * 0.2 for i in range(41)], "label": "∠S₁₁", "marker": "circle", "mark_every": 5},
               {"x": F, "y": [170 - 20 * i for i in range(41)], "label": "phase", "jump": True, "ls": "dashed"},
               {"x": F, "y": [0.3] * 41, "axis": 2, "label": "ε″", "ls": "dotted"},
               {"x": F, "y": [None] * 41, "label": "hidden", "visible": False}],
}


def test_tex():
    t = figure.tex
    assert t("S₁₁ (dB)") == "$S_{11}$ (dB)"
    assert t("ε′ extracted") == "$\\varepsilon'$ extracted"
    assert t("Re Z_in/Z₀") == "Re $Z_{\\mathrm{in}}$/$Z_{0}$"
    assert t("ΔS") == "$\\Delta S$"
    assert t("TE₁₀ mode") == "$\\mathrm{TE}_{10}$ mode"
    assert t("∠S₂₁") == "$\\angle S_{21}$"
    assert t("Frequency (GHz)") == "Frequency (GHz)"
    assert t("$|S_{21}|^2$ by hand") == "$|S_{21}|^2$ by hand"


def test_formats_and_size():
    for fmt, magic in [("pdf", b"%PDF"), ("eps", b"%!PS"), ("svg", b"<?xml"), ("tiff", b"II*\x00"), ("png", b"\x89PNG")]:
        data, ctype, notes = figure.render(SPEC, fmt, 300)
        assert data.startswith(magic), fmt
        assert ctype == figure.FORMATS[fmt] and not notes
    from PIL import Image
    data, _, _ = figure.render(SPEC, "png", 600)
    w, h = Image.open(io.BytesIO(data)).size
    assert abs(w - 88.9 / 25.4 * 600) <= 2 and abs(h - 66 / 25.4 * 600) <= 2, (w, h)
    data, _, _ = figure.render(SPEC, "pdf", 600)
    assert b"/FontFile2" in data and b"/Type3" not in data          # TrueType embedded, no Type 3 fonts


def test_bad_input():
    for bad in [("doc", 300)]:
        try:
            figure.render(SPEC, *bad)
        except ValueError:
            pass
        else:
            raise AssertionError("unknown format accepted")
    _, _, notes = figure.render(dict(SPEC, font="No Such Font"), "png", 72)
    assert notes and "not installed" in notes[0]
    log = dict(SPEC, y={"label": "x", "min": -1, "max": 10, "log": True}, y2=None, band=None, areas=[])
    figure.render(log, "png", 72)                                   # a log axis with a negative limit falls back to auto


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
