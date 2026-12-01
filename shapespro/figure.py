"""Publication figures: draws a chart sent by the interface's figure editor with matplotlib.

The editor (web/figedit.js) sends the curves of one chart plus the layout chosen for print: size in mm,
font and point size, axis limits, ticks, grid, legend and line styles. This module draws it with
matplotlib's object API (no pyplot, so it is safe in the server's threads) and returns PDF, EPS, SVG,
TIFF or PNG bytes. Vector formats embed TrueType fonts (fonttype 42), as journals ask, instead of Type 3.

Labels written with Unicode symbols (S₁₁, ε′, Z₀, ΔS) are typeset as math (S_{11}, ε', Z_0, ΔS) unless the
text already contains $...$, which is passed to matplotlib's mathtext as it is.
"""
import io
import math
import re
import threading

import numpy as np

FORMATS = {"pdf": "application/pdf", "eps": "application/postscript", "svg": "image/svg+xml",
           "tiff": "image/tiff", "png": "image/png"}
FONTS = ["Times New Roman", "Arial", "Helvetica", "Calibri", "Cambria", "Georgia", "Palatino Linotype", "Garamond",
         "Segoe UI", "STIXGeneral", "DejaVu Sans", "DejaVu Serif"]
SERIF = {"Times New Roman", "Cambria", "Georgia", "Palatino Linotype", "Garamond", "STIXGeneral", "DejaVu Serif"}
LINESTYLES = {"solid": "-", "dashed": (0, (5, 2.5)), "dotted": (0, (1, 1.6)), "dashdot": (0, (5, 2, 1, 2)),
              "longdash": (0, (9, 3))}
MARKERS = {"none": "", "circle": "o", "square": "s", "triangle": "^", "diamond": "D", "cross": "x", "plus": "+",
           "star": "*", "down": "v"}
LEGEND_LOCS = {"best", "upper right", "upper left", "lower left", "lower right", "center right", "center left",
               "upper center", "lower center", "center"}
MAX_POINTS = 400_000
LOCK = threading.Lock()                    # rcParams are global: one figure at a time

GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "varepsilon", "ζ": "zeta", "η": "eta",
         "θ": "theta", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "π": "pi", "ρ": "rho",
         "σ": "sigma", "τ": "tau", "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega", "Γ": "Gamma",
         "Δ": "Delta", "Θ": "Theta", "Λ": "Lambda", "Π": "Pi", "Σ": "Sigma", "Φ": "Phi", "Ψ": "Psi", "Ω": "Omega"}
SYMBOLS = {"∠": r"\angle", "∞": r"\infty", "∂": r"\partial", "∇": r"\nabla", "∝": r"\propto"}
SUBS = dict(zip("₀₁₂₃₄₅₆₇₈₉₊₋ₐₑₒₓₙₘₚₛₜ", "0123456789+-aeoxnmpst"))
SUPS = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ", "0123456789+-n"))
_LETTERS = "A-Za-z" + "".join(GREEK)
_WORD = re.compile(rf"([{_LETTERS}]+)(?:([{''.join(SUBS)}]+)|_\{{?([A-Za-z0-9]+)\}}?)?([{''.join(SUPS)}]+)?([′″']*)")


def _fonts():
    """The candidate fonts that this PC has (matplotlib's own STIX and DejaVu are always there)."""
    from matplotlib import font_manager as fm
    out = []
    for f in FONTS:
        try:
            fm.findfont(fm.FontProperties(family=f), fallback_to_default=False)
            out.append(f)
        except Exception:
            pass
    return out


_FONT_CACHE = []


def fonts():
    if not _FONT_CACHE:
        _FONT_CACHE.extend(_fonts())
    return list(_FONT_CACHE)


def tex(s):
    """Unicode symbols to mathtext: 'S₁₁ (dB)' -> '$S_{11}$ (dB)', 'ε′' -> "$\\varepsilon'$", 'TE₁₀' -> '$\\mathrm{TE}_{10}$'."""
    s = str(s or "")
    if "$" in s:
        return s

    def word(m):
        base, sub_u, sub_a, sup, primes = m.groups()
        sub = "".join(SUBS[c] for c in sub_u) if sub_u else sub_a
        greek = any(c in GREEK for c in base)
        if not (sub or sup or primes or greek):
            return m.group(0)
        if len(base) == 1 or all(c in GREEK for c in base):
            b = "".join(rf"\{GREEK[c]}" if c in GREEK else c for c in base)
            b = b if len(base) == 1 or base[0] not in GREEK else b + " "
        elif len(base) == 2 and base[0] in GREEK and base[1].isupper():          # ΔS, ΔT: Greek + a variable
            b = rf"\{GREEK[base[0]]} {base[1]}"
        else:
            parts = re.split(f"([{''.join(GREEK)}])", base)
            b = "".join(rf"\{GREEK[p]}" if p in GREEK else (rf"\mathrm{{{p}}}" if p else "") for p in parts)
        out = b
        if sub:
            out += "_{" + (sub if (sub.isdigit() or len(sub) == 1) else rf"\mathrm{{{sub}}}") + "}"
        if sup:
            out += "^{" + "".join(SUPS[c] for c in sup) + "}"
        out += "".join("'" if c in "′'" else "''" for c in primes)
        return "$" + out.strip() + "$"

    out = _WORD.sub(word, s)
    for k, v in SYMBOLS.items():                 # glyphs that text fonts such as Times New Roman lack
        out = out.replace(k, f"${v}$")
    return re.sub(r"\$\s*\$", " ", out).replace("$ $", " ")     # merge neighbouring math runs


def _num(v, default=None):
    try:
        v = float(v)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _clean_xy(s):
    x = np.array([_num(v, np.nan) for v in s.get("x", [])], float)
    y = np.array([_num(v, np.nan) for v in s.get("y", [])], float)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    if s.get("jump"):                      # wrapped phase: break the line where it jumps by more than 180°
        k = np.where(np.abs(np.diff(y)) > 180)[0]
        x, y = np.insert(x, k + 1, np.nan), np.insert(y, k + 1, np.nan)
    return x, y


def _flat(color, alpha):
    """An opaque colour that looks like `color` at `alpha` on white (EPS has no transparency)."""
    from matplotlib.colors import to_rgb
    r = np.array(to_rgb(color))
    return tuple(1 - alpha * (1 - r))


def _axis(ax, which, a, log):
    lim_lo, lim_hi = _num(a.get("min")), _num(a.get("max"))
    set_lim = ax.set_xlim if which == "x" else ax.set_ylim
    set_scale = ax.set_xscale if which == "x" else ax.set_yscale
    axis = ax.xaxis if which == "x" else ax.yaxis
    from matplotlib.ticker import AutoMinorLocator, LogLocator, MaxNLocator, MultipleLocator, NullLocator
    if log:
        set_scale("log")
        if lim_lo is not None and lim_lo <= 0:
            lim_lo = None
    if lim_lo is not None and lim_hi is not None and lim_hi > lim_lo:
        set_lim(lim_lo, lim_hi)
    step = _num(a.get("step"))
    if not log:
        lo, hi = (ax.get_xlim() if which == "x" else ax.get_ylim())
        if step and step > 0 and abs(hi - lo) / step <= 60:
            axis.set_major_locator(MultipleLocator(step))
        else:
            axis.set_major_locator(MaxNLocator(nbins=int(_num(a.get("nticks"), 6)), steps=[1, 2, 2.5, 5, 10]))
        axis.set_minor_locator(AutoMinorLocator() if a.get("minor", True) else NullLocator())
    elif not a.get("minor", True):
        axis.set_minor_locator(NullLocator())
    else:
        axis.set_minor_locator(LogLocator(subs="auto"))


def render(spec, fmt="pdf", dpi=600):
    """Draw one figure; returns (bytes, content type, notes)."""
    import matplotlib
    from matplotlib.figure import Figure

    fmt = str(fmt).lower()
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; use one of {', '.join(FORMATS)}")
    dpi = int(min(max(_num(dpi, 600), 50), 1200))
    w_mm = min(max(_num(spec.get("width_mm"), 88.9), 20), 400)
    h_mm = min(max(_num(spec.get("height_mm"), 66), 20), 400)
    series = [s for s in spec.get("series", []) if s.get("visible", True)][:64]
    if sum(len(s.get("x", [])) for s in series) > MAX_POINTS:
        raise ValueError("too many data points for one figure")
    rc, font, pt, notes, T, tick_dir, frame_lw = _style(spec, fmt)
    eps = fmt == "eps"
    mirror = bool(spec.get("mirror", True))
    with LOCK, matplotlib.rc_context(rc):
        fig = Figure(figsize=(w_mm / 25.4, h_mm / 25.4), dpi=dpi)
        return _draw_lines(fig, spec, series, fmt, dpi, rc, font, pt, notes, T, tick_dir, frame_lw, eps, mirror)


def _style(spec, fmt):
    """(rcParams, font, point size, notes, label typesetter, tick direction, frame width) of a figure spec."""
    notes = []
    font = str(spec.get("font") or "Arial")
    if font not in fonts():
        notes.append(f"the font {font} is not installed; DejaVu Sans was used")
        font = "DejaVu Sans"
    pt = min(max(_num(spec.get("font_pt"), 8), 4), 36)
    serif = font in SERIF
    math_on = spec.get("math", True)
    T = tex if math_on else (lambda s: str(s or "").replace("$", r"\$"))
    tick_dir = "in" if spec.get("ticks", "in") == "in" else "out"
    frame_lw = min(max(_num(spec.get("frame_pt"), 0.6), 0.2), 3)
    rc = {
        "font.family": [font, "DejaVu Serif" if serif else "DejaVu Sans"],     # per-glyph fallback for missing symbols
        ("font.serif" if serif else "font.sans-serif"): [font, "DejaVu Serif" if serif else "DejaVu Sans"],
        "font.size": pt, "axes.labelsize": pt, "axes.titlesize": pt, "xtick.labelsize": pt * 0.92,
        "ytick.labelsize": pt * 0.92, "legend.fontsize": pt * min(max(_num(spec.get("legend_scale"), 0.9), 0.5), 1.5),
        "mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
        "mathtext.sf": font, "mathtext.fallback": "stix" if serif else "stixsans",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path" if spec.get("svg_paths") else "none",
        "axes.linewidth": frame_lw, "xtick.direction": tick_dir, "ytick.direction": tick_dir,
        "xtick.major.width": frame_lw, "ytick.major.width": frame_lw, "xtick.minor.width": frame_lw * 0.75,
        "ytick.minor.width": frame_lw * 0.75, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.minor.size": 2, "ytick.minor.size": 2, "axes.unicode_minus": True, "lines.solid_capstyle": "butt",
        "axes.formatter.use_mathtext": True,
    }
    if font == "STIXGeneral":
        rc.update({"mathtext.fontset": "stix"})
    return rc, font, pt, notes, T, tick_dir, frame_lw


def _draw_lines(fig, spec, series, fmt, dpi, rc, font, pt, notes, T, tick_dir, frame_lw, eps, mirror):
    ax = fig.add_subplot(111)
    y2spec = spec.get("y2") or None
    has2 = bool(y2spec) and any(s.get("axis") == 2 for s in series)
    ax2 = ax.twinx() if has2 else None
    transparent = spec.get("background") == "transparent" and fmt in ("png", "pdf", "svg", "tiff")
    handles = []
    band = spec.get("band")
    if band and band.get("show", True):
        lo, hi = _num(band.get("lo")), _num(band.get("hi"))
        if lo is not None and hi is not None:
            col = band.get("color") or "#059669"
            h = ax.axhspan(lo, hi, facecolor=_flat(col, 0.12) if eps else col, alpha=1 if eps else 0.12,
                           edgecolor=col, linestyle=(0, (3, 2)), linewidth=0.6, zorder=0.5, label=T(band.get("label")))
            if band.get("label"):
                handles.append(h)
    for a in spec.get("areas", []):
        if not a.get("visible", True):
            continue
        x = np.array([_num(v, np.nan) for v in a.get("x", [])], float)
        lo = np.array([_num(v, np.nan) for v in a.get("lo", [])], float)
        hi = np.array([_num(v, np.nan) for v in a.get("hi", [])], float)
        n = min(len(x), len(lo), len(hi))
        al = min(max(_num(a.get("alpha"), 0.2), 0.02), 1)
        target = ax2 if (a.get("axis") == 2 and ax2) else ax
        h = target.fill_between(x[:n], lo[:n], hi[:n], facecolor=_flat(a.get("color", "#888"), al) if eps else a.get("color", "#888"),
                                alpha=1 if eps else al, linewidth=0, zorder=1, label=T(a.get("label")))
        if a.get("label"):
            handles.append(h)
    for s in series:
        x, y = _clean_xy(s)
        target = ax2 if (s.get("axis") == 2 and ax2) else ax
        mk = MARKERS.get(s.get("marker", "none"), "")
        lw = min(max(_num(s.get("lw"), 1.0), 0.1), 6)
        ls = LINESTYLES.get(s.get("ls", "solid"), "-")
        every = int(_num(s.get("mark_every"), 1) or 1)
        (h,) = target.plot(x, y, color=s.get("color", "#000"), lw=lw, ls=ls if s.get("line", True) else "none",
                           marker=mk or None, ms=min(max(_num(s.get("ms"), 3.5), 0.5), 20), markevery=max(every, 1),
                           mfc="white" if s.get("hollow", True) and mk not in ("x", "+") else s.get("color", "#000"),
                           mew=max(lw * 0.8, 0.5), zorder=3, label=T(s.get("label")), clip_on=True)
        if s.get("label") and s.get("legend", True):
            handles.append(h)
    xa, ya = spec.get("x", {}), spec.get("y", {})
    _axis(ax, "x", xa, bool(xa.get("log")))
    _axis(ax, "y", ya, bool(ya.get("log")))
    if ax2:
        _axis(ax2, "y", y2spec, bool(y2spec.get("log")))
        ax2.set_ylabel(T(y2spec.get("label")))
        ax2.tick_params(which="both", direction=tick_dir)
    ax.set_xlabel(T(xa.get("label")))
    ax.set_ylabel(T(ya.get("label")))
    ax.tick_params(which="both", top=mirror, right=mirror and not ax2, direction=tick_dir)
    grid = spec.get("grid", "major")
    if grid in ("major", "both"):
        ax.grid(True, which="major", color="#c8c8c8", lw=0.4, ls=(0, (2, 2)) if spec.get("grid_dashed", True) else "-")
    if grid == "both":
        ax.grid(True, which="minor", color="#e2e2e2", lw=0.3, ls=(0, (1, 2)))
    ax.set_axisbelow(True)
    if spec.get("show_title") and spec.get("title"):
        ax.set_title(T(spec["title"]), fontsize=pt * 1.05, pad=pt * 0.6)
    if spec.get("panel"):
        (ax2 or ax).text(_num(spec.get("panel_x"), 0.03), _num(spec.get("panel_y"), 0.95), T(spec["panel"]), transform=(ax2 or ax).transAxes,
                fontsize=pt * 1.1, fontweight="bold", va="top", ha="left", zorder=6,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.8) if not eps else dict(facecolor="white", edgecolor="none", pad=1.0))
    for t in spec.get("notes", [])[:20]:
        x, y = _num(t.get("x")), _num(t.get("y"))
        if x is None or y is None or not t.get("text"):
            continue
        ax.annotate(T(t["text"]), (x, y), xycoords="data", fontsize=pt * 0.9, zorder=6,
                    xytext=(_num(t.get("dx"), 0), _num(t.get("dy"), 0)), textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="#333") if t.get("arrow") else None)
    leg = spec.get("legend", {}) or {}
    loc = leg.get("loc", "best")
    if handles and loc != "none":
        kw = dict(frameon=bool(leg.get("frame", True)), ncol=int(min(max(_num(leg.get("ncol"), 1), 1), 8)),
                  handlelength=float(_num(leg.get("handlelength"), 2.2)), borderaxespad=0.5, columnspacing=1.2,
                  labelspacing=0.3, handletextpad=0.5, fancybox=False)
        if loc == "outside top":
            kw.update(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=int(min(max(_num(leg.get("ncol"), len(handles)), 1), 8)))
            if spec.get("show_title") and spec.get("title"):
                kw["bbox_to_anchor"] = (0.5, 1.08)
        elif loc == "outside right":
            kw.update(loc="center left", bbox_to_anchor=(1.12 if ax2 else 1.02, 0.5))
        else:
            kw["loc"] = loc if loc in LEGEND_LOCS else "best"
        lg = (ax2 or ax).legend(handles=handles, **kw)     # on the top axes, so right-axis curves pass under it
        if kw["frameon"]:
            lg.get_frame().set_linewidth(frame_lw * 0.8)
            lg.get_frame().set_edgecolor("#333333")
            lg.get_frame().set_alpha(1 if eps else 0.9)
        lg.set_zorder(10)
    fig.tight_layout(pad=0.3)
    return _save(fig, spec, fmt, dpi, transparent), FORMATS[fmt], notes


def _save(fig, spec, fmt, dpi, transparent=False):
    buf = io.BytesIO()
    kw = {"format": fmt, "dpi": dpi, "transparent": transparent}
    if fmt == "tiff":
        kw["pil_kwargs"] = {"compression": "tiff_lzw"}
    if fmt in ("pdf", "eps", "svg"):
        kw["metadata"] = {"Creator": "ShapeSpro"}
    if spec.get("tight", False):
        kw.update(bbox_inches="tight", pad_inches=0.02)
    fig.savefig(buf, **kw)
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------- Z_in plane
RL_LEVELS = (-10.0, -15.0, -20.0, -25.0, -30.0, -40.0)


def rl_circle(rl_db):
    """(centre on the real axis, radius) of the curve RL = rl_db in the plane of z = Z_in / Z0. RL = 20 log|G| and
    G = (z - 1) / (z + 1), so |G| = g is an Apollonius circle: centre (1 + g^2) / (1 - g^2), radius 2 g / (1 - g^2)
    (-10 dB: centre 1.222, radius 0.703, the real axis crossed at 0.519 and 1.925)."""
    g2 = 10 ** (rl_db / 10)
    return (1 + g2) / (1 - g2), 2 * np.sqrt(g2) / (1 - g2)


def _freq_marks(f, n=6):
    """(round frequencies inside the sweep, step): at most n values on a 0.1 / 0.2 / 0.25 / 0.5 / 1 / 2 ... GHz grid,
    the sweep's ends excluded (they have their own markers)."""
    f = np.asarray(f, float)
    span = f[-1] - f[0]
    for step in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 50):
        if span / step <= n:
            break
    vals = np.arange(np.ceil(f[0] / step) * step, f[-1] + 1e-9, step)
    tol = 0.02 * step
    return [float(v) for v in vals if f[0] + tol < v < f[-1] - tol], step


def render_zplane(spec, fmt="pdf", dpi=600):
    """The Z_in / Z0 plane of an absorber for print: the RL <= -10 dB region in filled bands (-10, -15, -20, -25,
    -30, -40 dB, each an exact circle, so the figure is fully vector), labelled iso-RL circles, the matched point
    Z_in = Z0, and the sample's Z_in(f) per polarization with labelled frequencies, start and end markers, the
    direction of increasing frequency and its best RL. spec: {"curves": [{"label", "re": [...], "im": [...],
    "color", "ls"}], "f_ghz": [...], "width_mm", "height_mm", "font", "font_pt", "cmap" ("blues" | "viridis" |
    "grey"), "re_max", "im_max", "freq_labels" (bool), "panel", "title", ...as render()}. Returns (bytes, type, notes)."""
    import matplotlib
    from matplotlib import cm
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    fmt = str(fmt).lower()
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; use one of {', '.join(FORMATS)}")
    dpi = int(min(max(_num(dpi, 600), 50), 1200))
    w_mm = min(max(_num(spec.get("width_mm"), 88.9), 30), 400)
    h_mm = min(max(_num(spec.get("height_mm"), 75), 30), 400)
    f = np.asarray([_num(v, np.nan) for v in spec.get("f_ghz", [])], float)
    curves = []
    for c in (spec.get("curves") or [])[:4]:
        re_ = np.asarray([_num(v, np.nan) for v in c.get("re", [])], float)
        im_ = np.asarray([_num(v, np.nan) for v in c.get("im", [])], float)
        n = min(len(re_), len(im_), len(f))
        if n >= 2:
            curves.append((c, re_[:n], im_[:n]))
    if not curves:
        raise ValueError("no Z_in curve to draw")
    rc, font, pt, notes, T, tick_dir, frame_lw = _style(spec, fmt)
    eps = fmt == "eps"
    allre = np.concatenate([c[1] for c in curves])
    allim = np.concatenate([c[2] for c in curves])
    ok = np.isfinite(allre) & np.isfinite(allim)
    re_max = _num(spec.get("re_max")) or float(np.clip(max(2.4, np.nanmax(allre[ok]) * 1.08 if ok.any() else 2.4), 2.4, 8))
    im_max = _num(spec.get("im_max")) or float(np.clip(max(1.2, np.nanmax(np.abs(allim[ok])) * 1.12 if ok.any() else 1.2), 1.2, 6))
    levels = list(RL_LEVELS)
    name = str(spec.get("cmap", "blues"))
    base = {"viridis": cm.viridis, "grey": cm.Greys, "blues": cm.Blues}.get(name, cm.Blues)
    tvals = np.linspace(0.18, 0.92, len(levels) - 1) if name != "viridis" else np.linspace(0.95, 0.15, len(levels) - 1)
    band_cols = [base(t) for t in tvals]                 # -10..-15 lightest ... -30..-40 darkest
    deep = base(0.98 if name != "viridis" else 0.05)     # below -40 dB
    line_col = "#111111"
    with LOCK, matplotlib.rc_context(rc):
        fig = Figure(figsize=(w_mm / 25.4, h_mm / 25.4), dpi=dpi)
        ax = fig.add_subplot(111)
        ax.set_xlim(0, re_max)
        ax.set_ylim(-im_max, im_max)
        ax.set_aspect("equal", adjustable="box")
        # filled bands: draw the circles from the outermost (-10 dB) in, each one darker
        for k, lv in enumerate(levels):
            c0, r = rl_circle(lv)
            col = band_cols[k] if k < len(band_cols) else deep
            ax.add_patch(Circle((c0, 0), r, facecolor=col, edgecolor="none", zorder=1))
        for k, lv in enumerate(levels[:-1]):
            c0, r = rl_circle(lv)
            ax.add_patch(Circle((c0, 0), r, facecolor="none", edgecolor=line_col if k == 0 else "#ffffff" if k > 1 else "#333333",
                                lw=frame_lw * (1.4 if k == 0 else 0.6), ls="-" if k == 0 else (0, (3, 2)), zorder=2))
            if lv not in (-10.0, -20.0, -30.0):                  # the others are read from the colour bar
                continue
            ang = np.radians({-10.0: 128, -20.0: 140, -30.0: 152}[lv])   # on the upper-left rim
            x, y = c0 + r * np.cos(ang), r * np.sin(ang)
            if 0 < x < re_max and y < im_max:
                ax.text(x, y, f"{lv:g} dB".replace("-", "−"), fontsize=pt * 0.72, ha="center", va="center", zorder=5,
                        color="#000" if k < 2 else "#fff", bbox=dict(boxstyle="round,pad=0.12", fc=band_cols[k] if not eps else band_cols[k],
                                                                       ec="none", alpha=1))
        ax.axhline(0, color="#777777", lw=frame_lw * 0.5, zorder=1.5)
        ax.plot([1], [0], marker="+", ms=pt * 0.8, mew=frame_lw * 1.3, color=line_col, zorder=6)
        ax.annotate(T("$Z_{in}=Z_0$"), (1, 0), xytext=(-4, -4), textcoords="offset points", fontsize=pt * 0.7, zorder=6,
                    ha="right", va="top", color="#000" if name == "grey" else "#fff")
        styles = ["-", (0, (5, 2.5)), (0, (1, 1.4)), (0, (5, 2, 1, 2))]
        defaults = ["#C1121F", "#1D4ED8", "#2F7D32", "#7B2CBF"]
        handles = []
        marks, step = _freq_marks(f, int(_num(spec.get("n_labels"), 5)))
        for i, (c, re_, im_) in enumerate(curves):
            col = c.get("color") or defaults[i % 4]
            ls = styles[i % 4] if c.get("ls") is None else LINESTYLES.get(c.get("ls"), "-")
            (h,) = ax.plot(re_, im_, color=col, lw=frame_lw * 2.2, ls=ls, zorder=7, label=T(c.get("label") or f"curve {i + 1}"),
                           solid_capstyle="round")
            handles.append(h)
            ax.plot(re_[0], im_[0], "o", ms=pt * 0.55, mfc="white", mec=col, mew=frame_lw * 1.4, zorder=8)
            ax.plot(re_[-1], im_[-1], "s", ms=pt * 0.5, mfc=col, mec=col, zorder=8)
            m = len(re_) // 2                                     # the direction of increasing frequency
            if m + 1 < len(re_) and np.all(np.isfinite([re_[m], im_[m], re_[m + 1], im_[m + 1]])):
                ax.add_patch(FancyArrowPatch((re_[m], im_[m]), (re_[m + 1], im_[m + 1]), arrowstyle="-|>",
                                             mutation_scale=pt * 1.3, color=col, lw=0, zorder=8))
            if spec.get("freq_labels", True):                   # ticks at round frequencies, interpolated on the curve
                for q, v in enumerate(marks):
                    xv, yv = np.interp(v, f, re_), np.interp(v, f, im_)
                    ax.plot(xv, yv, "o", ms=pt * 0.3, color=col, zorder=8)
                    if i == 0:
                        ax.annotate(f"{v:g}" + (" GHz" if q == 0 else ""), (xv, yv), xytext=(3, 3), textcoords="offset points",
                                    fontsize=pt * 0.66, color=col, zorder=9)
            rl = 20 * np.log10(np.maximum(np.abs((re_ + 1j * im_ - 1) / (re_ + 1j * im_ + 1)), 1e-12))
            if np.isfinite(rl).any() and spec.get("best", True):
                b = int(np.nanargmin(rl))
                ax.plot(re_[b], im_[b], marker="*", ms=pt * 0.95, mfc=col, mec="white", mew=0.4, zorder=9)
                if i == 0 or len(curves) == 1:
                    ax.annotate(f"{rl[b]:.1f} dB @ {f[b]:.2f} GHz".replace("-", "−", 1), (re_[b], im_[b]), xytext=(5, -10),
                                textcoords="offset points", fontsize=pt * 0.7, color=col, zorder=9)
        ax.set_xlabel(T(spec.get("x_label") or "Re($Z_{in}/Z_0$)"))
        ax.set_ylabel(T(spec.get("y_label") or "Im($Z_{in}/Z_0$)"))
        ax.tick_params(which="both", top=True, right=True, direction=tick_dir)
        ax.minorticks_on()
        # colour bar of the bands
        cmap = ListedColormap(band_cols[::-1])                # bins -40..-30 (darkest) up to -15..-10 (lightest)
        sm = cm.ScalarMappable(norm=BoundaryNorm(levels[::-1], cmap.N), cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.03, ticks=levels, spacing="uniform")
        cb.set_label(T("RL (dB)"), fontsize=pt)
        cb.ax.set_yticklabels([f"{v:g}".replace("-", "−") for v in levels])
        cb.ax.tick_params(labelsize=pt * 0.85, direction=tick_dir, width=frame_lw)
        cb.outline.set_linewidth(frame_lw)
        leg_extra = [Rectangle((0, 0), 1, 1, fc="none", ec=line_col, lw=frame_lw * 1.4)]
        labels = [h.get_label() for h in handles] + ["RL = −10 dB (|Γ| = 0.316)"]
        lg = ax.legend(handles + leg_extra, labels, loc=spec.get("legend_loc", "best"), frameon=True, fancybox=False,
                       fontsize=pt * 0.78, handlelength=2.0, borderaxespad=0.4, labelspacing=0.3)
        lg.get_frame().set_linewidth(frame_lw * 0.8)
        lg.get_frame().set_edgecolor("#333333")
        if spec.get("show_title") and spec.get("title"):
            ax.set_title(T(spec["title"]), fontsize=pt * 1.05)
        if spec.get("panel"):
            ax.text(0.03, 0.96, T(spec["panel"]), transform=ax.transAxes, fontsize=pt * 1.1, fontweight="bold", va="top", ha="left",
                    zorder=10, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        if spec.get("caption_note", True):
            notes.append(f"frequency labels every {step:g} GHz; open circle = {f[0]:.2f} GHz, filled square = {f[-1]:.2f} GHz")
        fig.tight_layout(pad=0.3)
        return _save(fig, spec, fmt, dpi), FORMATS[fmt], notes


# ---------------------------------------------------------------------------------------------- heatmaps
HEAT_CMAPS = {"jet": "jet", "turbo": "turbo", "viridis": "viridis", "plasma": "plasma", "inferno": "inferno",
              "magma": "magma", "cividis": "cividis", "grey": "Greys", "rdylbu": "RdYlBu_r", "coolwarm": "coolwarm",
              "spectral": "Spectral_r", "blues": "Blues"}
MAX_CELLS = 250_000


def _grid(v, ny, nx):
    a = np.asarray([[_num(t, np.nan) for t in row] for row in (v or [])], float)
    if a.shape != (ny, nx):
        raise ValueError(f"heatmap grid is {a.shape}, expected {(ny, nx)}")
    return a


def render_heatmap(spec, fmt="pdf", dpi=600):
    """A thickness x frequency map (RL, absorption, delta function) for print. spec: {"x": [nx], "y": [ny],
    "z": [[ny x nx]], "vmin", "vmax", "cmap" (HEAT_CMAPS key), "reverse", "shading" ("smooth" | "cells"), "cbar"
    ("right" | "top" | "none"), "cbar_label", "cbar_nticks", "x_label", "y_label", "x_min", "x_max", "y_min",
    "y_max", "overlays": [{"kind": "contour", "level", "z" (optional other grid), "label"?} | {"kind": "line",
    "x", "y"} | {"kind": "hline", "y"} | {"kind": "point", "x", "y"}, each with "color", "ls", "lw" (pt), "on"],
    "contour_labels", "width_mm", "height_mm", "font", "font_pt", "ticks", "mirror", "minor", "panel", "title",
    "show_title"}. The colour map is rasterized at `dpi` inside vector files (axes, text and lines stay vector).
    Returns (bytes, type, notes)."""
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.ticker import AutoMinorLocator, MaxNLocator, NullLocator

    fmt = str(fmt).lower()
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; use one of {', '.join(FORMATS)}")
    dpi = int(min(max(_num(dpi, 600), 50), 1200))
    w_mm = min(max(_num(spec.get("width_mm"), 140), 30), 400)
    h_mm = min(max(_num(spec.get("height_mm"), 90), 30), 400)
    x = np.asarray([_num(v, np.nan) for v in spec.get("x", [])], float)
    y = np.asarray([_num(v, np.nan) for v in spec.get("y", [])], float)
    if len(x) < 2 or len(y) < 2 or len(x) * len(y) > MAX_CELLS:
        raise ValueError("the heatmap needs 2 or more points on each axis (and at most 250 000 cells)")
    z = _grid(spec.get("z"), len(y), len(x))
    rc, font, pt, notes, T, tick_dir, frame_lw = _style(spec, fmt)
    finite = z[np.isfinite(z)]
    vmin = _num(spec.get("vmin"), float(finite.min()) if finite.size else 0.0)
    vmax = _num(spec.get("vmax"), float(finite.max()) if finite.size else 1.0)
    if vmax <= vmin:
        vmax = vmin + 1e-9
    cmap = HEAT_CMAPS.get(str(spec.get("cmap", "jet")), "jet") + ("_r" if spec.get("reverse") else "")
    if cmap.endswith("_r_r"):
        cmap = cmap[:-4]
    mirror = bool(spec.get("mirror", True))
    with LOCK, matplotlib.rc_context(rc):
        fig = Figure(figsize=(w_mm / 25.4, h_mm / 25.4), dpi=dpi)
        ax = fig.add_subplot(111)
        smooth = spec.get("shading", "smooth") != "cells"
        im = ax.pcolormesh(x, y, np.clip(z, vmin, vmax) if smooth else z, cmap=cmap, vmin=vmin, vmax=vmax,
                           shading="gouraud" if smooth else "nearest", rasterized=True)
        for o in spec.get("overlays") or []:
            if not o.get("on", True):
                continue
            col = o.get("color") or "#000000"
            ls = LINESTYLES.get(o.get("ls", "solid"), "-")
            lw = min(max(_num(o.get("lw"), 1.0), 0.1), 6)
            kind = o.get("kind")
            if kind == "contour":
                zz = _grid(o["z"], len(y), len(x)) if o.get("z") is not None else z
                lv = _num(o.get("level"))
                if lv is None or not (np.nanmin(zz) < lv < np.nanmax(zz)):
                    notes.append(f"no contour at {lv:g}: the map does not reach that value" if lv is not None else "a contour without a level was skipped")
                    continue
                cs = ax.contour(x, y, zz, levels=[lv], colors=[col], linewidths=lw, linestyles=[ls])
                if spec.get("contour_labels") and o.get("label"):
                    ax.clabel(cs, fmt={lv: T(o["label"])}, fontsize=pt * 0.75, inline=True, inline_spacing=2)
            elif kind == "line":
                ox = np.asarray([_num(v, np.nan) for v in o.get("x", [])], float)
                oy = np.asarray([_num(v, np.nan) for v in o.get("y", [])], float)
                n = min(len(ox), len(oy))
                ax.plot(ox[:n], oy[:n], color=col, ls=ls, lw=lw)
            elif kind == "hline":
                ax.axhline(_num(o.get("y"), 0.0), color=col, ls=ls, lw=lw)
            elif kind == "point":
                ax.plot([_num(o.get("x"), 0.0)], [_num(o.get("y"), 0.0)], marker="o", ms=pt * 0.7, mfc="white",
                        mec=col, mew=lw, ls="none", zorder=5)
        ax.set_xlim(_num(spec.get("x_min"), float(x[0])), _num(spec.get("x_max"), float(x[-1])))
        ax.set_ylim(_num(spec.get("y_min"), float(y[0])), _num(spec.get("y_max"), float(y[-1])))
        ax.set_xlabel(T(spec.get("x_label", "Frequency (GHz)")))
        ax.set_ylabel(T(spec.get("y_label", "Thickness (mm)")))
        for a in (ax.xaxis, ax.yaxis):
            a.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
            a.set_minor_locator(AutoMinorLocator() if spec.get("minor", True) else NullLocator())
        ax.tick_params(which="both", direction=tick_dir, top=mirror, right=mirror)
        ax.set_axisbelow(False)
        where = spec.get("cbar", "right")
        if where != "none":
            cb = fig.colorbar(im, ax=ax, location="top" if where == "top" else "right", fraction=0.05, pad=0.03 if where == "right" else 0.04)
            cb.set_label(T(spec.get("cbar_label", "")), fontsize=pt)
            cb.ax.tick_params(labelsize=pt * 0.92, direction=tick_dir, width=frame_lw)
            (cb.ax.xaxis if where == "top" else cb.ax.yaxis).set_major_locator(MaxNLocator(nbins=int(_num(spec.get("cbar_nticks"), 6))))
            cb.outline.set_linewidth(frame_lw)
        if spec.get("show_title") and spec.get("title"):
            ax.set_title(T(spec["title"]), fontsize=pt * 1.05, pad=4 + (pt * 2.2 if where == "top" else 0))
        if spec.get("panel"):
            ax.text(0.02, 0.97, T(spec["panel"]), transform=ax.transAxes, fontsize=pt * 1.1, fontweight="bold", va="top",
                    ha="left", zorder=10, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        fig.tight_layout(pad=0.3)
        return _save(fig, spec, fmt, dpi), FORMATS[fmt], notes
