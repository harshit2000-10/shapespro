"""Builds the re-audit report (verification_2026-10-28_reaudit.json) after the fixes: the first report's checks,
with every check the fixes changed re-evaluated from the re-audit measurements (benchmarks with ShapeSpro's new
defaults and the gyroid study re-run with them). The verdict follows the specification's verdict logic."""
import json, os

here = os.path.dirname(os.path.abspath(__file__))
v1 = json.load(open(os.path.join(here, "verification_2026-10-27.json"), encoding="utf-8"))
RUN = "gyroid_eps0.75_1x1x1 (3.000 mm cell, 2 cells), Carbon-loaded PLA 8 - j4, conforming model, Medium, order 1, auto air line"


def ck(i, name, status, evidence, impact=None, fix=None):
    return {"id": i, "name": name, "status": status, "evidence": evidence, "impact": impact, "fix": fix}


changed = {c["id"]: c for c in [
    ck("A1.1", "Geometry units explicit and consistent", "PASS",
       "The STL is written in metres; ShapeSpro now holds the geometry check ('File unit inferred from the size') until the "
       "user confirms the size. Confirmed: 3.000 mm cell, 6.000 mm sample."),
    ck("A1.4", "S-parameter normalisation", "PASS",
       "Modal normalisation (TE10 projection over its discrete norm on the port mesh); the exported .s2p / .s1p state in a "
       "comment that the data are TE10-modal and that 'R 50' is only the format's required field."),
    ck("A3.3", "Number of port modes", "PASS",
       "6 modes treated exactly; their outgoing amplitudes at both port planes are reported per frequency with each mode's "
       "projection floor (Results > Higher-order modes at the ports)."),
    ck("A4.1", "Evanescent decay lengths at f_max", "PASS",
       "At 12.4 GHz: alpha_TE20 = 89.5 Np/m, L_req = ln(100)/alpha = 51.5 mm; TE01 27.5 mm, TE11/TM11 21.3 mm, TE30 14.4 mm."),
    ck("A4.2", "Air-line length vs L_req", "PASS",
       "Automatic air line (default): L1 = L2 = 51.5 mm = L_req. De-embedded with the air mesh's own calibrated phase "
       "constant (+0.0735 % of the analytic one), so the long lines add no phase error (C1: 0.14 deg)."),
    ck("A5.1", "De-embedding distance = air-line length", "PASS",
       "l1 = z1 = 51.5 mm and l2 = L - z2 = 51.5 mm are the variables that build the mesh."),
    ck("A5.2", "De-embedding sign", "PASS",
       "S x e^{+j beta_cal l} per port; empty guide after de-embedding: angle(S21) = -beta d within 0.14 deg (d = 5 mm)."),
    ck("A7.4", "Floquet port distance (software)", "PASS",
       "Port gap = max(dx, dy, 2 mm, lambda0,max/4) = 9.14 mm in X band; C12 |dS| <= 0.0023; lossless slab at 45 deg absorbs < 1e-6."),
    ck("B1.2", "Sample vs guide gaps", "WARN",
       "The model fills the guide (dx = dy = 0). ShapeSpro can now model side gaps (step 3: 0.1 / 0.3 mm per side at the y "
       "walls lowered a 2.7 slab's apparent eps by 3 / 8 %), but the printed sample's clearance is not known.",
       "A dy gap in series with E lowers the measured eps.", "Measure the clearance and enter it as the side gaps."),
    ck("B2.4", "Passivity of materials", "PASS",
       "eps'' = 4 > 0. ShapeSpro now refuses an active material (eps'' < 0 or mu'' < 0) before any solving, from the "
       "interface and the API."),
    ck("B2.6", "Coating model", "UNVERIFIED",
       "No coating declared for this sample. ShapeSpro now models coatings (R_s in ohm/sq per material: impedance sheet on "
       "conforming objects, surface conductance in the conforming unit cell); C6 ideal sheet |dS| 0.0017, C7 Salisbury "
       "null at f0, coated laminate exact, coated slab |dS| 0.008 vs the transfer matrix.",
       None, "State whether the printed sample is coated (thickness and sigma, or R_s)."),
    ck("B3.1", "Element size vs lambda_eff", "PASS",
       "Conforming model: the macro mesh holds the homogenized tensor (n = 1.55 at f_max): longest edge 1.106 mm <= "
       "lambda_eff/10 = 1.561 mm; air 2.12 mm <= 2.418 mm. The bulk carbon PLA (lambda/10 = 0.81 mm) is meshed only in the "
       "unit-cell solve, at h = 61 um."),
    ck("B3.2", "Geometric resolution of walls", "PASS",
       "Unit-cell solve on a mesh conforming to the walls: h = 61 um across 0.265 mm walls = 4.3 elements (>= 3; the floor is "
       "now 3 even when memory is short). Sub-cell averaging (not used here) agrees with it within 0.3 % on this gyroid."),
    ck("B3.3", "Mesh convergence history", "PASS",
       "Global refinement: Coarse (147k) -> Medium (213k) max |dS| 0.0041, Medium -> 1.5x (387k) 0.0012 (<= 0.01)."),
    ck("B3.4", "Convergence at f_max", "PASS", "|dS| evaluated at all 15 frequencies including 12.4 GHz."),
    ck("B3.5", "Independent 1.5x refinement", "PASS",
       "S11 minimum at the band edge 12.4 GHz at every level (shift 0 %); depth -9.52 -> -9.50 dB (0.02 dB)."),
    ck("B4.1", "Point density across absorption peaks", "PASS",
       "Metal-backed check solved adaptively and evaluated at 101 points: 52 lie in its -10 dB band (8.99-11.14 GHz)."),
    ck("B4.2", "Fast-sweep spot check", "PASS", "AAA fast sweep (14 solves) vs a discrete solve at all 15 frequencies: max |dS| < 5e-6."),
    ck("D1", "Absorption non-negative", "PASS", "A = 0.327 ... 0.466; the absorbed power from the fields matches 1 - |S11|^2 - |S21|^2."),
    ck("D2", "Lossless ablation", "PASS", "With eps = 8 + j0: A = 2.8e-5 ... 1.25e-4 (< 1e-3); empty guide within 1.4e-4."),
    ck("D3", "Smoothness", "PASS", "Max |dS| between adjacent points 0.032 (S11), 0.042 (S21); monotone."),
    ck("D4", "Quarter-wave position (metal-backed check)", "PASS",
       "Quarter-wave in the guide with eps'_eff 2.29, d = 6 mm: 9.31 GHz; FEM RL minimum -11.9 dB at 9.92 GHz (+6.6 %)."),
    ck("D5", "Effective-medium validity", "WARN",
       "cell / lambda_eff = 3.0 / 15.63 mm = 0.192 at 12.4 GHz (0.1-0.2); k p up to 1.19 rad ('caution').",
       "eps_eff is an approximate description near the top of the band.", None),
]}

checks = [changed.get(c["id"], c) for c in v1["checks"]]
benchmarks = [
    {"id": "C1", "status": "PASS", "max_error": "|S11| <= -52.9 dB; |S21| >= -0.0006 dB; phase 0.14 deg; power within 1.4e-4",
     "evidence": "103 mm empty guide (51.5 mm air lines, calibrated de-embedding), 6 modes, order 1."},
    {"id": "C2", "status": "PASS", "max_error": "||S11| - 1| = 1.0e-4; phase 0.23 deg", "evidence": "One-port, de-embedded onto the short."},
    {"id": "C3", "status": "PASS", "max_error": "phase 0.04 deg at 10.3 GHz (|S11| = 0.99995)", "evidence": "Plane lambda_g/4 in front of the short."},
    {"id": "C4", "status": "PASS", "max_error": "|dS11| 0.0025, |dS21| 0.0021, phase 0.15 deg",
     "evidence": "Solid periodic cell (2 x 2.5 mm) through the conforming-lattice path of the TPMS run; mesh resolution passes."},
    {"id": "C5", "status": "PASS", "max_error": "RL error 0.010 dB, |dGamma| 0.0025", "evidence": "Same slab, one-port."},
    {"id": "C6", "status": "PASS", "max_error": "|dS11| 0.0017, |dS21| 0.0013", "evidence": "Ideal resistive sheet (impedance-sheet boundary), R_s = 200 ohm."},
    {"id": "C7", "status": "PASS", "max_error": "null at 10.00 GHz (0.0 %), depth -62.9 dB", "evidence": "Sheet R_s = Z_TE10(10 GHz) lambda_g/4 in front of a short."},
    {"id": "C8", "status": "PASS", "max_error": "eps' 0.39 %, eps'' 0.23 %", "evidence": "NRW of the C4 run."},
    {"id": "C9", "status": "PASS", "max_error": "max |S11|^2 + |S21|^2 = 0.673", "evidence": "Re-audited gyroid run."},
    {"id": "C10", "status": "PASS", "max_error": "max |S21 - S12| = 1.7e-7", "evidence": "Re-audited gyroid run (fast-sweep interpolation per entry)."},
    {"id": "C11", "status": "PASS", "max_error": "|dS| 7.3e-4", "evidence": "Gyroid rotated 180 deg about z: no measurable anisotropy."},
    {"id": "C12", "status": "PASS", "max_error": "|dS11| 0.0023, |dS21| 0.0010", "evidence": "Floquet slab at normal incidence, port 9.1 mm away."},
    {"id": "C13", "status": "UNVERIFIED", "max_error": None, "evidence": "No VNA measurement of a solid printed block supplied."},
]

INVALID_IF_FAIL = {"A1.1", "A1.2", "A1.3", "A1.4", "A2.2", "A2.5", "A3.1", "A4.2", "A5.2", "B2.1", "B2.4", "B2.6", "B3.3"}
fails = [c["id"] for c in checks if c["status"] == "FAIL"] + [b["id"] for b in benchmarks if b["status"] == "FAIL"]
critical_unverified = [b["id"] for b in benchmarks if b["id"] in ("C1", "C2", "C4", "C9", "C10") and b["status"] == "UNVERIFIED"]
blocking = [i for i in fails if i in INVALID_IF_FAIL or i in ("C1", "C2", "C9", "C10")]
verdict = ("INVALID" if blocking else "INSUFFICIENT_DATA" if critical_unverified
           else "VALID_WITH_WARNINGS" if any(c["status"] == "WARN" for c in checks) else "VALID")
derived = dict(v1["derived_quantities"], lambda_eff_mid_mm=15.63, cell_to_lambda_eff_ratio=0.192,
               wall_thickness_mm={"mean": 0.225, "p5": 0.213, "cell_solve": 0.265}, elements_across_wall=4.3, L_used_mm=51.5)
report = {"simulation_id": RUN, "model_type": "waveguide_two_port", "overall_verdict": verdict,
          "derived_quantities": derived, "checks": checks, "benchmarks": benchmarks,
          "blocking_issues": blocking, "other_fails": [i for i in fails if i not in blocking],
          "missing_data": [
              "A5.3 / D7 / C13: WR-90 VNA S-parameters (calibration type, reference planes) of this sample and of a solid printed block",
              "B2.2: measured eps(f) of the carbon-loaded PLA filament in 8.2-12.4 GHz",
              "B2.6-B2.8: whether the printed sample carries a conductive coating (thickness and sigma, or R_s)",
              "B1.2: measured clearance between the printed sample and the WR-90 walls (then entered as side gaps)"],
          "correction_to_first_audit": "The first report's B3.2 compared the sub-cell run (eps 8 - j4) with a conforming run whose "
                                       "material had been edited to eps 5 - j3. With the same material the two models agree within 0.3 %.",
          "fixes_since_first_audit": [
              "automatic air line (ln(100)/alpha) with calibrated de-embedding", "discrete modal norms (waveguide, Floquet, NGSolve)",
              "Floquet ports >= lambda0,max/4 from the structure", "active materials refused", "inferred file units held until confirmed",
              "resolution rules per element order and a per-run resolution report", "air elements follow lambda0/24",
              ">= 3 elements across walls in the unit-cell solve", "port-mode amplitudes with projection floors",
              "adaptive dense metal-backed check", "Touchstone files labelled TE10-modal", "impedance-sheet coatings",
              "lateral sample gaps", "conforming-object refinement no longer leaks into the air lines"]}
with open(os.path.join(here, "verification_2026-10-28_reaudit.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1, ensure_ascii=False)
counts = {s: sum(1 for c in checks if c["status"] == s) for s in ("PASS", "WARN", "FAIL", "UNVERIFIED")}
print("verdict", verdict, counts, "benchmarks", {s: sum(1 for b in benchmarks if b["status"] == s) for s in ("PASS", "WARN", "UNVERIFIED")})
print("WARN:", [c["id"] for c in checks if c["status"] == "WARN"])
print("UNVERIFIED:", [c["id"] for c in checks if c["status"] == "UNVERIFIED"])
