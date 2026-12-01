"""Builds the verification report (verification_2026-10-27.json) of the audited ShapeSpro run from the
audit measurements (benchmarks, variant runs, saved-run checks). Numbers are copied from the audit
outputs listed in `sources`; the formulas are those of the verification specification."""
import json, os

RUN = "20261025-054023_gyroid_eps0.75_Carbon-loaded_PLA_3-D_fields_sub-cell_averagi"


def ck(i, name, status, evidence, impact=None, fix=None):
    return {"id": i, "name": name, "status": status, "evidence": evidence, "impact": impact, "fix": fix}


checks = [
    # ---------------------------------------------------------------- A1
    ck("A1.1", "Geometry units explicit and consistent", "FAIL",
       "The STL holds coordinates of order 0.003 (metres). The import unit was 'mm'; ShapeSpro re-read the file as metres "
       "by a size-plausibility rule (logged note: 'Read in mm the shape would be 0.003 mm across ... taken as m: 3 mm'). "
       "The 3.000 mm cell is therefore an inference, not a declared unit.",
       "If the intended cell is not 3 mm, every result (thickness 6 mm, eps_eff, A) is for the wrong sample.",
       "Confirm the cell is 3.000 mm (or reload with File units = m explicitly). Software: ask for confirmation "
       "instead of silently re-reading the unit."),
    ck("A1.2", "Frequency unit and sweep coverage", "PASS",
       "GHz throughout (StudySettings f_min_ghz/f_max_ghz); 15 uniform points 8.2-12.4 GHz, step 0.3 GHz; the fast "
       "sweep solved 10 frequencies spread across the band (8.2 ... 12.4 GHz)."),
    ck("A1.3", "Time convention and loss sign", "PASS",
       "e^{+jwt} stated in waveguide.py and nrw.py; material eps = 8 - j4 (eps'' = 4 > 0); extracted eps_eff = "
       "2.295 - j0.683 (eps'' > 0)."),
    ck("A1.4", "S-parameter normalisation", "WARN",
       "Modal normalisation: S = <E, e_TE10>/<e_TE10, e_TE10> - 1 (waveguide.py). The exported .s2p header says "
       "'# HZ S RI R 50' although no 50-ohm renormalisation is applied.",
       "A tool reading the .s2p may treat the data as 50-ohm referenced.",
       "Write a comment line that the data are TE10-modal; or match the VNA's own export convention."),
    # ---------------------------------------------------------------- A2
    ck("A2.1", "Guide dimensions", "PASS", "a = 22.86 mm, b = 10.16 mm (WR-90)."),
    ck("A2.2", "Single-mode operating band", "PASS",
       "f_c,TE10 = 6.557 GHz, f_c,TE20 = 13.114 GHz. f_min = 8.2 >= 1.25 x 6.557 = 8.196 GHz (margin 0.004 GHz); "
       "f_max = 12.4 < 0.95 x 13.114 = 12.459 GHz; 6 port modes solved.",
       "Margins are thin at both ends; any band extension breaks this.", None),
    ck("A2.3", "Wall model", "WARN",
       "PEC walls (all boundary faces except the two port planes are Dirichlet). No TRL-calibrated measurement supplied.",
       "Wall loss (~0.01-0.03 dB per 10 cm of WR-90) is not modelled; acceptable only against TRL data at the sample faces.",
       "Provide the calibration type and reference planes of the comparison measurement."),
    ck("A2.4", "Guide interior is air", "PASS", "Port gaps are air (eps_r = 1, mu_r = 1); the solver requires air at the port planes."),
    ck("A2.5", "No PML/radiation boundary in the closed guide", "PASS",
       "Only the modal port operator acts on the two z-faces; all other boundaries are PEC."),
    ck("A2.6", "Axis and polarisation", "PASS", "Guide along z; TE10 profile sin(pi x / a) y-hat (E along the narrow dimension y)."),
    # ---------------------------------------------------------------- A3
    ck("A3.1", "Port faces span a x b on the outer boundary", "PASS",
       "Ports = all boundary faces on z = z_min and z = z_max (mesh.boundary_faces_on_plane)."),
    ck("A3.2", "Port mode profile and beta", "PASS",
       "Analytical TE10 profile (not a 2-D eigensolve). Verified: in a 15 mm empty guide with the run's mesh settings the "
       "FEM phase constant matches the analytical beta within 0.027 % (limit 0.5 %); |S11| <= -56.7 dB."),
    ck("A3.3", "Number of port modes", "WARN",
       "6 modes treated exactly (TE10, TE20, TE01, TE11, TM11, TE30); the rest take the TE10 admittance. Only TE10 "
       "S-parameters are reported; the higher-mode amplitudes (computed by mode_amplitudes) are not output.",
       "TE20 conversion by the asymmetric sample is invisible to the user.",
       "Report the per-mode amplitudes at both ports."),
    ck("A3.4", "Phase reference consistency", "PASS",
       "Same mode function at both ports; empty-guide S21 phase matches e^{-j beta L} within 0.051 deg (C1)."),
    ck("A3.5", "Excitation normalisation", "PASS",
       "Unit-amplitude TE10 (1 V/m peak); P_inc computed analytically (fields.incident_power). Each port excited by its "
       "own right-hand side of one factorization (one port driven per solution)."),
    # ---------------------------------------------------------------- A4
    ck("A4.1", "Evanescent decay lengths at f_max", "PASS",
       "At 12.4 GHz: alpha_TE20 = 89.5 Np/m (L_req = ln100/alpha = 51.5 mm), TE01 167.5 (27.5 mm), TE11/TM11 216.7 "
       "(21.3 mm), TE30 320.1 (14.4 mm). Over the 5 mm gap TE20 decays only 3.9 dB."),
    ck("A4.2", "Air-line length vs L_req", "FAIL",
       "L1 = L2 = 5.0 mm < 0.5 x L_req = 25.7 mm (6 modes solved). Measured impact: re-running with 26 mm gaps changed S "
       "by max |dS| = 0.0037; with 52 mm gaps by 0.0094 (this includes the numerical dispersion of 2 x 52 mm of air "
       "de-embedded with the analytical beta, 0.027 % beta error).",
       "Formally blocking. The measured effect is below 0.01 in |S|, but the rule is not met.",
       "Set the air gap to >= 26 mm (WARN level) or >= 52 mm (PASS); costs +72 % / +131 % unknowns here. "
       "Software: the default gap_mm = 5.0 violates this rule for WR-90 at 12.4 GHz."),
    ck("A4.3", "Symmetry / TE20 excitation", "WARN",
       "Gyroid assumed asymmetric. The tiling starts at x = y = 0 with 7.62 x 3.39 cells, so partial cells sit only at "
       "x = a and y = b: the sample is asymmetric about x = a/2 and excites TE20 (absorbed exactly by the 6-mode port)."),
    # ---------------------------------------------------------------- A5
    ck("A5.1", "De-embedding distance = air-line length", "PASS",
       "l1 = z1 = gap_mm = 5.000 mm and l2 = L - z2 = 5.000 mm are the same variables that build the mesh (study._two_port)."),
    ck("A5.2", "De-embedding sign", "PASS",
       "S x e^{+j beta l} per port. Empty-guide test: after de-embedding, angle(S21) = -beta d within 0.051 deg (d = 5 mm, not 15 mm)."),
    ck("A5.3", "Reference planes vs calibration", "UNVERIFIED",
       "No measurement supplied.", None, "Supply VNA data with calibration type and reference-plane location."),
    # ---------------------------------------------------------------- A6
    ck("A6.1", "Metal-backed: sample on the short", "PASS",
       "Metal-backed check: the guide is closed (terminate = 'short') at the sample's back face z2; no gap."),
    ck("A6.2", "No leakage in the one-port model", "PASS", "No second port exists in the one-port solve; S21 is identically 0."),
    ck("A6.3", "RL at the de-embedded plane", "PASS", "Gamma de-embedded to the sample front face (same deembed function)."),
    ck("A6.4", "TE10 (oblique) vs free-space RL", "WARN",
       "The metal-backed check reports the equivalent TE angle (theta = 53.1 / 39.5 / 31.9 deg at 8.2 / 10.3 / 12.4 GHz). "
       "The RCS and the Angle x frequency maps are free-space predictions from the homogenized eps_eff (labelled as such).",
       "Those free-space results inherit D5 (cell/lambda_eff = 0.19) and the 29 % model-form spread (B3.2).",
       "Treat RCS and angle maps as provisional until eps_eff is validated (C13 or a resolved full-wave model)."),
    # ---------------------------------------------------------------- A7 (Floquet: not used in this run; software-level)
    ck("A7.1", "Floquet periodic pairs (software)", "PASS", "Bloch-periodic node map on a structured box mesh with exp(-j kt.d) phase (floquet.py). Not used in the audited run."),
    ck("A7.2", "No PEC/PMC symmetry walls (software)", "PASS", "Floquet cell uses Bloch walls only; no PEC/PMC symmetry planes."),
    ck("A7.3", "Grating-lobe condition (software)", "PASS", "p = 3 mm < lambda0,min/(1 + sin 60 deg) = 12.96 mm."),
    ck("A7.4", "Floquet port distance (software)", "FAIL",
       "Port gap = max(dx, dy, 2 mm) = 3 mm < lambda0,max/4 = 9.14 mm; 9 Floquet orders kept (propagating + evanescent). "
       "C12 (normal incidence) still passes with |dS| <= 0.0018.",
       "Floquet runs at oblique incidence or with strongly scattering cells may carry port-truncation error.",
       "Software: set the Floquet gap to >= lambda0,max/4."),
    ck("A7.5", "Floquet backing (software)", "PASS", "Metal backing = PEC wall right behind the stack; 'none' = second Floquet port."),
    # ---------------------------------------------------------------- B1
    ck("B1.1", "Geometry integrity and faceting", "WARN",
       "STL, 418,636 facets: watertight, manifold (geometry gate passed); intersection screen complete, 0 pairs among "
       "416,171 candidates. Facet edge median 22 um, p95 31 um; chord sagitta <= 1.1 um for a 0.11 mm curvature radius."),
    ck("B1.2", "Sample vs guide gaps", "WARN",
       "The model fills the guide exactly (periodic tiling over a x b: dx = dy = 0 by construction). ShapeSpro has no "
       "option for a lateral air gap, so a real sample's gaps cannot be modelled.",
       "Limits agreement with measurement (a dy gap in series with E_y lowers apparent eps).",
       "Measure the printed sample's gaps; software: add a lateral-gap option."),
    ck("B1.3", "Thickness and face perpendicularity", "PASS", "d = 2 cells x 3.000 mm = 6.000 mm; faces are the z-planes of the tiling."),
    ck("B1.4", "Lattice orientation", "PASS",
       "Cell axes = guide axes (x broad wall, y along E, z along k), no rotation applied. Gyroid surface fabric isotropic "
       "(<n^2> = 0.333 / 0.333 / 0.333); a 180 deg rotation about z changes S by <= 4.3e-4."),
    ck("B1.5", "Cell count and truncation", "WARN",
       "7.62 x 3.39 x 2 cells (stated in the run log); the partial cells (0.62, 0.39) lie only at x = a and y = b.",
       "Asymmetric truncation; a real sample cut differently will differ.", "Report or centre the truncation."),
    ck("B1.6", "Porosity vs design", "PASS",
       "CAD solid fraction 0.2509 vs design 0.25 (porosity 0.75 assumed from the file name 'eps0.75'): 0.4 % off; meshed 25.0 %."),
    # ---------------------------------------------------------------- B2
    ck("B2.1", "Every region has a material", "PASS", "Sample body -> 'Carbon-loaded PLA (typical)'; cell voids and guide -> Air (explicit)."),
    ck("B2.2", "Substrate eps source", "WARN",
       "eps = 8 - j4 from the built-in library, source 'typical value', note 'replace with your measured NRW data'; no measured curve.",
       "eps_eff and A scale with this assumed value.", "Measure the filament (NRW, solid block) and use that material."),
    ck("B2.3", "Non-magnetic assumption", "PASS", "mu_r = 1; carbon-loaded PLA has no magnetic filler."),
    ck("B2.4", "Passivity of materials", "PASS",
       "eps'' = 4 > 0 in this run. Software finding: the run API accepted an ACTIVE material (eps = 8 + j4) during this "
       "audit session and completed a run with A = -0.66 (flagged only by the validity note). The interface always "
       "writes eps'' with the passive sign; the API does not check it.",
       "Scripted or imported projects can produce unphysical runs.", "Software: refuse eps'' < 0 or mu'' < 0 at run time."),
    ck("B2.5", "Causal dispersion model", "WARN",
       "Constant eps over 8.2-12.4 GHz (no dispersion model). The extracted eps_eff passes the Kramers-Kronig check "
       "(0.44 % rms), but a constant complex eps is not causal outside a narrow band."),
    ck("B2.6", "Coating model", "UNVERIFIED",
       "No coating in the model (bulk-loaded filament). ShapeSpro has no impedance-sheet or layered-impedance boundary; "
       "a coating can only be meshed as a separate thin body.",
       "If the physical sample is MWCNT-coated, the model is incomplete.", "State whether the sample is coated; give t and sigma."),
    ck("B2.7", "Coating elements through thickness", "UNVERIFIED", "No coating modelled."),
    ck("B2.8", "Coating uniformity", "UNVERIFIED", "No coating modelled."),
    # ---------------------------------------------------------------- B3
    ck("B3.1", "Element size vs lambda_eff", "FAIL",
       "lambda_eff,min = 24.18 mm / sqrt|8 - j4| = 8.08 mm -> limit 0.808 mm (order 1). Sample region: max edge 1.013 mm, "
       "p95 0.873 mm, mean 0.650 mm. Air: max 1.97 mm < 2.42 mm (lambda0,min/10).",
       "Phase error in the solid regions (mixed elements carry the averaged eps).",
       "Use element order 2 (lambda/5 rule) or a finer sample mesh."),
    ck("B3.2", "Geometric resolution of walls", "FAIL",
       "Walls 0.225 mm mean (0.213 mm p5) vs elements 0.50 mm target (0.65 mm mean edge): about 0.4 elements across a "
       "wall (>= 3 required); sub-cell averaging, straight elements. Model-form check: the conforming model "
       "(exact walls in the cell solve) of the same sample gives eps_eff = 1.773 - j0.530, the audited model "
       "2.295 - j0.683 (+29 % in eps'); R 0.183 vs 0.204, T 0.432 vs 0.414, A 0.385 vs 0.381.",
       "eps_eff is model-dependent at the 29 % level; the S-parameters at the 0.02 level.",
       "Resolve the walls (conforming full-wave on a reduced sample) or validate against measurement (C13)."),
    ck("B3.3", "Mesh convergence history", "PASS",
       "No adaptive loop; replaced by global refinement: Coarse (30k unknowns) -> Medium (97k) max |dS| = 0.0047, "
       "Medium -> 1.5x (323k) max |dS| = 0.0087 (<= 0.01).",
       "Converges to the sub-cell-averaged model, not necessarily to the true geometry (see B3.2).", None),
    ck("B3.4", "Convergence at f_max", "PASS", "|dS| evaluated at all 15 frequencies including 12.4 GHz (0.0017 S11 / 0.0087 S21 at f_max)."),
    ck("B3.5", "Independent 1.5x refinement", "PASS",
       "S11 minimum stays at the band edge 12.4 GHz (no in-band resonance; shift 0 %); depth -9.41 -> -9.37 dB (0.04 dB)."),
    # ---------------------------------------------------------------- B4
    ck("B4.1", "Point density across absorption peaks", "WARN",
       "Two-port: no -10 dB feature (S11 min -9.41 dB). Metal-backed check: -10 dB band about 9.4-10.6 GHz holds 3 of the "
       "8 check frequencies (< 10).", None, "Raise 'Check points' to >= 25 for the metal-backed curve."),
    ck("B4.2", "Fast-sweep spot check", "PASS",
       "AAA fast sweep (10 solves) vs discrete solves at all 15 frequencies (5 interpolated): max |dS| = 5.2e-7 (< 0.005)."),
    # ---------------------------------------------------------------- D
    ck("D1", "Absorption non-negative", "PASS", "A = 0.3217 ... 0.4581 over the band (min 0.3217)."),
    ck("D2", "Lossless ablation", "FAIL",
       "With eps = 8 + j0 the computed A = 0.0009 ... 0.0024 (limit 1e-3). The empty guide (C1) shows the same floor: "
       "|S11|^2 + |S21|^2 = 0.9985.",
       "Numerical power non-conservation of about 0.002: A is uncertain by +-0.002.",
       "Investigate the port projection / modal-norm discretization (order 2 likely reduces it)."),
    ck("D3", "Smoothness", "PASS", "Max |dS| between adjacent points 0.033 (S11), 0.042 (S21); monotone curves, no spikes."),
    ck("D4", "Quarter-wave position (metal-backed check)", "PASS",
       "Quarter-wave in the guide with eps'_eff = 2.295, d = 6 mm: beta_s d = pi/2 at 9.31 GHz; FEM RL minimum -11.6 dB at "
       "10.0 GHz (+7.4 %, < 20 %)."),
    ck("D5", "Effective-medium validity", "WARN",
       "cell / lambda_eff = 3.0 mm / 15.62 mm = 0.192 at 12.4 GHz (0.1-0.2); ShapeSpro's own check: k p up to 1.19 rad, 'caution'.",
       "eps_eff is an approximate description; NRW values are band-dependent.", None),
    ck("D6", "NRW branch", "PASS",
       "d / (lambda_g,eff / 2) = 0.42 ... 0.71 < 1, so branch n = 0 (unwrapped phase) is the only one; KK consistent."),
    ck("D7", "Agreement with measurement", "UNVERIFIED", "No measurement supplied.", None, "Supply WR-90 VNA S-parameters of this sample."),
]

benchmarks = [
    {"id": "C1", "status": "PASS", "max_error": "|S11| <= -56.7 dB; |S21| >= -0.0067 dB; phase 0.051 deg",
     "evidence": "15 mm guide, 5 mm air 'sample' region at 0.4 mm, h_air 1 mm, 6 modes, order 1; de-embedded 5 + 5 mm."},
    {"id": "C2", "status": "PASS", "max_error": "||S11| - 1| = 0.0015; phase 0.054 deg", "evidence": "One-port, short 10 mm from the port, de-embedded onto the short."},
    {"id": "C3", "status": "PASS", "max_error": "phase 0.026 deg at 10 GHz (|S11| = 0.9985)", "evidence": "Reference plane lambda_g/4 = 9.93 mm in front of the short."},
    {"id": "C4", "status": "PASS", "max_error": "|dS11| 0.0016, |dS21| 0.0016, phase 0.11 deg",
     "evidence": "Block 22.86 x 10.16 x 5 mm, eps 4 - j0.4, full software pipeline (run_study, audited settings); reference with Z0 = j w mu0 / gamma0."},
    {"id": "C5", "status": "PASS", "max_error": "RL error 0.007 dB, |dGamma| 0.0017", "evidence": "Same slab, one-port; Z_in = Z_s tanh(gamma_s d). Minimum RL in band -5.1 dB (no deep minimum)."},
    {"id": "C6", "status": "WARN", "max_error": "|dS11| 0.0091, |dS21| 0.0136 vs ideal sheet",
     "evidence": "No impedance-sheet boundary in ShapeSpro: emulated by a 0.1 mm layer with sigma = 50 S/m (t/delta = 0.13-0.16). "
                 "The exact finite-layer solution differs from the ideal sheet by 0.0096 / 0.0125, so the deviation is the emulation, not the solver."},
    {"id": "C7", "status": "PASS", "max_error": "null at 9.953 GHz (-0.47 %), depth -54.1 dB",
     "evidence": "Sheet R_s = Z_TE10(10 GHz) = 499 ohm (0.1 mm layer) lambda_g/4 = 9.93 mm in front of a short."},
    {"id": "C8", "status": "PASS", "max_error": "eps' 0.13 %, eps'' 1.24 %", "evidence": "NRW of the C4 run: mean eps = 4.003 - j0.404."},
    {"id": "C9", "status": "PASS", "max_error": "max |S11|^2 + |S21|^2 = 0.678 (port 1), 0.678 (port 2)", "evidence": "Audited run, all 15 frequencies."},
    {"id": "C10", "status": "PASS", "max_error": "max |S21 - S12| = 1.1e-14", "evidence": "Audited run. Structural: the FEM system is complex symmetric."},
    {"id": "C11", "status": "PASS", "max_error": "|dS11| 4.3e-4, |dS21| 6.7e-5", "evidence": "Gyroid rotated 180 deg about z, same settings: no measurable anisotropy."},
    {"id": "C12", "status": "PASS", "max_error": "|dS11| 0.0007, |dS21| 0.0018", "evidence": "Floquet, 3 x 3 mm cell, 5 mm slab eps 4 - j0.4, normal incidence vs free-space slab formula."},
    {"id": "C13", "status": "UNVERIFIED", "max_error": None, "evidence": "No VNA measurement of a solid printed block supplied."},
]

fails = [c["id"] for c in checks if c["status"] == "FAIL"]
blocking_list = {"A1.1", "A1.2", "A1.3", "A1.4", "A2.2", "A2.5", "A3.1", "A4.2", "A5.2", "B2.1", "B2.4", "B2.6", "B3.3"}
report = {
    "simulation_id": RUN,
    "model_type": "waveguide_two_port",
    "overall_verdict": "INVALID",
    "derived_quantities": {
        "fc_TE10_GHz": 6.557, "fc_next_mode_GHz": 13.114, "next_mode": "TE20",
        "lambda_g_mm_at_fmin": 60.89, "lambda_g_mm_at_fmax": 28.49,
        "theta_equiv_deg": {"fmin": 53.1, "fcenter": 39.5, "fmax": 31.9},
        "L_req_mm": 51.5, "skin_depth_um": {"fmin": None, "fmax": None},
        "lambda_eff_min_mm": 8.08, "cell_to_lambda_eff_ratio": 0.192,
        "Z_TE10_ohm": {"fmin": 627.4, "fcenter": 488.5, "fmax": 443.9},
        "wall_thickness_mm": {"mean": 0.225, "p5": 0.213}, "elements_across_wall": 0.4,
    },
    "checks": checks,
    "benchmarks": benchmarks,
    "blocking_issues": [i for i in fails if i in blocking_list],
    "other_fails": [i for i in fails if i not in blocking_list],
    "missing_data": [
        "A1.1: confirmation that the gyroid cell is 3.000 mm (the STL is in metres, unit inferred)",
        "A5.3 / D7 / C13: WR-90 VNA S-parameters (calibration type, reference planes) of this sample and of a solid printed block",
        "B2.2: measured eps(f) of the carbon-loaded PLA filament in 8.2-12.4 GHz",
        "B2.6-B2.8: whether the printed sample carries a conductive coating (thickness, sigma)",
        "B1.2: measured lateral gaps between the printed sample and the WR-90 walls",
    ],
    "software_findings": [
        "Run API accepts active materials (eps'' < 0): a run completed with A = -0.66 (B2.4).",
        "Default air gap 5 mm < 0.5 L_req (25.7 mm) for WR-90 at 12.4 GHz (A4.2); measured effect <= 0.009 in |S|.",
        "Floquet port gap 3 mm < lambda0,max/4 = 9.14 mm (A7.4).",
        "STL unit re-read by a plausibility rule without confirmation (A1.1).",
        "Touchstone export labelled 'R 50' for modal-normalised data (A1.4).",
        "Higher-order port-mode amplitudes computed but not reported (A3.3).",
        "No impedance-sheet / layered-impedance boundary for thin coatings (B2.6, C6).",
        "Sub-cell averaging leaves 0.22 mm walls unresolved; conforming vs averaged eps_eff differ by 29 % (B3.2).",
        "Lossless power floor ~0.002 (D2); empty-guide |S11|^2 + |S21|^2 = 0.9985 (C1).",
        "Metal-backed check uses 8 frequencies by default: < 10 points across its -10 dB band (B4.1).",
    ],
    "sources": {"audited_run": "ShapeSpro/projects/" + RUN,
                "benchmarks": "audit_bench.py / audit_bench2.py (scratch)", "variants": "audit_tpms.py (scratch)"},
}
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "verification_2026-10-27.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=1, ensure_ascii=False)
counts = {s: sum(1 for c in checks if c["status"] == s) for s in ("PASS", "WARN", "FAIL", "UNVERIFIED")}
print(counts, "benchmarks", {s: sum(1 for b in benchmarks if b["status"] == s) for s in ("PASS", "WARN", "UNVERIFIED")})
print("blocking", report["blocking_issues"], "other fails", report["other_fails"])
