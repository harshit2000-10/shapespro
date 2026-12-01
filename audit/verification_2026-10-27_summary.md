> **Superseded.** Every issue below has since been fixed; see `reaudit_2026-10-27_summary.md` and
> `verification_2026-10-28_reaudit.json` (VALID_WITH_WARNINGS). The B3.2 "29 %" comparison here was wrong: the two runs
> used different materials (8 − j4 and 5 − j3); with the same material the models agree within 0.3 %.

# Verification audit: gyroid_eps0.75, Carbon-loaded PLA, WR-90 two-port (sub-cell averaging)

Run audited: `projects/20261025-054023_gyroid_eps0.75_Carbon-loaded_PLA_3-D_fields_sub-cell_averagi`.
Full machine-readable report: `verification_2026-10-27.json`.

**Overall verdict: INVALID.** There are two blocking failures, both cheap to fix. The solver itself passes 11 of
13 benchmarks. C6 passes with a caveat: the 0.0136 is from emulating the sheet with a thin layer, not from the
solver. C13 cannot be run without a measurement.

**Blocking issues, most severe first**
1. **A4.2: port air lines are too short.** The gaps are 5 mm; 25.7 mm (0.5 × L_req for TE20 at 12.4 GHz) is
   needed. The measured effect is small: |ΔS| ≤ 0.0037 with 26 mm gaps and ≤ 0.0094 with 52 mm gaps.
   *Fix:* set the gap to 26 mm (52 mm for a PASS).
2. **A1.1: the geometry unit was inferred.** The STL is written in metres and was re-read by a size rule.
   *Fix:* confirm the cell is 3.000 mm, or reload with File units = m.

**Other failures (do not block, but limit the result)**
- **B3.2 / B3.1:** the walls (0.22 mm) are not resolved by 0.5–1.0 mm elements. The conforming model of the same
  sample gives ε_eff 1.773 − j0.530; this model gives 2.295 − j0.683 (+29 %). Refining the mesh converges
  (|ΔS| 0.0087), but to the averaged model.
- **D2:** the lossless ablation still shows A = 0.001–0.0024 of numerical loss, so A is uncertain by ±0.002.
- **A7.4:** Floquet ports sit 3 mm from the structure (λ/4 = 9.1 mm needed). This doesn't affect this run.

**What the results can be used for now:** comparison of S11, S21 and A with a TRL-calibrated WR-90 measurement,
within about 0.02 in |S|. That is TE₁₀ waveguide data (equivalent incidence angle 53°–32° across the band), not
free-space normal-incidence RL. ε_eff, the RCS and the angle maps are provisional: the model-form spread is 29 %
and cell/λ_eff = 0.19.

**The single next action:** measure this printed sample (and a solid printed block, C13) in WR-90 with TRL, and
compare against both material models. That settles the 29 % ε_eff question, which no mesh refinement can.
