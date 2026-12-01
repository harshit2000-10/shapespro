# Re-audit after the fixes (27 October 2026)

Configuration: the same gyroid (`gyroid_eps0.75_1x1x1.stl`, 3.000 mm cell confirmed, 2 cells, ε 8 − j4) with
ShapeSpro's new defaults: conforming material model, Medium, order 1, automatic 51.5 mm air lines,
de-embedding with the calibrated air-line phase constant, discrete modal norms.

**Verdict: VALID_WITH_WARNINGS** under the spec's own rules: 44 PASS, 9 WARN, 0 FAIL, 5 UNVERIFIED checks, and
12 of 13 benchmarks pass (C13 needs a measurement). Machine-readable report:
`verification_2026-10-28_reaudit.json` (built by `make_report_v2.py`).

## Previously blocking or failing, now passing

| Check | Before | After |
|---|---|---|
| A1.1 file unit | inferred silently | held until confirmed (Confirm size) |
| A4.2 air line | 5 mm (FAIL) | 51.5 mm = L_req (PASS) |
| B3.1 element size | 1.01 mm > 0.81 mm (FAIL) | slab 1.11 / 1.56 mm, air 2.12 / 2.42 mm (PASS) |
| B3.2 walls | 0.4 elements (FAIL) | 4.3 elements across the 0.265 mm walls in the cell solve (PASS) |
| D2 lossless | A up to 0.0024 (FAIL) | A ≤ 1.25×10⁻⁴ (PASS) |
| A7.4 Floquet port | 3 mm (FAIL) | ≥ 9.1 mm (PASS) |

## Benchmarks (new defaults)

| Test | Result |
|---|---|
| C1 empty guide | \|S11\| −52.9 dB, \|S21\| −0.0006 dB, phase 0.14°, power within 1.4×10⁻⁴ |
| C2 / C3 short and offset short | \|Γ\| error 1.0×10⁻⁴, phase 0.23° / 0.04° |
| C4 slab (conforming-lattice path) | \|ΔS\| 0.0025, phase 0.15° |
| C5 metal-backed slab | RL error 0.010 dB |
| C6 ideal sheet | \|ΔS\| 0.0017 (was a WARN at 0.0136) |
| C7 Salisbury screen | null at 10.00 GHz, −62.9 dB |
| C8 NRW round-trip | ε′ 0.39 %, ε″ 0.23 % |
| C9 / C10 | passivity 0.673 ≤ 1; \|S21 − S12\| 1.7×10⁻⁷ |
| C11 rotation by 180° | \|ΔS\| 7×10⁻⁴ |
| C12 Floquet slab | \|ΔS\| 0.0023 |
| C13 measured solid block | UNVERIFIED (no measurement supplied) |

## Gyroid study

- **Results:** ε_eff 2.291 − j0.695; A 0.327–0.466. The absorption from the fields matches the S-parameters.
- **Mesh convergence:** Coarse → Medium |ΔS| 0.0041, Medium → 1.5× 0.0012. The S11 minimum stays at
  −9.5 dB at the band edge.
- **Fast sweep:** 14 solves, \|ΔS\| 0 against the discrete sweep.
- **Metal-backed check:** 101 points, 52 of them in the −10 dB band (8.99–11.14 GHz); RL minimum
  −11.9 dB at 9.92 GHz; \|ΔΓ\| 0.0028.

## Remaining warnings

- **Effective medium (D5):** cell/λ_eff = 0.19 and k·p reaches 1.19 rad ("caution").
- **Material values (B2.2):** ε = 8 − j4 is a typical value, not a measurement. It is also a constant
  (non-dispersive) value.
- **Walls (A2.3):** PEC.
- **Other WARNs:** A1.4, A3.3, A4.3 and B1.1–B1.5 as before. Each is now reported, labelled or modellable,
  but not removed.

## Correction to the first audit

The "29 % model-form discrepancy" in the first audit compared runs with different materials. The earlier
conforming run used ε = 5 − j3. With the same material, the conforming and sub-cell models agree within 0.3 %.
