# ShapeSpro exact-solution benchmark (20261118)

21 of 21 checks within their limits.

| Case | Material / setup | Metric | Value | Limit | Note |
|---|---|---|---|---|---|
| A | PTFE-like  e=2.1 | max |dS| (all four S) | 0.00014 | 0.01 | PASS; 19,290 unknowns, 10 s, mesh bar 0.0010 |
| B | PTFE-like  e=2.1 | eps_eff error (max, %) | 0.00876% | 1 | PASS;  |
| C | PTFE-like  e=2.1 | RL: max |dGamma| | 0.00007 | 0.01 | PASS; RLmin exact 0.00 dB, from FEM eps -0.00 dB |
| A | PLA  e=2.7-0.03j | max |dS| (all four S) | 0.00009 | 0.01 | PASS; 22,972 unknowns, 17 s, mesh bar 0.0016 |
| B | PLA  e=2.7-0.03j | eps_eff error (max, %) | 0.01134% | 1 | PASS;  |
| C | PLA  e=2.7-0.03j | RL: max |dGamma| | 0.00004 | 0.01 | PASS; RLmin exact -0.28 dB, from FEM eps -0.28 dB |
| A | lossy  e=6-1.5j | max |dS| (all four S) | 0.00009 | 0.01 | PASS; 39,708 unknowns, 24 s, mesh bar 0.0003 |
| B | lossy  e=6-1.5j | eps_eff error (max, %) | 0.01318% | 1 | PASS;  |
| C | lossy  e=6-1.5j | RL: max |dGamma| | 0.00008 | 0.01 | PASS; RLmin exact -9.85 dB, from FEM eps -9.85 dB |
| A | carbon PLA  e=8-4j | max |dS| (all four S) | 0.00008 | 0.01 | PASS; 42,700 unknowns, 27 s, mesh bar 0.0019 |
| B | carbon PLA  e=8-4j | eps_eff error (max, %) | 0.01782% | 1 | PASS;  |
| C | carbon PLA  e=8-4j | RL: max |dGamma| | 0.00014 | 0.01 | PASS; RLmin exact -23.31 dB, from FEM eps -23.30 dB |
| A | high-e  e=12-0.5j | max |dS| (all four S) | 0.00020 | 0.01 | PASS; 83,696 unknowns, 68 s, mesh bar 0.0009 |
| B | high-e  e=12-0.5j | eps_eff error (max, %) | 0.00621% | 1 | PASS;  |
| C | high-e  e=12-0.5j | RL: max |dGamma| | 0.00003 | 0.01 | PASS; RLmin exact -0.53 dB, from FEM eps -0.53 dB |
| D | slab e=6-1.5j, 4 mm on metal TE 0 deg | max |d|r|| | 0.00008 | 0.01 | PASS;  |
| D | slab e=6-1.5j, 4 mm on metal TM 0 deg | max |d|r|| | 0.00008 | 0.01 | PASS;  |
| D | slab e=6-1.5j, 4 mm on metal TE 30 deg | max |d|r|| | 0.00004 | 0.01 | PASS;  |
| D | slab e=6-1.5j, 4 mm on metal TM 30 deg | max |d|r|| | 0.00003 | 0.01 | PASS;  |
| D | slab e=6-1.5j, 4 mm on metal TE 45 deg | max |d|r|| | 0.00001 | 0.01 | PASS;  |
| D | slab e=6-1.5j, 4 mm on metal TM 45 deg | max |d|r|| | 0.00001 | 0.01 | PASS;  |
