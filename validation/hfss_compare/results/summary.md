# ShapeSpro against HFSS

WR-90, 8.2-12.4 GHz, reference planes on the sample faces. dS = complex S (ShapeSpro) - S (HFSS).

| Sample | ShapeSpro model | Settings | | median abs dS | max abs dS | max dB | max phase (deg) | max eps diff (%) | ShapeSpro - exact | HFSS - exact |
|---|---|---|---|---|---|---|---|---|---|---|
| PLA slab, 4 mm | solid slab | default | S11 | 0.0001989 | 0.0004209 | 0.0004553 | 0.04495 | 0.09747 | 6.448e-05 | 0.0003593 |
| PLA slab, 4 mm | solid slab | default | S21 | 0.0003633 | 0.0008866 | 0.00027 | 0.0609 |  | 0.0001213 | 0.0007655 |
| Carbon-PLA slab, 3 mm | solid slab | default | S11 | 0.000318 | 0.001051 | 0.01223 | 0.049 | 0.3028 | 0.0001221 | 0.00114 |
| Carbon-PLA slab, 3 mm | solid slab | default | S21 | 0.000469 | 0.001319 | 0.01468 | 0.1585 |  | 3.947e-05 | 0.001291 |
| Carbon-PLA slab on metal, 3 mm | solid slab | default | S11 | 0.0001776 | 0.000445 | 0.004326 | 0.04758 |  | 5.679e-05 | 0.0003889 |
| Schwarz P 5 mm cell, PLA | homogenized layer | default | S11 | 0.003108 | 0.004318 | 0.117 | 0.154 | 0.4454 |  |  |
| Schwarz P 5 mm cell, PLA | homogenized layer | default | S21 | 0.002197 | 0.002942 | 0.01384 | 0.1536 |  |  |  |
| Schwarz P 5 mm cell, PLA | unit cell, full wave | default | S11 | 0.002834 | 0.004098 | 0.05987 | 0.6253 | 0.2364 |  |  |
| Schwarz P 5 mm cell, PLA | unit cell, full wave | default | S21 | 0.0005887 | 0.001044 | 0.006653 | 0.04589 |  |  |  |
| Schwarz P 5 mm cell, carbon-PLA | homogenized layer | default | S11 | 0.007044 | 0.007516 | 0.1516 | 0.5052 | 3.287 |  |  |
| Schwarz P 5 mm cell, carbon-PLA | homogenized layer | default | S21 | 0.01245 | 0.02432 | 0.3582 | 1.058 |  |  |  |
| Schwarz P 5 mm cell, carbon-PLA | unit cell, full wave | default | S11 | 0.002633 | 0.005705 | 0.08014 | 0.5732 | 0.8159 |  |  |
| Schwarz P 5 mm cell, carbon-PLA | unit cell, full wave | default | S21 | 0.003581 | 0.005179 | 0.01386 | 0.5549 |  |  |  |
| Schwarz P 5 mm cell on metal, carbon-PLA | homogenized layer | default | S11 | 0.03406 | 0.04265 | 5.789 | 42.88 |  |  |  |
| Schwarz P 5 mm cell on metal, carbon-PLA | unit cell, full wave | default | S11 | 0.002957 | 0.004452 | 1.933 | 0.9997 |  |  |  |
| Schwarz P 2.54 mm cell, 2 cells, carbon-PLA | homogenized layer | default | S11 | 0.0006659 | 0.001137 | 0.02283 | 0.0516 | 0.4247 |  |  |
| Schwarz P 2.54 mm cell, 2 cells, carbon-PLA | homogenized layer | default | S21 | 0.001821 | 0.003061 | 0.04849 | 0.1763 |  |  |  |
| Schwarz P 2.54 mm cell, 2 cells, carbon-PLA | unit cell, full wave | default | S11 | 0.002006 | 0.00302 | 0.05649 | 0.1957 | 1.1 |  |  |
| Schwarz P 2.54 mm cell, 2 cells, carbon-PLA | unit cell, full wave | default | S21 | 0.005574 | 0.007747 | 0.0465 | 0.7574 |  |  |  |
| Schwarz P 2.54 mm cell, 2 cells, PLA | homogenized layer | default | S11 | 0.0006546 | 0.0009571 | 0.01927 | 0.06236 | 0.1205 |  |  |
| Schwarz P 2.54 mm cell, 2 cells, PLA | homogenized layer | default | S21 | 0.0008708 | 0.001063 | 0.003513 | 0.06235 |  |  |  |
| Schwarz P 2.54 mm cell, 2 cells, PLA | unit cell, full wave | default | S11 | 0.001619 | 0.002441 | 0.04414 | 0.3356 | 0.1171 |  |  |
| Schwarz P 2.54 mm cell, 2 cells, PLA | unit cell, full wave | default | S21 | 0.0007751 | 0.001293 | 0.004585 | 0.07249 |  |  |  |
| Schwarz P 3.8 mm cell, carbon-PLA | homogenized layer | default | S11 | 0.006066 | 0.007701 | 0.09973 | 0.4946 | 1.71 |  |  |
| Schwarz P 3.8 mm cell, carbon-PLA | homogenized layer | default | S21 | 0.005658 | 0.008472 | 0.1256 | 0.1452 |  |  |  |
| Schwarz P 3.8 mm cell, carbon-PLA | unit cell, full wave | default | S11 | 0.006084 | 0.009523 | 0.04422 | 0.9663 | 0.7145 |  |  |
| Schwarz P 3.8 mm cell, carbon-PLA | unit cell, full wave | default | S21 | 0.004062 | 0.00609 | 0.03448 | 0.593 |  |  |  |
| Carbon-PLA slab, unit-cell model | solid slab | default | S11 | 0.0002017 | 0.0004259 | 0.005022 | 0.01528 | 0.06002 | 1.166e-05 | 0.000421 |
| Carbon-PLA slab, unit-cell model | solid slab | default | S21 | 0.0001654 | 0.0002767 | 0.001146 | 0.03927 |  | 0.0001004 | 0.0003532 |
| Gyroid 2.54 mm cell, carbon-PLA | homogenized layer | default | S11 | 0.00245 | 0.004207 | 0.03518 | 0.3954 | 0.9869 |  |  |
| Gyroid 2.54 mm cell, carbon-PLA | homogenized layer | default | S21 | 0.003661 | 0.004483 | 0.05866 | 0.2134 |  |  |  |
| Gyroid 2.54 mm cell, carbon-PLA | unit cell, full wave | default | S11 | 0.0006513 | 0.0008585 | 0.0147 | 0.05688 | 0.1642 |  |  |
| Gyroid 2.54 mm cell, carbon-PLA | unit cell, full wave | default | S21 | 0.0006576 | 0.0008394 | 0.00873 | 0.0469 |  |  |  |
