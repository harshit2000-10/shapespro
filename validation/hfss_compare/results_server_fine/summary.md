# ShapeSpro against HFSS

WR-90, 8.2-12.4 GHz, reference planes on the sample faces. dS = complex S (ShapeSpro) - S (HFSS).

| Sample | ShapeSpro model | Settings | | median abs dS | max abs dS | max dB | max phase (deg) | max eps diff (%) | ShapeSpro - exact | HFSS - exact |
|---|---|---|---|---|---|---|---|---|---|---|
| PLA slab, 4 mm | solid slab | fine | S11 | 0.0001938 | 0.0004373 | 0.0004002 | 0.0467 | 0.09647 | 7.948e-05 | 0.0003593 |
| PLA slab, 4 mm | solid slab | fine | S21 | 0.0003623 | 0.000863 | 0.0002847 | 0.05927 |  | 9.788e-05 | 0.0007655 |
| Carbon-PLA slab, 3 mm | solid slab | fine | S11 | 0.0003239 | 0.001066 | 0.01234 | 0.0504 | 0.3051 | 0.0001051 | 0.00114 |
| Carbon-PLA slab, 3 mm | solid slab | fine | S21 | 0.0004716 | 0.00133 | 0.01482 | 0.1596 |  | 4.644e-05 | 0.001291 |
| Carbon-PLA slab on metal, 3 mm | solid slab | fine | S11 | 0.000181 | 0.000471 | 0.004428 | 0.05038 |  | 8.211e-05 | 0.0003889 |
| Schwarz P 5 mm cell, PLA | homogenized layer | fine | S11 | 0.004429 | 0.005511 | 0.1478 | 0.2503 | 0.6402 |  |  |
| Schwarz P 5 mm cell, PLA | homogenized layer | fine | S21 | 0.003749 | 0.004549 | 0.01743 | 0.2513 |  |  |  |
| Schwarz P 5 mm cell, PLA | unit cell, full wave | fine | S11 | 0.001012 | 0.001447 | 0.03079 | 0.06982 | 0.1858 |  |  |
| Schwarz P 5 mm cell, PLA | unit cell, full wave | fine | S21 | 0.001523 | 0.001673 | 0.005739 | 0.09753 |  |  |  |
| Schwarz P 5 mm cell, PLA | whole lattice, full wave | fine | S11 | 0.0009368 | 0.001204 | 0.02209 | 0.1393 | 0.1421 |  |  |
| Schwarz P 5 mm cell, PLA | whole lattice, full wave | fine | S21 | 0.001028 | 0.001199 | 0.00415 | 0.06981 |  |  |  |
| Schwarz P 5 mm cell, carbon-PLA | homogenized layer | fine | S11 | 0.007567 | 0.00843 | 0.1404 | 0.5929 | 3.646 |  |  |
| Schwarz P 5 mm cell, carbon-PLA | homogenized layer | fine | S21 | 0.01437 | 0.02709 | 0.3811 | 1.404 |  |  |  |
| Schwarz P 5 mm cell, carbon-PLA | unit cell, full wave | fine | S11 | 0.0006899 | 0.002002 | 0.03254 | 0.1709 | 0.4316 |  |  |
| Schwarz P 5 mm cell, carbon-PLA | unit cell, full wave | fine | S21 | 0.002123 | 0.002869 | 0.01029 | 0.3086 |  |  |  |
| Schwarz P 5 mm cell, carbon-PLA | whole lattice, full wave | fine | S11 | 0.001222 | 0.002961 | 0.04932 | 0.2419 | 0.5394 |  |  |
| Schwarz P 5 mm cell, carbon-PLA | whole lattice, full wave | fine | S21 | 0.002505 | 0.003503 | 0.01473 | 0.3677 |  |  |  |
| Schwarz P 5 mm cell on metal, carbon-PLA | homogenized layer | fine | S11 | 0.03929 | 0.0471 | 7.416 | 40.41 |  |  |  |
| Schwarz P 5 mm cell on metal, carbon-PLA | unit cell, full wave | fine | S11 | 0.003731 | 0.004641 | 2.048 | 3.676 |  |  |  |
| Schwarz P 5 mm cell on metal, carbon-PLA | whole lattice, full wave | fine | S11 | 0.004702 | 0.006346 | 2.627 | 5.394 |  |  |  |
| Schwarz P 2.54 mm cell, 2 cells, carbon-PLA | homogenized layer | fine | S11 | 0.0009538 | 0.001155 | 0.01471 | 0.08777 | 0.6312 |  |  |
| Schwarz P 2.54 mm cell, 2 cells, carbon-PLA | homogenized layer | fine | S21 | 0.002094 | 0.004664 | 0.06664 | 0.2195 |  |  |  |
| Schwarz P 2.54 mm cell, 2 cells, carbon-PLA | unit cell, full wave | fine | S11 | 0.0005908 | 0.0008264 | 0.01656 | 0.05023 | 0.3175 |  |  |
| Schwarz P 2.54 mm cell, 2 cells, carbon-PLA | unit cell, full wave | fine | S21 | 0.001635 | 0.002236 | 0.01212 | 0.2273 |  |  |  |
| Schwarz P 2.54 mm cell, 2 cells, carbon-PLA | whole lattice, full wave | fine | S11 | 0.0007986 | 0.001624 | 0.02861 | 0.1257 | 0.2341 |  |  |
| Schwarz P 2.54 mm cell, 2 cells, carbon-PLA | whole lattice, full wave | fine | S21 | 0.001005 | 0.001483 | 0.007581 | 0.1486 |  |  |  |
| Schwarz P 2.54 mm cell, 2 cells, PLA | homogenized layer | default | S11 | 0.0006546 | 0.0009571 | 0.01927 | 0.06236 | 0.1205 |  |  |
| Schwarz P 2.54 mm cell, 2 cells, PLA | homogenized layer | default | S21 | 0.0008708 | 0.001063 | 0.003513 | 0.06235 |  |  |  |
| Schwarz P 2.54 mm cell, 2 cells, PLA | unit cell, full wave | default | S11 | 0.001619 | 0.002441 | 0.04414 | 0.3356 | 0.1171 |  |  |
| Schwarz P 2.54 mm cell, 2 cells, PLA | unit cell, full wave | default | S21 | 0.0007751 | 0.001293 | 0.004585 | 0.07249 |  |  |  |
| Schwarz P 3.8 mm cell, carbon-PLA | homogenized layer | default | S11 | 0.006066 | 0.007701 | 0.09973 | 0.4946 | 1.71 |  |  |
| Schwarz P 3.8 mm cell, carbon-PLA | homogenized layer | default | S21 | 0.005658 | 0.008472 | 0.1256 | 0.1452 |  |  |  |
| Schwarz P 3.8 mm cell, carbon-PLA | unit cell, full wave | default | S11 | 0.006084 | 0.009523 | 0.04422 | 0.9663 | 0.7145 |  |  |
| Schwarz P 3.8 mm cell, carbon-PLA | unit cell, full wave | default | S21 | 0.004062 | 0.00609 | 0.03448 | 0.593 |  |  |  |
| Carbon-PLA slab, unit-cell model | solid slab | fine | S11 | 0.0002075 | 0.0004324 | 0.005114 | 0.01543 | 0.06553 | 1.839e-05 | 0.000421 |
| Carbon-PLA slab, unit-cell model | solid slab | fine | S21 | 0.0001832 | 0.0003023 | 0.001171 | 0.0429 |  | 6.772e-05 | 0.0003532 |
| Gyroid 2.54 mm cell, carbon-PLA | homogenized layer | fine | S11 | 0.002015 | 0.003515 | 0.02416 | 0.3486 | 0.822 |  |  |
| Gyroid 2.54 mm cell, carbon-PLA | homogenized layer | fine | S21 | 0.002867 | 0.003739 | 0.04964 | 0.1657 |  |  |  |
| Gyroid 2.54 mm cell, carbon-PLA | unit cell, full wave | fine | S11 | 0.000873 | 0.001161 | 0.01877 | 0.028 | 0.2775 |  |  |
| Gyroid 2.54 mm cell, carbon-PLA | unit cell, full wave | fine | S21 | 0.001371 | 0.001496 | 0.009944 | 0.1223 |  |  |  |
