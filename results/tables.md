### Table 1: best loss divided by the prediction; losses of the two rules divided by the best loss

| problem | order | N=8 | N=16 | N=32 | N=64 | N=128 | rule, 32 | rule, 128 | rounding on the best grid, 32 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|
| Modes | 1 | 1.074 | 1.104 | 1.059 | 1.030 | 1.015 | 1.068 | 1.016 | 1.02 | 1.02 |
| Flux | 3/4 | 1.094 | 1.051 | 1.027 | 1.014 | 1.008 | 1.071 | 1.016 | 1.02 | 1.01 |
| Temperature | 1/4 | 0.779 | 0.856 | 0.906 | 0.935 | 0.953 | 1.143 | 1.059 | 1.06 | 1.04 |
| Fuller | 2 | 2.712 | 1.869 | 1.452 | 1.241 | 1.131 | 1.170 | 1.054 | 1.45 | 73.64 |
| Inverter | 2 | 2.005 | 1.484 | 1.270 | 1.155 | 1.088 | 1.252 | 1.064 | 1.23 | 1.92 |

Temperature, N = 512: 0.976

### Section S2: singular arc, relaxed cost and Z

| problem | arc | J(u*) | Z |
|---|---|---|---|
| Modes | (0.0285, 0.7188) | 0.00501798225449 | 0.191739 |
| Flux | (0.0579, 0.7769) | 0.00735141744096 | 0.155485 |
| Temperature | (0.0002, 0.8031) | 0.018181180161 | 0.136322 |
| Fuller | (2.7152, 4.7152) | 0.382008773863 | 0.767704 |
| Inverter | (2.0629, 12.0000) | 0.160417195541 | 3.430515 |

### Section S3: placement rule, loss divided by the best loss

| problem | N=8 | N=16 | N=32 | N=64 | N=128 |
|---|---|---|---|---|---|
| Modes | 1.517 | 1.154 | 1.068 | 1.033 | 1.016 |
| Flux | 1.361 | 1.155 | 1.071 | 1.033 | 1.016 |
| Temperature | 1.393 | 1.242 | 1.143 | 1.090 | 1.059 |
| Fuller | 2.489 | 1.503 | 1.170 | 1.114 | 1.054 |
| Inverter | 1.796 | 1.425 | 1.252 | 1.123 | 1.064 |

### Section S3: sum-up rounding, loss divided by the best loss

| problem | N=8 | N=16 | N=32 | N=64 | N=128 |
|---|---|---|---|---|---|
| Modes | 1.43 | 1.55 | 1.31 | 1.33 | 1.38 |
| Flux | 1.09 | 1.15 | 1.20 | 1.19 | 1.21 |
| Temperature | 1.15 | 1.13 | 1.10 | 1.08 | 1.07 |
| Fuller | 313 | 1170 | 4718 | 16506 | 65338 |
| Inverter | 5.15 | 7.57 | 12.07 | 23.30 | 25.96 |
| Fuller, halved ends | 51.99 | 38.59 | 228 | 670 | 4489 |
| Inverter, halved ends | 4.23 | 4.58 | 12.37 | 23.98 | 39.73 |

### Section S3: rounding with a bound on the number of switches, loss divided by the best loss, for the best grid (and the median over the grids with at least 4N cells)

| problem | N=8 | N=16 | N=32 | N=64 | N=128 |
|---|---|---|---|---|---|
| Modes | 1.03 (1.67) | 1.04 (1.74) | 1.02 (1.83) | 1.01 (1.84) | 1.02 (1.83) |
| Flux | 1.04 (1.31) | 1.03 (1.48) | 1.02 (1.62) | 1.01 (1.80) | 1.01 (2.19) |
| Temperature | 1.11 (1.14) | 1.08 (1.10) | 1.06 (1.07) | 1.05 (1.06) | 1.04 (1.05) |
| Fuller | 1.18 (7.93) | 1.09 (9.85) | 1.45 (130) | 7.80 (1940) | 73.64 (25148) |
| Inverter | 1.33 (1.63) | 1.24 (1.56) | 1.23 (2.82) | 1.23 (7.41) | 1.92 (15.51) |

### Section S3: the same for Fuller's problem with random choices among the minimizers

| N | smallest | largest |
|---|---|---|
| 8 | 1.16 | 1.18 |
| 16 | 1.09 | 1.09 |
| 32 | 1.34 | 1.45 |
| 64 | 4.90 | 9.16 |
| 128 | 65.79 | 82.42 |

### Section S3: exhaustive search for small N

| problem | N | grid times | best loss | switches used | loss of the multistart |
|---|---|---|---|---|---|
| Modes | 3 | 72 | 0.000302950892873 | 3 | 0.000302950892873 |
| Modes | 4 | 72 | 0.000207606368558 | 4 | 0.000207606368558 |
| Modes | 5 | 44 | 0.000123756557968 | 5 | 0.000123756557968 |
| Modes | 6 | 34 | 0.000101061574495 | 6 | 0.000101061574495 |
| Flux | 3 | 72 | 0.000699580866218 | 3 | 0.000699580866218 |
| Flux | 4 | 72 | 0.000662204878555 | 4 | 0.000662204878555 |
| Flux | 5 | 44 | 0.00036435383073 | 5 | 0.000364353830731 |
| Flux | 6 | 34 | 0.000364353830731 | 5 | 0.000364353830731 |
| Temperature | 3 | 72 | 0.00930633980581 | 3 | 0.00930633980581 |
| Temperature | 4 | 72 | 0.00844081197765 | 4 | 0.00844081197765 |
| Temperature | 5 | 44 | 0.00816597661725 | 5 | 0.00816597661725 |
| Temperature | 6 | 34 | 0.00756620078798 | 6 | 0.00756620078798 |
| Fuller | 3 | 159 | 0.00814272754521 | 3 | 0.00814272754521 |
| Fuller | 4 | 71 | 0.00220185868575 | 4 | 0.00220185868575 |
| Fuller | 5 | 47 | 0.000783125513929 | 5 | 0.000783125513929 |
| Fuller | 6 | 35 | 0.00033522272012 | 6 | 0.00033522272012 |
| Inverter | 3 | 159 | 1.08699967568 | 3 | 1.08699967568 |
| Inverter | 4 | 71 | 1.06734243578 | 4 | 1.06734243578 |
| Inverter | 5 | 47 | 0.536924532463 | 5 | 0.536924532463 |
| Inverter | 6 | 35 | 0.413235505497 | 6 | 0.413235505497 |

### Section S3: global minima, loss divided by the prediction for n switches

| N | n | 24 | 48 | 96 | extrapolated | local optimization |
|---|---|---|---|---|---|---|
| 16 | 15 | 0.9091 | 0.8499 | 0.8393 | 0.8358 | 0.8344 |
| 32 | 31 | 0.9840 | 0.9321 | 0.9187 | 0.9143 | 0.9145 |
| 64 | 63 | 1.0291 | 0.9735 | 0.9610 | 0.9568 | 0.9566 |
| 128 | 127 | 1.0510 | 0.9965 | 0.9823 | 0.9775 | 0.9781 |

### Section S3: the placement rule without and with step 3, loss divided by the prediction (x'' = u, u* = .3 + .4 t)

| N | without step 3 | with step 3 |
|---|---|---|
| 8 | 2.9149 | 1.3631 |
| 16 | 2.9187 | 1.1850 |
| 32 | 2.9196 | 1.0934 |
| 64 | 2.9199 | 1.0469 |
| 128 | 2.9199 | 1.0235 |
| 256 | 2.9199 | 1.0118 |
| limit | 2.9199 | 1.0000 |

### Section S1: the placement rule for x'' = u, u* = 1 - .9 t^4, loss divided by the prediction

| pulses | N | cells with a pulse that did not fit | loss / law |
|---|---|---|---|
| 32 | 64 | 1 | 1.4985 |
| 128 | 256 | 1 | 1.1254 |
| 512 | 1024 | 1 | 1.0314 |

### Figure 1: oscillation of the output error divided by the prediction

| N | median | mean |
|---|---|---|
| 32 | 1.116 | 1.117 |
| 128 | 1.041 | 1.041 |
