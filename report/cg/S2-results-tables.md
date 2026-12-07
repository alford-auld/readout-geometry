# S2 what the output reads from the encoder: generated tables (google/flan-t5-base, task `paraphrase_reword`)

Generated 2026-12-07 00:48 by `codebook_geometry/experiments/s2_readout_rank.py --phase analyse` from `runs/cg/s2`. Values: mean [95% CI, cluster bootstrap over sentences]. n = 300 sentences (74 exact copies), K = 128, d = 768.

Definitions: PR = (tr F)^2 / tr F^2 of the full spectrum; r_x = eigenvalues carrying x% of tr F; nrank = #{lam_i > 1e-06 lam_1}; ceiling = min(T (K-1), d) (rank bound of the accumulated top-K Fisher); lam1/tr = top eigenvalue share.

## A. Ranks per position type (accumulated Fisher about H)

| positions | n pos (sent.) | PR | PR/d | r90 | r95 | r99 | r99.9 | r99.9/d | nrank | nrank/ceiling | lam1/tr | log10 tr | ceiling<d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentence | 7829 (300) | 7.5 [7.2, 7.9] | 0.010 [0.009, 0.010] | 35.6 [33.8, 37.7] | 66.3 [63.4, 69.6] | 176.5 [171.0, 182.6] | 391.3 [383.6, 399.4] | 0.509 [0.499, 0.520] | 681.7 [675.1, 688.0] | 0.891 [0.883, 0.899] | 0.402 [0.395, 0.409] | 0.75 [0.71, 0.79] | 0.02 |
| prefix | 2700 (300) | 9.1 [8.7, 9.4] | 0.012 [0.011, 0.012] | 37.2 [35.9, 38.7] | 66.6 [64.4, 68.9] | 170.9 [166.5, 175.4] | 379.0 [372.5, 386.0] | 0.494 [0.485, 0.503] | 685.6 [678.8, 692.1] | 0.895 [0.887, 0.903] | 0.337 [0.329, 0.345] | -0.21 [-0.23, -0.18] | 0.02 |
| eos | 300 (300) | 23.4 [22.0, 24.9] | 0.030 [0.029, 0.032] | 91.4 [88.6, 94.3] | 148.3 [144.6, 151.9] | 306.0 [300.7, 311.2] | 535.4 [529.3, 541.0] | 0.697 [0.689, 0.704] | 761.1 [757.1, 764.4] | 0.994 [0.991, 0.996] | 0.176 [0.166, 0.185] | 2.20 [2.17, 2.24] | 0.02 |

Dropped mass eps: mean 0.0325 [0.0287, 0.0368], median 0.0046, q90 0.1037, max 0.581; steps with eps > 0.05: 0.198 of 6519. T mean 21.7 (min 3, max 48); greedy re-check under teacher forcing 1.000; outputs ending with EOS 0.97; Fisher seconds per sentence 48.3.

Stratum `exact_copy`:

| positions | n pos (sent.) | PR | PR/d | r90 | r95 | r99 | r99.9 | r99.9/d | nrank | nrank/ceiling | lam1/tr | log10 tr | ceiling<d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentence | 1813 (74) | 5.7 [5.5, 5.9] | 0.007 [0.007, 0.008] | 25.1 [23.8, 26.4] | 49.2 [46.9, 51.5] | 145.1 [140.4, 150.2] | 352.3 [344.7, 359.8] | 0.459 [0.449, 0.468] | 657.9 [650.2, 665.8] | 0.857 [0.847, 0.867] | 0.433 [0.424, 0.443] | 0.79 [0.73, 0.86] | 0.00 |
| prefix | 666 (74) | 6.8 [6.3, 7.2] | 0.009 [0.008, 0.009] | 28.4 [26.9, 30.0] | 53.0 [50.4, 55.6] | 146.4 [141.0, 152.2] | 347.7 [338.8, 357.3] | 0.453 [0.441, 0.465] | 662.5 [651.6, 674.2] | 0.863 [0.848, 0.878] | 0.386 [0.371, 0.403] | -0.30 [-0.35, -0.25] | 0.00 |
| eos | 74 (74) | 13.5 [12.4, 14.7] | 0.018 [0.016, 0.019] | 73.0 [69.5, 76.5] | 125.5 [120.7, 130.3] | 279.2 [272.5, 286.6] | 516.9 [508.0, 525.3] | 0.673 [0.662, 0.684] | 765.1 [763.6, 766.2] | 0.996 [0.994, 0.998] | 0.241 [0.224, 0.257] | 2.05 [2.00, 2.09] | 0.00 |

Stratum `not_copy`:

| positions | n pos (sent.) | PR | PR/d | r90 | r95 | r99 | r99.9 | r99.9/d | nrank | nrank/ceiling | lam1/tr | log10 tr | ceiling<d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentence | 6016 (226) | 8.1 [7.7, 8.5] | 0.010 [0.010, 0.011] | 38.8 [36.7, 41.3] | 71.5 [68.1, 75.3] | 185.9 [179.7, 192.5] | 403.0 [394.3, 412.3] | 0.525 [0.513, 0.537] | 688.8 [680.7, 696.8] | 0.902 [0.894, 0.910] | 0.392 [0.384, 0.400] | 0.74 [0.69, 0.79] | 0.02 |
| prefix | 2034 (226) | 9.8 [9.5, 10.2] | 0.013 [0.012, 0.013] | 40.1 [38.6, 41.6] | 71.0 [68.6, 73.5] | 179.0 [174.2, 184.2] | 389.3 [381.8, 397.0] | 0.507 [0.497, 0.517] | 693.2 [685.4, 700.6] | 0.906 [0.897, 0.915] | 0.321 [0.313, 0.328] | -0.17 [-0.20, -0.14] | 0.02 |
| eos | 226 (226) | 26.6 [25.0, 28.3] | 0.035 [0.033, 0.037] | 97.5 [94.4, 100.6] | 155.8 [151.7, 160.0] | 314.7 [308.8, 320.8] | 541.4 [533.9, 548.7] | 0.705 [0.695, 0.714] | 759.7 [754.3, 764.2] | 0.993 [0.989, 0.996] | 0.155 [0.145, 0.165] | 2.26 [2.22, 2.29] | 0.02 |

### Rank growth with the number of output steps t (partial sums F^(<=t), sentence positions)

| t | n sentences | ceiling | PR | r95 | r99 | r99.9 |
|---|---|---|---|---|---|---|
| 1 | 60 | 127 | 4.8 | 30.2 | 66.4 | 106.7 |
| 2 | 60 | 254 | 5.6 | 37.8 | 87.8 | 157.9 |
| 4 | 60 | 508 | 6.6 | 48.1 | 116.7 | 230.9 |
| 8 | 58 | 768 | 7.4 | 59.9 | 150.7 | 317.9 |
| 16 | 45 | 768 | 7.7 | 67.9 | 176.1 | 382.3 |
| 32 | 7 | 768 | 6.7 | 57.9 | 160.9 | 374.1 |

Across sentences (confounded with sentence length): corr(log T, rank) = r95 -0.11, r99 -0.06, pr -0.11

### K sweep (same outputs, sentence positions)

| K | n sent | eps mean | PR | r95 | r99 | r99.9 | nrank | log10 tr |
|---|---|---|---|---|---|---|---|---|
| 64 | 10 | 0.0692 | 8.1 [6.1, 10.1] | 68.9 [51.1, 89.1] | 169.5 [136.8, 206.4] | 354.9 [307.3, 406.3] | 630.0 [582.0, 678.7] | 0.86 [0.75, 1.00] |
| 128 | 10 | 0.0496 | 8.4 [6.4, 10.5] | 79.4 [58.9, 102.4] | 200.4 [163.6, 242.0] | 424.5 [375.7, 475.7] | 705.9 [674.5, 734.2] | 0.87 [0.76, 1.01] |
| 256 | 10 | 0.0338 | 8.7 [6.5, 10.9] | 87.7 [65.1, 112.9] | 222.8 [183.1, 266.6] | 467.8 [420.0, 517.2] | 734.2 [714.4, 751.7] | 0.88 [0.77, 1.02] |

K-sweep extrapolation (per-sentence OLS of stat on mean eps over K; intercept at eps=0; heuristic): sentence-mean statistic at K = 128, intercept at eps = 0, mean ratio intercept / K-main value, mean ratio per doubling of K.

| stat | at K main | eps -> 0 | ratio | per doubling |
|---|---|---|---|---|
| pr | 8.3 | 9.2 | 1.093 | 64->128: 1.041, 128->256: 1.032 |
| r95 | 76.7 | 101.6 | 1.310 | 64->128: 1.156, 128->256: 1.106 |
| r99 | 195.0 | 264.8 | 1.352 | 64->128: 1.191, 128->256: 1.118 |
| r999 | 416.6 | 561.8 | 1.351 | 64->128: 1.212, 128->256: 1.111 |
| nrank | 702.4 | 831.0 | 1.188 | 64->128: 1.142, 128->256: 1.045 |

## B. Controls: isotropic null and random-init model

Isotropic null (same number of factor rows and row norms, uniform directions; 600 sentence positions, one draw each):

| statistic | observed | isotropic null |
|---|---|---|
| PR | 7.2 [6.7, 7.9] | 31.1 [28.5, 34.5] (analytic 31.1 [28.4, 34.5]) |
| r95 | 62.9 [59.6, 66.5] | 237.9 [229.1, 247.2] |
| r99 | 171.3 [165.5, 177.7] | 453.6 [444.0, 463.3] |
| r99.9 | 383.9 [375.9, 392.5] | 664.0 [657.1, 670.3] |
| PR obs / null (enrichment) | 0.233 [0.217, 0.247] | 1 |

Random-init model (teacher-forced on the trained model's output; 24 sentences). Covered mass 1 - eps: 1.0000 (trained: 0.9675).

Random init:

| positions | n pos (sent.) | PR | PR/d | r90 | r95 | r99 | r99.9 | r99.9/d | nrank | nrank/ceiling | lam1/tr | log10 tr | ceiling<d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentence | 589 (24) | 10.6 [8.6, 12.4] | 0.014 [0.011, 0.016] | 13.1 [10.9, 15.0] | 17.2 [14.3, 19.8] | 28.0 [22.9, 32.3] | 47.7 [39.6, 54.3] | 0.062 [0.052, 0.071] | 125.9 [104.6, 143.1] | 0.164 [0.136, 0.186] | 0.222 [0.182, 0.281] | 1.14 [1.06, 1.22] | 0.00 |
| prefix | 216 (24) | 9.4 [7.6, 11.1] | 0.012 [0.010, 0.014] | 11.8 [9.7, 13.7] | 15.4 [12.7, 17.9] | 24.9 [20.5, 29.0] | 42.6 [35.5, 49.4] | 0.055 [0.046, 0.064] | 112.6 [94.3, 129.9] | 0.147 [0.123, 0.169] | 0.255 [0.199, 0.333] | 1.13 [1.03, 1.22] | 0.00 |
| eos | 24 (24) | 9.3 [7.6, 10.9] | 0.012 [0.010, 0.014] | 11.7 [9.7, 13.6] | 15.2 [12.5, 17.7] | 24.9 [20.5, 28.8] | 42.7 [35.5, 49.5] | 0.056 [0.046, 0.064] | 112.9 [94.5, 130.2] | 0.147 [0.123, 0.170] | 0.252 [0.197, 0.329] | 1.14 [1.04, 1.23] | 0.00 |

Trained, same sentences:

| positions | n pos (sent.) | PR | PR/d | r90 | r95 | r99 | r99.9 | r99.9/d | nrank | nrank/ceiling | lam1/tr | log10 tr | ceiling<d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sentence | 589 (24) | 7.6 [6.7, 8.7] | 0.010 [0.009, 0.011] | 38.2 [31.6, 45.7] | 70.5 [60.2, 82.3] | 184.7 [166.4, 205.9] | 403.7 [379.3, 430.7] | 0.526 [0.494, 0.561] | 695.5 [679.4, 711.3] | 0.906 [0.885, 0.926] | 0.390 [0.365, 0.414] | 0.82 [0.75, 0.90] | 0.00 |
| prefix | 216 (24) | 9.3 [8.4, 10.3] | 0.012 [0.011, 0.013] | 38.6 [34.6, 43.3] | 68.4 [61.9, 76.0] | 173.9 [160.2, 189.5] | 383.8 [362.0, 407.4] | 0.500 [0.471, 0.531] | 693.4 [672.6, 713.1] | 0.903 [0.876, 0.928] | 0.325 [0.305, 0.344] | -0.20 [-0.29, -0.09] | 0.00 |
| eos | 24 (24) | 23.0 [19.0, 27.4] | 0.030 [0.025, 0.036] | 93.0 [84.2, 101.8] | 150.7 [139.3, 162.1] | 309.8 [293.1, 326.2] | 540.5 [520.4, 558.7] | 0.704 [0.678, 0.727] | 764.8 [760.2, 767.3] | 0.996 [0.990, 0.999] | 0.173 [0.145, 0.204] | 2.32 [2.21, 2.42] | 0.00 |

Paired (same sentence, position, output) trained - random: pr -3.003 [-4.658, -0.919], r95 53.306 [43.934, 64.491], r99 156.725 [139.402, 177.053], r999 355.949 [334.028, 380.413], lam1_share 0.168 [0.099, 0.215]

Why the random-init Fisher is low-rank (same sentences and outputs): effective number of output tokens exp(H(p_t)) (mean over steps), visible rank per output step r95/T, corr(T, r95) across sentences.

| model | n | exp(H) mean | median of per-sentence medians | entropy (nats) | r95 / T | corr(T, r95) |
|---|---|---|---|---|---|---|
| random_init | 24 | 1.44 [1.36, 1.52] | 1.08 | 0.28 [0.24, 0.32] | 0.73 [0.65, 0.81] | 0.73 |
| trained | 24 | 22.93 [13.23, 36.42] | 2.98 | 1.59 [1.27, 1.93] | 3.89 [3.11, 4.85] | -0.17 |

Normalised spectrum shape: mean cumulative share sum_{i<=r} lam_i / tr F at sentence positions.

| r | trained | isotropic_null | random_init |
|---|---|---|---|
| 1 | 0.402 | 0.191 | 0.222 |
| 2 | 0.524 | 0.287 | 0.366 |
| 5 | 0.671 | 0.422 | 0.627 |
| 10 | 0.767 | 0.525 | 0.832 |
| 20 | 0.848 | 0.627 | 0.961 |
| 50 | 0.928 | 0.758 | 0.998 |
| 100 | 0.968 | 0.849 | 1.000 |
| 200 | 0.990 | 0.926 | 1.000 |
| 400 | 0.999 | 0.980 | 1.000 |

max_abs_diff_cumulative_trained_vs_random: 0.180

max_abs_diff_cumulative_trained_vs_null: 0.249

## C. Covariates (sentence positions)

POS (first piece of each word):

| pos | n | sent | r95 | pr | log_trace |
|---|---|---|---|---|---|
| . | 705 | 299 | 91.65 [86.13, 97.92] | 13.91 [12.67, 15.30] | 1.07 [0.99, 1.15] |
| ADJ | 571 | 242 | 58.81 [55.07, 62.42] | 5.43 [5.13, 5.75] | 0.88 [0.81, 0.95] |
| ADP | 771 | 277 | 54.34 [51.13, 57.91] | 6.20 [5.88, 6.53] | 0.60 [0.54, 0.66] |
| ADV | 250 | 165 | 53.36 [48.75, 57.94] | 5.21 [4.78, 5.65] | 0.86 [0.78, 0.93] |
| CONJ | 248 | 169 | 44.04 [39.60, 48.95] | 5.24 [4.81, 5.70] | 0.56 [0.48, 0.66] |
| DET | 672 | 266 | 105.55 [99.53, 111.14] | 14.78 [13.48, 16.13] | 0.73 [0.68, 0.77] |
| NOUN | 1919 | 299 | 60.55 [57.48, 63.61] | 5.66 [5.46, 5.86] | 0.94 [0.89, 0.99] |
| NUM | 104 | 65 | 66.23 [53.97, 78.70] | 6.75 [5.57, 7.96] | 0.62 [0.35, 0.85] |
| PRON | 233 | 142 | 51.50 [47.32, 55.75] | 5.58 [5.13, 6.07] | 0.67 [0.57, 0.77] |
| PRT | 187 | 134 | 57.81 [53.24, 63.14] | 6.81 [6.26, 7.51] | 0.46 [0.36, 0.56] |
| VERB | 1036 | 292 | 60.80 [57.51, 64.51] | 6.20 [5.91, 6.48] | 0.83 [0.78, 0.88] |

POS (mean over a word's pieces):

| pos | n | sent | r95 | pr | log_trace |
|---|---|---|---|---|---|
| . | 705 | 299 | 91.48 [85.87, 97.70] | 13.89 [12.65, 15.28] | 1.08 [1.00, 1.16] |
| ADJ | 571 | 242 | 58.74 [55.01, 62.31] | 5.38 [5.10, 5.64] | 0.88 [0.82, 0.95] |
| ADP | 771 | 277 | 53.95 [50.86, 57.47] | 6.15 [5.85, 6.47] | 0.61 [0.55, 0.67] |
| ADV | 250 | 165 | 52.78 [48.20, 57.24] | 5.16 [4.74, 5.57] | 0.87 [0.79, 0.95] |
| CONJ | 248 | 169 | 43.89 [39.36, 48.82] | 5.20 [4.78, 5.65] | 0.57 [0.48, 0.66] |
| DET | 672 | 266 | 100.43 [94.30, 106.17] | 14.17 [12.91, 15.55] | 0.78 [0.74, 0.82] |
| NOUN | 1919 | 299 | 62.04 [58.91, 65.21] | 5.93 [5.72, 6.13] | 0.91 [0.87, 0.96] |
| NUM | 104 | 65 | 64.49 [52.29, 77.89] | 6.55 [5.37, 7.85] | 0.66 [0.36, 0.89] |
| PRON | 233 | 142 | 50.93 [46.98, 55.12] | 5.48 [5.05, 5.94] | 0.69 [0.60, 0.77] |
| PRT | 187 | 134 | 57.81 [53.24, 63.14] | 6.81 [6.26, 7.51] | 0.46 [0.36, 0.56] |
| VERB | 1036 | 292 | 60.53 [57.26, 63.95] | 6.19 [5.92, 6.46] | 0.84 [0.80, 0.89] |

log10 token frequency quintile (first pieces):

| freq_quintile | n | sent | r95 | pr | log_trace |
|---|---|---|---|---|---|
| 0 | 1316 | 292 | 62.75 [58.92, 66.79] | 5.50 [5.27, 5.75] | 1.03 [0.97, 1.08] |
| 1 | 1361 | 293 | 58.92 [55.78, 62.40] | 5.60 [5.36, 5.86] | 0.92 [0.87, 0.98] |
| 2 | 1342 | 291 | 54.46 [51.15, 57.82] | 5.67 [5.41, 5.95] | 0.80 [0.75, 0.85] |
| 3 | 1286 | 294 | 52.22 [49.47, 55.14] | 6.16 [5.90, 6.42] | 0.59 [0.54, 0.64] |
| 4 | 1395 | 298 | 101.27 [97.04, 106.06] | 14.62 [13.54, 15.89] | 0.79 [0.75, 0.84] |

quintile edges: [1.491, 2.143, 3.186, 4.127]

relative position quintile (first pieces):

| relpos_quintile | n | sent | r95 | pr | log_trace |
|---|---|---|---|---|---|
| 0 | 1331 | 300 | 65.09 [61.52, 68.82] | 7.16 [6.68, 7.70] | 0.94 [0.90, 0.99] |
| 1 | 1326 | 300 | 70.61 [67.25, 74.34] | 8.24 [7.75, 8.77] | 0.82 [0.77, 0.87] |
| 2 | 1356 | 299 | 67.45 [63.63, 71.40] | 7.74 [7.28, 8.28] | 0.80 [0.73, 0.86] |
| 3 | 1344 | 298 | 65.46 [61.84, 69.32] | 7.46 [7.01, 7.93] | 0.76 [0.70, 0.81] |
| 4 | 1343 | 300 | 62.98 [59.74, 66.48] | 7.30 [6.88, 7.74] | 0.81 [0.75, 0.87] |

quintile edges: [0.188, 0.4, 0.609, 0.814]

word copied into the output (1), not (0), punctuation/unaligned (-1); first pieces:

| copied_cat | n | sent | r95 | pr | log_trace |
|---|---|---|---|---|---|
| -1 | 760 | 299 | 89.51 [84.22, 95.50] | 13.40 [12.23, 14.71] | 1.04 [0.96, 1.12] |
| 0 | 1707 | 221 | 79.60 [74.97, 84.08] | 7.49 [7.09, 7.88] | 0.52 [0.43, 0.60] |
| 1 | 4233 | 298 | 56.79 [54.36, 59.04] | 6.58 [6.28, 6.89] | 0.91 [0.88, 0.94] |

exact-copy sentence (1) vs not (0); all sentence positions:

| exact_copy | n | sent | r95 | pr | log_trace |
|---|---|---|---|---|---|
| 0.0 | 6016 | 226 | 71.47 [68.07, 75.31] | 8.05 [7.66, 8.47] | 0.74 [0.69, 0.79] |
| 1.0 | 1813 | 74 | 49.16 [46.88, 51.51] | 5.72 [5.48, 5.95] | 0.79 [0.73, 0.86] |

exact-copy sentence / copied word:

| copied_x_exact | n | sent | r95 | pr | log_trace |
|---|---|---|---|---|---|
| 0/-1 | 589 | 225 | 96.84 [90.41, 103.25] | 15.05 [13.46, 16.63] | 1.04 [0.94, 1.13] |
| 0/0 | 1707 | 221 | 79.60 [74.97, 84.08] | 7.49 [7.09, 7.88] | 0.52 [0.43, 0.60] |
| 0/1 | 2833 | 224 | 61.54 [58.52, 64.58] | 7.13 [6.70, 7.58] | 0.95 [0.92, 0.99] |
| 1/-1 | 171 | 74 | 64.26 [56.06, 72.49] | 7.70 [6.77, 8.64] | 1.06 [0.99, 1.13] |
| 1/1 | 1400 | 74 | 47.16 [44.92, 49.37] | 5.45 [5.21, 5.67] | 0.83 [0.77, 0.89] |

OLS (pooled): n = 7829 positions in 300 sentences; coefficient [95% cluster-bootstrap CI].

| term | log_trace | r95 | pr |
|---|---|---|---|
| const | 1.289 [0.859, 1.740] | 72.569 [56.179, 89.397] | 7.876 [5.740, 10.040] |
| POS=. | 0.933 [0.828, 1.057] | 2.994 [-3.107, 9.593] | 4.410 [3.441, 5.804] |
| POS=ADJ | 0.024 [-0.038, 0.079] | -4.665 [-7.484, -1.586] | -0.691 [-1.053, -0.334] |
| POS=ADP | -0.035 [-0.093, 0.029] | -17.648 [-20.699, -14.555] | -2.268 [-2.672, -1.831] |
| POS=ADV | 0.068 [-0.007, 0.145] | -14.257 [-18.724, -9.671] | -1.655 [-2.195, -1.088] |
| POS=CONJ | -0.007 [-0.087, 0.079] | -27.438 [-30.992, -23.719] | -3.351 [-3.934, -2.778] |
| POS=DET | 0.120 [0.064, 0.183] | 26.450 [21.942, 31.384] | 4.621 [3.782, 5.719] |
| POS=NUM | -0.140 [-0.356, 0.081] | -2.531 [-12.951, 7.247] | 0.134 [-1.173, 1.333] |
| POS=PRON | -0.091 [-0.178, -0.011] | -16.163 [-20.135, -11.868] | -2.118 [-2.748, -1.555] |
| POS=PRT | -0.164 [-0.260, -0.071] | -13.426 [-17.953, -8.549] | -2.080 [-2.667, -1.495] |
| POS=VERB | 0.047 [-0.006, 0.098] | -5.230 [-7.424, -2.753] | -0.658 [-0.939, -0.377] |
| log_freq | -0.163 [-0.180, -0.147] | 4.758 [3.698, 5.738] | 1.260 [1.102, 1.435] |
| rel_pos | -0.298 [-0.370, -0.225] | -6.439 [-9.214, -3.706] | -1.323 [-1.823, -0.889] |
| copied | 0.505 [0.437, 0.568] | -21.567 [-25.962, -16.653] | -0.834 [-1.217, -0.381] |
| multi_piece | -0.168 [-0.216, -0.118] | -0.662 [-3.239, 1.989] | -0.740 [-1.186, -0.315] |
| non_first_piece | -0.322 [-0.390, -0.254] | -2.211 [-5.435, 0.697] | 0.249 [-0.187, 0.692] |
| exact_copy | -0.104 [-0.188, -0.030] | -15.715 [-20.178, -11.890] | -1.920 [-2.457, -1.415] |
| log_T | -0.083 [-0.220, 0.052] | 1.400 [-5.030, 7.632] | -0.695 [-1.410, 0.017] |
| R^2 | 0.261 | 0.232 | 0.235 |

OLS with sentence fixed effects: n = 7829 positions in 300 sentences; coefficient [95% cluster-bootstrap CI].

| term | log_trace | r95 | pr |
|---|---|---|---|
| POS=. | 0.953 [0.859, 1.060] | 17.749 [13.066, 22.920] | 6.183 [4.959, 7.694] |
| POS=ADJ | 0.002 [-0.047, 0.049] | -4.348 [-6.556, -1.687] | -0.640 [-1.032, -0.173] |
| POS=ADP | -0.026 [-0.076, 0.028] | -17.111 [-19.710, -14.313] | -2.184 [-2.591, -1.795] |
| POS=ADV | 0.056 [-0.008, 0.128] | -14.213 [-17.499, -10.804] | -1.644 [-2.149, -1.143] |
| POS=CONJ | 0.026 [-0.051, 0.104] | -26.708 [-29.844, -23.399] | -3.199 [-3.861, -2.669] |
| POS=DET | 0.148 [0.099, 0.203] | 24.602 [20.881, 28.554] | 4.502 [3.705, 5.472] |
| POS=NUM | -0.159 [-0.344, 0.034] | -3.533 [-11.788, 4.488] | 0.261 [-1.021, 1.544] |
| POS=PRON | -0.101 [-0.174, -0.029] | -17.248 [-20.668, -13.702] | -2.066 [-2.732, -1.451] |
| POS=PRT | -0.121 [-0.200, -0.043] | -13.715 [-17.326, -9.962] | -2.019 [-2.558, -1.447] |
| POS=VERB | 0.029 [-0.017, 0.076] | -5.929 [-8.005, -3.963] | -0.605 [-0.936, -0.308] |
| log_freq | -0.176 [-0.191, -0.162] | 4.384 [3.520, 5.210] | 1.208 [1.074, 1.359] |
| rel_pos | -0.303 [-0.376, -0.228] | -8.258 [-10.972, -5.725] | -1.516 [-2.067, -1.045] |
| copied | 0.431 [0.375, 0.485] | -3.372 [-6.049, -0.719] | 1.405 [0.786, 2.186] |
| multi_piece | -0.152 [-0.196, -0.106] | 0.886 [-1.414, 3.134] | -0.612 [-1.032, -0.185] |
| non_first_piece | -0.322 [-0.382, -0.253] | -2.904 [-5.830, -0.314] | 0.145 [-0.289, 0.602] |
| R^2 | 0.282 | 0.209 | 0.249 |

## D. Is the unused part structured?

Outlier coordinates (S5 definition): [621, 685, 190, 147, 89, 589, 63, 127, 399]; final-layer share of these: 0.040; final-layer coords with share > 0.02: []. Split-half by sentence: 150 / 150.

(i) Share of the centred state h_j - mean(other half) in the local visible subspace (enrichment = observed / r/d; invisible enrichment = (1 - obs) / (1 - r/d)); `noout`: the outlier coordinates removed from both state and subspace.

| thr | n | mean r | visible share | r/d | enrichment vis | invisible enrichment | noout visible | noout r/d' | noout enrichment |
|---|---|---|---|---|---|---|---|---|---|
| 90 | 7829 | 35.6 | 0.150 [0.148, 0.153] | 0.046 [0.044, 0.049] | 3.24 [3.06, 3.42] | 0.891 [0.888, 0.894] | 0.154 [0.152, 0.157] | 0.047 [0.045, 0.050] | 3.29 [3.10, 3.47] |
| 95 | 7829 | 66.3 | 0.187 [0.184, 0.190] | 0.086 [0.082, 0.091] | 2.17 [2.06, 2.26] | 0.890 [0.885, 0.895] | 0.191 [0.188, 0.194] | 0.087 [0.083, 0.092] | 2.19 [2.08, 2.29] |
| 99 | 7829 | 176.5 | 0.296 [0.291, 0.301] | 0.230 [0.223, 0.238] | 1.29 [1.25, 1.32] | 0.915 [0.906, 0.923] | 0.300 [0.295, 0.305] | 0.233 [0.225, 0.241] | 1.29 [1.25, 1.33] |

(ii) Overlap of the 95% visible subspace with the top-k PCA subspace of encoder states (other half): tr(P_vis P_pca)/k, random expectation r/d.

| k | noout | n | share of PCA subspace in visible | r/d | enrichment |
|---|---|---|---|---|---|
| 10 | False | 7829 | 0.252 [0.245, 0.260] | 0.086 [0.082, 0.091] | 2.92 [2.86, 2.98] |
| 10 | True | 7829 | 0.248 [0.241, 0.256] | 0.087 [0.083, 0.092] | 2.84 [2.78, 2.90] |
| 50 | False | 7829 | 0.200 [0.193, 0.208] | 0.086 [0.082, 0.091] | 2.32 [2.29, 2.35] |
| 50 | True | 7829 | 0.200 [0.193, 0.208] | 0.087 [0.083, 0.092] | 2.29 [2.27, 2.32] |

Outlier coordinates (9): mean share of e_i (i outlier) in the 95% visible subspace 0.085 [0.082, 0.087], random 0.086 [0.082, 0.091], enrichment 0.98 [0.96, 1.00].

(iii) Similarity of 95% visible subspaces (principal angles): mean cos^2 = tr(P1 P2)/min(r1, r2), Haar baseline max(r1, r2)/d; enrichment = tr(P1 P2) / (r1 r2 / d). Clustered by (first) sentence.

| pairs | n | clusters | mean cos^2 | Haar | enrichment | mean r1, r2 |
|---|---|---|---|---|---|---|
| within sentence (random pairs of sentence positions) | 17907 | 300 | 0.291 [0.285, 0.297] | 0.107 [0.103, 0.111] | 2.57 [2.51, 2.62] | 66, 64 |
| within sentence, adjacent positions | 7529 | 300 | 0.344 [0.337, 0.352] | 0.109 [0.105, 0.114] | 2.85 [2.77, 2.93] | 67, 67 |
| across sentences, same token id | 550 | 176 | 0.338 [0.325, 0.353] | 0.103 [0.096, 0.112] | 2.91 [2.72, 3.13] | 64, 60 |
| across sentences, different token id (matched control) | 550 | 176 | 0.243 [0.232, 0.255] | 0.108 [0.101, 0.116] | 2.17 [2.11, 2.23] | 64, 63 |

Top Fisher eigenvector v1 (7829 sentence positions): top eigenvalue of the second moment E[v1 v1^T] 0.220 [0.213, 0.227] (next two 0.050, 0.043; same number of random unit vectors 0.002); |cos(v1, h_j)| 0.152 [0.149, 0.155]; |cos(v1, mean h of other half)| 0.222 [0.217, 0.226]; |cos(v1_a, v1_b)| across sentences 0.197; random-direction |cos| 0.029.

## E. Per encoder layer (leaf = input of encoder block l; sentence positions)

| layer | n sent | PR | r95 | r99 | r99.9 | nrank | log10 tr | H (same sent.) PR | H r95 | H r99.9 | s/sentence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 40 | 7.1 [6.6, 7.7] | 35.8 [33.3, 38.9] | 95.4 [89.9, 102.1] | 240.8 [230.2, 252.8] | 546.3 [527.9, 566.2] | -3.04 [-3.09, -2.97] | 7.7 [6.9, 8.7] | 70.3 [63.0, 79.2] | 404.3 [385.7, 425.5] | 201.2 |
| 6 | 40 | 8.3 [7.7, 9.0] | 49.4 [45.2, 54.4] | 133.1 [124.2, 143.6] | 319.1 [303.9, 335.4] | 640.2 [621.9, 658.1] | -4.26 [-4.34, -4.18] | 7.7 [6.9, 8.7] | 70.3 [63.0, 79.2] | 404.3 [385.7, 425.5] | 30.2 |
| 11 | 40 | 8.6 [7.9, 9.5] | 69.3 [62.6, 77.5] | 181.1 [168.2, 196.4] | 396.4 [378.0, 416.2] | 691.4 [677.9, 705.3] | -5.04 [-5.12, -4.97] | 7.7 [6.9, 8.7] | 70.3 [63.0, 79.2] | 404.3 [385.7, 425.5] | 23.2 |

## Sentences

| idx | L | T | overlap | copy | eps mean | s | output |
|---|---|---|---|---|---|---|---|
| 0 | 24 | 15 | 0.92 | 0 | 0.0148 | 13 | Why do you wonder why there are 360 degrees in a circle? |
| 1 | 51 | 24 | 0.32 | 0 | 0.1444 | 37 | The same is true of the University of California, which has a reputation for a h |
| 2 | 24 | 17 | 0.67 | 0 | 0.0492 | 27 | The draft was a failure, as was the second attempt in 1785. |
| 3 | 40 | 19 | 0.67 | 0 | 0.0388 | 48 | However, it is generally not possible to accurately predict the outcome of a neu |
| 4 | 25 | 13 | 0.20 | 0 | 0.0435 | 34 | North America is the most populated place in the world. |
| 5 | 36 | 19 | 0.46 | 0 | 0.1254 | 43 | The case studies are based on the case of a patient with misophonia. |
| 6 | 41 | 32 | 1.00 | 1 | 0.0069 | 152 | Two reels would be set up to unwind simultaneously so that their strands could b |
| 7 | 27 | 18 | 0.67 | 0 | 0.0528 | 43 | You can also learn about the different kinds of snakes that live in your area. |
| 8 | 37 | 28 | 1.00 | 1 | 0.0249 | 54 | GNF is the GE majority-owned fuel fabrication and fuel engineering services vent |
| 9 | 47 | 24 | 0.91 | 0 | 0.0118 | 47 | We need to recognize that children will likely be exposed to it regardless of wh |
| 10 | 30 | 18 | 0.73 | 0 | 0.0386 | 27 | It will be a miserable and unsatisfactory end to human history. |
| 11 | 30 | 10 | 0.12 | 0 | 0.0609 | 15 | When they are not sure what to say. |
| 12 | 28 | 17 | 0.30 | 0 | 0.0314 | 24 | Astigmatism is a common condition among people of all ages. |
| 13 | 23 | 7 | 0.60 | 0 | 0.0707 | 9 | The couple lost their marriage. |
| 14 | 35 | 26 | 1.00 | 1 | 0.0136 | 43 | EV SSL certificates are used by e-commerce websites, governments, and businesses |
| 15 | 29 | 13 | 0.78 | 0 | 0.0486 | 16 | She was devastated when her parents died of Ebola. |
| 16 | 41 | 32 | 1.00 | 1 | 0.0093 | 65 | Every resident and visitor in the Birch Bay Watershed has the power to help solv |
| 17 | 28 | 13 | 1.00 | 0 | 0.0129 | 18 | Ian has been working in the field for over 35 years. |
| 18 | 38 | 29 | 1.00 | 1 | 0.0096 | 57 | These are only three of the main points that parents could use to be able to han |
| 19 | 28 | 20 | 0.82 | 0 | 0.0295 | 31 | Sand is made of clean, windborne sand grains cemented with calcite. |
| 20 | 40 | 31 | 1.00 | 1 | 0.0148 | 63 | Gram Sabha’s are responsible for initiating the process for determining the exte |
| 21 | 25 | 16 | 1.00 | 1 | 0.0177 | 22 | Your class is allowed to use a graphing calculator for the test? |
| 22 | 60 | 26 | 0.73 | 0 | 0.0364 | 62 | STDs can also cause a male to be infertile because it can block the epididymis. |
| 23 | 42 | 32 | 1.00 | 0 | 0.0148 | 68 | She returns to the general theory that a young woman who everyone thinks is clev |
| 24 | 40 | 31 | 1.00 | 1 | 0.0041 | 63 | CUNY has also developed a relatively simple spreadsheet model (with detailed doc |
| 25 | 50 | 42 | 0.97 | 0 | 0.0057 | 114 | Likewise, painters and philosophers observed geometric shapes and patterns in na |
| 26 | 35 | 32 | 0.81 | 0 | 0.0383 | 69 | The main symptoms of a tremor are tremor and gait problems, but the condition al |
| 27 | 32 | 18 | 0.93 | 0 | 0.0458 | 29 | Green Power Partners are using more than a billion kWh of green power annually. |
| 28 | 35 | 18 | 0.47 | 0 | 0.1010 | 31 | The study found that smoking was a major contributor to the increase in nicotine |
| 29 | 35 | 20 | 0.79 | 0 | 0.0307 | 34 | Your nervous system is just over-stimulated, and you are going to be fine. |
| 30 | 52 | 45 | 0.87 | 0 | 0.0249 | 129 | Europe was a place where storms were associated with the Norse goddess Freya who |
| 31 | 34 | 25 | 1.00 | 1 | 0.0130 | 49 | Both help visualize the distribution of a data series, the former using bars to  |
| 32 | 32 | 23 | 1.00 | 1 | 0.0082 | 39 | To repeat - I'm just using it to illustrate how enzymes carry out a simple react |
| 33 | 32 | 20 | 0.38 | 0 | 0.0325 | 32 | Boil the water for a few minutes, then pour it over the weeds. |
| 34 | 38 | 21 | 0.33 | 0 | 0.0533 | 37 | Crowding out is a way of reducing the amount of money that can be borrowed. |
| 35 | 41 | 21 | 0.57 | 0 | 0.0221 | 40 | It’s important to get a referral to a physiotherapist as soon as possible. |
| 36 | 29 | 20 | 1.00 | 1 | 0.0217 | 31 | It can lead to self-advocacy and empowerment, if used intelligently. |
| 37 | 25 | 16 | 1.00 | 1 | 0.0050 | 21 | The sum of two or more positive integers is a positive integer. |
| 38 | 22 | 11 | 1.00 | 1 | 0.0198 | 13 | Use only if you have no other choice. |
| 39 | 35 | 31 | 0.42 | 0 | 0.0608 | 59 | Animals' Angels is a non-profit organisation that works in the EU to promote ani |
| 40 | 31 | 22 | 0.95 | 0 | 0.0109 | 35 | Although not all of the siblings continued in the Church, the majority were succ |
| 41 | 65 | 48 | 0.81 | 0 | 0.0346 | 204 | Bauhaus was a pioneer in the field of art, and his work was marked by a material |
| 42 | 25 | 14 | 0.64 | 0 | 0.0228 | 20 | After you have all the requirements, you must pass the test. |
| 43 | 37 | 10 | 0.50 | 0 | 0.0688 | 18 | Stress can cause individuals to change their behavior. |
| 44 | 37 | 28 | 1.00 | 1 | 0.0126 | 54 | The role of radiation from the sun and its interactions with the atmosphere, oce |
| 45 | 32 | 21 | 0.94 | 0 | 0.0204 | 34 | If they can review the plans with you, they will feel more at ease about going t |
| 46 | 37 | 14 | 0.67 | 0 | 0.0477 | 23 | They use maps to identify places of interest in their own communities. |
| 47 | 52 | 43 | 1.00 | 1 | 0.0116 | 125 | Get a FREE Special Report from the editors of University Health News, Prostate H |
| 48 | 36 | 27 | 1.00 | 1 | 0.0108 | 53 | Lichens that form a crustlike covering that is thin and tightly bound to the sub |
| 49 | 54 | 45 | 1.00 | 1 | 0.0053 | 136 | And because it's even easier for nursing women to become deficient due to the in |
| 50 | 24 | 7 | 1.00 | 0 | 0.0574 | 16 | Jesus clarified his statement. |
| 51 | 58 | 48 | 1.00 | 1 | 0.0080 | 145 | What person X wanted or what person Y was thinking is not a good subject of hist |
| 52 | 23 | 11 | 0.86 | 0 | 0.0660 | 18 | The leaves were sacrificed to their gods. |
| 53 | 38 | 17 | 0.92 | 0 | 0.0113 | 30 | The Equality Act is important for many reasons to protect people from discrimina |
| 54 | 32 | 22 | 0.92 | 0 | 0.0140 | 36 | These were two different Parasuramas in the lineage of the first Parasurama. |
| 55 | 36 | 18 | 0.89 | 0 | 0.0366 | 31 | Xiaohang Chen was a first-year researcher in law. |
| 56 | 47 | 36 | 0.96 | 0 | 0.0106 | 84 | Hornsey was always heavily wooded, but from Tudor times it was gradually cleared |
| 57 | 29 | 20 | 1.00 | 1 | 0.0108 | 31 | They then asked those young people if they would like to take part in the interv |
| 58 | 19 | 12 | 0.78 | 0 | 0.0324 | 13 | A spinal fracture can occur after a car accident. |
| 59 | 37 | 25 | 1.00 | 0 | 0.0261 | 44 | The technicians’ proof of certification must be kept at their employers’ busines |
| 60 | 28 | 12 | 0.30 | 0 | 0.0594 | 11 | The same question may be repeated over and over again. |
| 61 | 31 | 22 | 0.92 | 0 | 0.0113 | 27 | It is more likely to happen if a person's diabetes isn't properly controlled. |
| 62 | 25 | 17 | 0.93 | 0 | 0.0312 | 17 | The great news is that there has been a movement to combat this problem. |
| 63 | 63 | 27 | 0.89 | 0 | 0.0651 | 48 | The Ryou-Un Maru was a Japanese ghost ship that was washed out to sea by the 201 |
| 64 | 56 | 43 | 1.00 | 0 | 0.0168 | 99 | The GRS was independent of the clinical risk scores and by combining the two ris |
| 65 | 40 | 12 | 0.56 | 0 | 0.0991 | 13 | Girls Scout of America has been a great help. |
| 66 | 23 | 10 | 0.29 | 0 | 0.0153 | 8 | There are many different types of phobia. |
| 67 | 60 | 17 | 0.40 | 0 | 0.1833 | 25 | The spacecraft is a very sophisticated, sophisticated, and sophisticated spacecr |
| 68 | 46 | 37 | 1.00 | 1 | 0.0063 | 79 | It is new in the sense that until fairly recently, the general consensus was tha |
| 69 | 37 | 10 | 0.25 | 0 | 0.1415 | 10 | I was a savage. |
| 70 | 42 | 26 | 1.00 | 0 | 0.0149 | 38 | Good friend he cried good friend, I beg thee to master mine, what is that my goo |
| 71 | 33 | 24 | 0.93 | 0 | 0.0103 | 30 | Mod_python is a way to extend Apache functionality by writing Apache handlers in |
| 72 | 22 | 14 | 0.90 | 0 | 0.0237 | 12 | Planting: The best time to plant is in the spring. |
| 73 | 30 | 20 | 1.00 | 0 | 0.0131 | 22 | It works by measuring tiny quantities of light produced by bacteria, which escap |
| 74 | 31 | 22 | 1.00 | 1 | 0.0116 | 26 | Steatitis can be found in any part of the body as a lump under the skin. |
| 75 | 26 | 17 | 1.00 | 1 | 0.0166 | 17 | They will include a variety of fiction, poetry and non-fiction texts. |
| 76 | 50 | 23 | 0.82 | 0 | 0.0319 | 33 | The curriculum is based on the National Curriculum as well as the National Liter |
| 77 | 36 | 27 | 1.00 | 1 | 0.0133 | 38 | If the tip of the condom feels like it has a lot of air in it, you can easily pu |
| 78 | 36 | 22 | 1.00 | 0 | 0.0234 | 28 | The course is closely related to current issues such as inflation, balance of pa |
| 79 | 31 | 22 | 1.00 | 1 | 0.0215 | 27 | Children in Year 6 were the first to spend an hour of their day learning how to  |
| 80 | 28 | 21 | 0.83 | 0 | 0.0609 | 24 | Internet providers are able to share huge amounts of personal data without ever  |
| 81 | 25 | 16 | 1.00 | 1 | 0.0120 | 15 | Classes are conducted in Spanish and English, to best explain complex grammar le |
| 82 | 35 | 16 | 0.83 | 0 | 0.0599 | 17 | The hand weights were designed to be held in a similar fashion. |
| 83 | 47 | 38 | 1.00 | 1 | 0.0043 | 79 | NBC News reported that this tiny gadget was capable of storing sufficient amount |
| 84 | 28 | 14 | 1.00 | 0 | 0.0510 | 15 | Limestone is a good example of what is involved. |
| 85 | 48 | 20 | 1.00 | 0 | 0.0118 | 29 | Elizabeth and Jane feel for him but he will not give way to feeling sorry for hi |
| 86 | 28 | 16 | 0.62 | 0 | 0.0412 | 18 | Title I is a federal program that helps students achieve their academic goals. |
| 87 | 27 | 11 | 1.00 | 0 | 0.0248 | 10 | Children are more likely to remain obese as adults. |
| 88 | 35 | 15 | 1.00 | 0 | 0.0456 | 18 | The rock became a colorful garden in the middle of the sea. |
| 89 | 23 | 8 | 1.00 | 0 | 0.0425 | 6 | The score is counted. |
| 90 | 28 | 17 | 1.00 | 0 | 0.0135 | 19 | When the boy came of age, he was able to leave home. |
| 91 | 38 | 28 | 1.00 | 0 | 0.0074 | 45 | International Women's Day is an opportunity to recognize the courage and stamina |
| 92 | 23 | 14 | 1.00 | 1 | 0.0126 | 13 | The questions that formed the basis of this new approach were simple. |
| 93 | 24 | 6 | 1.00 | 0 | 0.0547 | 5 | It is easily remembered. |
| 94 | 39 | 20 | 0.67 | 0 | 0.0579 | 27 | The triangle of death is a place that has a lot of great white sharks. |
| 95 | 33 | 24 | 1.00 | 1 | 0.0206 | 35 | Walnuts are known to be helpful in warding off depression and age-related declin |
| 96 | 23 | 14 | 0.36 | 0 | 0.0860 | 14 | They are a bad way to isolate themselves from their friends. |
| 97 | 37 | 26 | 0.95 | 0 | 0.0112 | 42 | There are a variety of social dance and performance dance forms with also a rang |
| 98 | 28 | 19 | 1.00 | 1 | 0.0115 | 23 | The mission of OTN is to support sustainable management of valued aquatic specie |
| 99 | 29 | 12 | 0.33 | 0 | 0.0514 | 12 | Mary was the first woman to have a child. |
| 100 | 36 | 12 | 1.00 | 0 | 0.0409 | 13 | The stability of the supply hose increases with height. |
| 101 | 29 | 13 | 0.45 | 0 | 0.0237 | 13 | Some people find it easier to vote for someone than others. |
| 102 | 35 | 19 | 0.50 | 0 | 0.1016 | 25 | The Painted Desert is a park that is a lot bigger than the desert. |
| 103 | 27 | 20 | 0.60 | 0 | 0.0409 | 26 | You can hold your toddler in a basket and teach him to categorize and organize. |
| 104 | 22 | 11 | 0.14 | 0 | 0.0283 | 10 | He was ill for a long time. |
| 105 | 40 | 17 | 0.31 | 0 | 0.0651 | 23 | The moisture content of canola may be too low to store for long. |
| 106 | 52 | 45 | 0.94 | 0 | 0.0177 | 118 | The work of child protection is probably the most demanding and highly scrutinis |
| 107 | 32 | 18 | 1.00 | 0 | 0.0384 | 24 | 145 million cards are exchanged for Valentine’s Day in the US alone. |
| 108 | 40 | 30 | 1.00 | 0 | 0.0220 | 56 | The most common use of the Arb is by casual visitors who come to walk, run, ski, |
| 109 | 52 | 20 | 0.79 | 0 | 0.0568 | 32 | The Kitemark Teaching Resource is a project funded by the Kennel Club Educationa |
| 110 | 41 | 32 | 1.00 | 1 | 0.0045 | 55 | A hypothesis is a (new) relation between phenomena, expressed as a, for example, |
| 111 | 23 | 14 | 1.00 | 1 | 0.0452 | 12 | The command cards are followed by easy readers and eventually real books. |
| 112 | 37 | 20 | 0.76 | 0 | 0.0482 | 23 | You can also choose from the list of potions which you would like your class to  |
| 113 | 38 | 24 | 0.89 | 0 | 0.0513 | 30 | The Alpha inflators have been a challenge as many of these older vehicles have c |
| 114 | 23 | 10 | 0.50 | 0 | 0.0881 | 7 | The pollsters then question the population. |
| 115 | 24 | 15 | 1.00 | 1 | 0.0251 | 13 | The Republican Party is known for their conservative ideology and strong militar |
| 116 | 61 | 48 | 1.00 | 0 | 0.0086 | 111 | Vim doesn't delete the indent if you type something, even if you delete that som |
| 117 | 41 | 31 | 0.96 | 0 | 0.0224 | 47 | The chip is designed to replace the 168 coaxial cables that are currently needed |
| 118 | 32 | 20 | 1.00 | 0 | 0.0324 | 22 | The legislature tried to pass a constitutional amendment that would make it more |
| 119 | 47 | 38 | 1.00 | 1 | 0.0131 | 68 | A yield curve is a line that plots the interest rates of similar bonds that have |
| 120 | 29 | 19 | 1.00 | 0 | 0.0293 | 21 | The starch is formed after the food is cooked and as the food is cooled. |
| 121 | 31 | 22 | 0.60 | 0 | 0.0312 | 25 | As the foetal size increases, the amount of folic acid in the blood will increas |
| 122 | 48 | 23 | 0.18 | 0 | 0.1448 | 31 | The charges were based on the fact that the company was a monopoly in the medica |
| 123 | 45 | 26 | 0.90 | 0 | 0.0347 | 36 | Layton said that such infestations pose more of a risk to people and pets than t |
| 124 | 28 | 19 | 1.00 | 1 | 0.0160 | 19 | Copper level of 600 mg L-1 decreased plant height, tiller number and leaf number |
| 125 | 34 | 24 | 0.90 | 0 | 0.0204 | 29 | It is a common problem that many people have faced before and it only takes a li |
| 126 | 55 | 14 | 0.78 | 0 | 0.0626 | 16 | The inscription is dated to the 8th century AD. |
| 127 | 42 | 15 | 0.58 | 0 | 0.1270 | 16 | The horse was a symbol of the evolution of the human race. |
| 128 | 47 | 38 | 1.00 | 1 | 0.0188 | 70 | These are by-products, but they can be used to generate electricity through an i |
| 129 | 25 | 16 | 1.00 | 1 | 0.0112 | 15 | Moreover, one sample cannot accurately account for local variations across the s |
| 130 | 40 | 20 | 0.81 | 0 | 0.0217 | 24 | Heartburn is often caused by a burning sensation in the middle of the chest or t |
| 131 | 52 | 43 | 1.00 | 1 | 0.0044 | 89 | Belief, only as an affirmation of creed or doctrine, sets walls around our faith |
| 132 | 47 | 28 | 0.88 | 0 | 0.0312 | 42 | The researchers then injected them with MPTP, a neurotoxin commonly used to indu |
| 133 | 28 | 19 | 0.93 | 0 | 0.0144 | 19 | These extra tools will help the student in his/her preparation for successful ma |
| 134 | 54 | 48 | 0.25 | 0 | 0.0799 | 112 | The centre can also store the phone number of the person who rang the phone, and |
| 135 | 30 | 20 | 0.62 | 0 | 0.0760 | 22 | The average computer would have been able to guess it by a few hundred years ago |
| 136 | 39 | 28 | 0.90 | 0 | 0.0185 | 41 | The Dutch attacks on Portuguese territories continued until 1663, even after the |
| 137 | 21 | 15 | 0.67 | 0 | 0.0302 | 13 | The participants were asked to fill out questionnaires about their eating habits |
| 138 | 27 | 18 | 1.00 | 1 | 0.0047 | 18 | So the gods told Nanahuatzin to jump, and she did. |
| 139 | 41 | 32 | 1.00 | 1 | 0.0068 | 50 | This article concludes by describing how price-level regulation might be accompl |
| 140 | 48 | 13 | 0.55 | 0 | 0.0593 | 15 | The worker may also be given advance notice of the termination. |
| 141 | 48 | 15 | 0.38 | 0 | 0.0589 | 18 | I would like to thank the team for their hard work and dedication.” |
| 142 | 49 | 30 | 0.83 | 0 | 0.0225 | 48 | Painting is a form of art that performs ideological and cognitive tasks, and als |
| 143 | 33 | 21 | 1.00 | 0 | 0.0340 | 24 | The solar system is a speck in a spiral galaxy of several hundred billion stars. |
| 144 | 28 | 19 | 1.00 | 1 | 0.0169 | 20 | The command outputs all the tags created in the project, listed in alphabetical  |
| 145 | 37 | 24 | 1.00 | 0 | 0.0162 | 31 | The evidence that life could arise from non-life is hardly evidence at all, let  |
| 146 | 47 | 32 | 0.92 | 0 | 0.0550 | 52 | The US Cancer Risk Factors: Current information on the fraction of cancers that  |
| 147 | 31 | 16 | 0.85 | 0 | 0.0422 | 16 | The article explains how technology is used to facilitate personalized learning  |
| 148 | 21 | 12 | 1.00 | 1 | 0.0291 | 9 | A guidebook on the methodology can be downloaded here. |
| 149 | 33 | 24 | 1.00 | 1 | 0.0109 | 29 | The two major stages of the system being described here are thus the track switc |
| 150 | 50 | 34 | 0.92 | 0 | 0.0086 | 59 | I'm thrilled that my dance skills can be used in a scientific context to further |
| 151 | 31 | 22 | 1.00 | 1 | 0.0106 | 26 | Once they are harvested, the fibres are gathered to form "balls" to be sold. |
| 152 | 26 | 17 | 1.00 | 1 | 0.0180 | 16 | The app can be downloaded at iTunes for a very pocket-friendly price. |
| 153 | 28 | 13 | 0.70 | 0 | 0.0257 | 11 | It can play a similar role in the Arab world. |
| 154 | 32 | 23 | 1.00 | 1 | 0.0172 | 28 | One major research effort is examining a big problem below the lagoon’s surface: |
| 155 | 27 | 16 | 0.92 | 0 | 0.0207 | 16 | William Hart was a painter and teacher of the Hudson River School. |
| 156 | 28 | 19 | 1.00 | 1 | 0.0123 | 20 | Internet is a wide-open world that offers so many resources for information and  |
| 157 | 28 | 18 | 0.73 | 0 | 0.0386 | 18 | This will make them look like they are looking through a hole in their hand. |
| 158 | 35 | 21 | 0.31 | 0 | 0.1428 | 25 | The stone is a carved stone, and the inscriptions are carved into it. |
| 159 | 48 | 39 | 1.00 | 1 | 0.0167 | 74 | The effects of COVID-19 go far beyond physical health, impacting on “everyday li |
| 160 | 34 | 25 | 1.00 | 1 | 0.0156 | 32 | Parents who put their child on a pedestal can foster grandiose narcissism. |
| 161 | 54 | 12 | 1.00 | 0 | 0.0843 | 14 | It is a movement that is gaining momentum. |
| 162 | 23 | 13 | 0.91 | 0 | 0.0270 | 11 | The beauty of these bodies is essential to our national identity. |
| 163 | 42 | 27 | 0.41 | 0 | 0.0457 | 39 | The number of drowning deaths is higher in the winter months, so the number of d |
| 164 | 22 | 6 | 0.50 | 0 | 0.1149 | 4 | The ban was effective. |
| 165 | 20 | 11 | 1.00 | 1 | 0.0333 | 8 | It ends pretty much every sentence, and marriage. |
| 166 | 71 | 28 | 0.42 | 0 | 0.0644 | 52 | The king's name was Pulu, and Tiglath-pileser was the king's name. |
| 167 | 36 | 11 | 0.50 | 0 | 0.1391 | 11 | The country is a great place to start. |
| 168 | 39 | 27 | 1.00 | 0 | 0.0082 | 38 | We aim to obtain a complete global view of the planet - its history, its geology |
| 169 | 65 | 48 | 1.00 | 0 | 0.0103 | 117 | With a Reynolds amount relating to 10,000, the ordinary blueprint target importa |
| 170 | 43 | 14 | 0.55 | 0 | 0.1036 | 19 | The map of the US is a map of the US. |
| 171 | 32 | 23 | 0.92 | 0 | 0.0105 | 28 | "ppGpp and DksA are found in all bacteria, including harmful ones," she said. |
| 172 | 32 | 13 | 1.00 | 0 | 0.0904 | 12 | Use a chain saw for large, dense plantings. |
| 173 | 24 | 13 | 0.90 | 0 | 0.0363 | 11 | It is a spice that has been used for centuries. |
| 174 | 38 | 29 | 1.00 | 1 | 0.0061 | 43 | This paper is about the role of child-development knowledge and research in inte |
| 175 | 51 | 42 | 1.00 | 1 | 0.0052 | 87 | They included merchants, tenant farmers and estate managers, but many worked in  |
| 176 | 26 | 17 | 0.93 | 0 | 0.0283 | 17 | The results were not statistically significant either before or after the game a |
| 177 | 33 | 16 | 0.69 | 0 | 0.0662 | 17 | The museum is located in the building that houses the Kentucky Coal Museum. |
| 178 | 35 | 21 | 0.93 | 0 | 0.0288 | 26 | Scaling VO2max to body size differences to evaluate associations to cardiovascul |
| 179 | 29 | 19 | 1.00 | 0 | 0.0211 | 21 | Sparklers can burn at 2,000 degrees and cause more injuries than other larger fi |
| 180 | 52 | 43 | 1.00 | 1 | 0.0085 | 94 | This theory hypothesized that shifting social landscapes- due to the recent glob |
| 181 | 34 | 15 | 0.67 | 0 | 0.1049 | 16 | Huell Howser is a former intern at the camp. |
| 182 | 52 | 23 | 0.33 | 0 | 0.0838 | 34 | This is a very important issue, and I think that there is a need to do more rese |
| 183 | 42 | 33 | 0.96 | 0 | 0.0082 | 55 | The physical medium can be many shapes & forms and does not have to be the same  |
| 184 | 46 | 4 | 0.00 | 0 | 0.1226 | 5 | John McCain. |
| 185 | 35 | 12 | 0.75 | 0 | 0.0371 | 11 | We are the first acupuncture clinic in Adelaide. |
| 186 | 34 | 20 | 0.71 | 0 | 0.0418 | 23 | ADCs are devices that combine a number of protection mechanisms in a network dev |
| 187 | 75 | 48 | 1.00 | 0 | 0.0048 | 140 | The University of Arizona, like most institutions of higher education today, has |
| 188 | 24 | 9 | 0.43 | 0 | 0.0626 | 8 | Most people with ID are not employed. |
| 189 | 49 | 29 | 0.77 | 0 | 0.0422 | 49 | Mold can be reduced by keeping the home dry and clean, and by reducing the level |
| 190 | 48 | 39 | 0.96 | 0 | 0.0071 | 76 | The Franciscan Well Brewery was founded in 1998 at an old Franciscan monastery a |
| 191 | 35 | 18 | 1.00 | 0 | 0.0298 | 20 | The findings will help us understand how gene regulation may contribute to speec |
| 192 | 25 | 13 | 0.80 | 0 | 0.0316 | 11 | They then had to write a response to the issue. |
| 193 | 27 | 15 | 0.30 | 0 | 0.1110 | 14 | The earthquakes have been a recurring phenomenon in the past. |
| 194 | 29 | 11 | 1.00 | 0 | 0.0311 | 9 | You no longer need to purchase chlorine buckets. |
| 195 | 27 | 10 | 0.75 | 0 | 0.0581 | 8 | You can help to provide food for youth. |
| 196 | 51 | 39 | 1.00 | 0 | 0.0073 | 78 | Massachusetts was settled mostly by East Anglians, and many of the local towns a |
| 197 | 19 | 10 | 1.00 | 1 | 0.0081 | 7 | But there may be consequences to that choice. |
| 198 | 34 | 24 | 1.00 | 0 | 0.0225 | 31 | This is simply too broad (and important) to be contained in just one part of a m |
| 199 | 48 | 3 | nan | 0 | 0.0977 | 5 |  |
| 200 | 50 | 27 | 0.53 | 0 | 0.0923 | 42 | The fly is a symbol of the state, and the swan is a symbol of the state’s past. |
| 201 | 35 | 13 | 0.70 | 0 | 0.0512 | 13 | The debate over blue light on health raises many questions. |
| 202 | 41 | 32 | 1.00 | 1 | 0.0047 | 51 | The program focused on a set of highly effective practical strategies for female |
| 203 | 25 | 7 | 0.60 | 0 | 0.0596 | 5 | It has no capital city. |
| 204 | 23 | 14 | 1.00 | 1 | 0.0240 | 12 | Exterior: Green in color or with red lenticels. |
| 205 | 52 | 43 | 1.00 | 1 | 0.0050 | 92 | "Fortunately, the Royal Government of Cambodia has instituted measures to ban di |
| 206 | 24 | 10 | 0.40 | 0 | 0.1166 | 9 | Then, the fabric was soaked. |
| 207 | 22 | 15 | 0.64 | 0 | 0.0696 | 13 | You can use a variety of strategies to avoid being pressured. |
| 208 | 24 | 15 | 1.00 | 1 | 0.0365 | 14 | The DRP supports the Sava Countries in River Basin Management. |
| 209 | 31 | 16 | 0.50 | 0 | 0.1041 | 16 | The bursts are a very fast radio burst. |
| 210 | 56 | 31 | 1.00 | 0 | 0.0118 | 55 | Students who are unable to complete an assignment or sit for an examination at t |
| 211 | 39 | 15 | 1.00 | 0 | 0.0140 | 17 | India accounts for about 1.2 million deaths of neonates each year. |
| 212 | 30 | 14 | 0.60 | 0 | 0.0821 | 13 | What are they doing to make the SDGs more accessible? |
| 213 | 56 | 21 | 0.28 | 0 | 0.1749 | 30 | The government has been criticized for its lack of transparency and lack of tran |
| 214 | 37 | 28 | 1.00 | 1 | 0.0033 | 41 | I always thought it would be a better use of the machine’s memory to store two s |
| 215 | 28 | 11 | 0.83 | 0 | 0.0526 | 9 | It's no longer a hard task. |
| 216 | 36 | 15 | 0.75 | 0 | 0.0459 | 15 | You can find this lesson in the Plant and Human Needs Sort. |
| 217 | 32 | 23 | 1.00 | 1 | 0.0153 | 992 | The correlation between lowered protein levels and decreased resistance supports |
| 218 | 45 | 36 | 1.00 | 1 | 0.0030 | 3160 | One type of cancer treatment involves the use of angiogenesis inhibitors – medic |
| 219 | 34 | 23 | 1.00 | 0 | 0.0363 | 18 | The pandemic accelerated a decline in the mental health of the nation’s children |
| 220 | 23 | 13 | 0.91 | 0 | 0.0609 | 7 | The station will continue to teach the Five for Life program. |
| 221 | 23 | 14 | 1.00 | 1 | 0.0263 | 8 | Waxing can draw blood and body fluid from the skin. |
| 222 | 41 | 31 | 0.92 | 0 | 0.0307 | 30 | The majority of children with learning disabilities and ADHD spend more than 80% |
| 223 | 29 | 20 | 1.00 | 1 | 0.0212 | 14 | These are the kinds of things that you hear from parents who are struggling with |
| 224 | 60 | 37 | 0.74 | 0 | 0.0276 | 45 | Vat retting is a process in which the hemp is inoculated with suitable bacteria  |
| 225 | 29 | 20 | 1.00 | 1 | 0.0189 | 15 | This is the first prototype which achieved vertical take-off on 21st October, 19 |
| 226 | 27 | 13 | 0.89 | 0 | 0.0322 | 9 | Abstinence does not reverse for months or even years. |
| 227 | 51 | 24 | 1.00 | 0 | 0.0083 | 25 | The rate of outbreaks from unpasteurized products is about 150 times greater tha |
| 228 | 37 | 28 | 1.00 | 1 | 0.0088 | 30 | If you produce more electricity than you need, you can sell it back to the grid  |
| 229 | 41 | 48 | 0.23 | 0 | 0.1562 | 90 | The tail is a slender, slender, slender, slender, slender, slender, slender, sle |
| 230 | 35 | 22 | 0.92 | 0 | 0.0152 | 24 | It is a Kreis (district) in the north of the Saarland, Germany. |
| 231 | 31 | 23 | 0.27 | 0 | 0.0465 | 24 | Dietary fats are a great source of fats, and they are good for your heart. |
| 232 | 34 | 23 | 0.50 | 0 | 0.0860 | 24 | The LENS programme is a way to help people with diabetes and observable retinopa |
| 233 | 21 | 8 | 0.40 | 0 | 0.1375 | 5 | The car is a vehicle. |
| 234 | 30 | 9 | 1.00 | 0 | 0.0146 | 7 | They want and need happiness, too. |
| 235 | 44 | 34 | 0.85 | 0 | 0.0153 | 51 | The courts in the United States have defined "public use" broadly, so that it ca |
| 236 | 37 | 28 | 1.00 | 1 | 0.0150 | 37 | This is especially concerning when the two sides have unaligned preferences, the |
| 237 | 24 | 14 | 1.00 | 0 | 0.0377 | 11 | SpaceX is now in the race of human class to Mars. |
| 238 | 35 | 25 | 1.00 | 0 | 0.0207 | 28 | The report is a study that estimates the proportion of labour migrant workers am |
| 239 | 31 | 21 | 0.94 | 0 | 0.0495 | 21 | The trenches are lined with concrete or plastic, and covered and sealed with lar |
| 240 | 28 | 18 | 0.33 | 0 | 0.1081 | 16 | Fleagle is a book by Australian author, Boomerang Books. |
| 241 | 46 | 38 | 0.87 | 0 | 0.0307 | 62 | rays are compound, terminal and lateral; bracts and bracteoles absent; rays nume |
| 242 | 31 | 12 | 0.67 | 0 | 0.1011 | 10 | The children were then able to identify social inhibition. |
| 243 | 36 | 24 | 1.00 | 0 | 0.0290 | 28 | The cables are held in a precise location by fitting them into a hole drilled in |
| 244 | 32 | 13 | 0.33 | 0 | 0.0506 | 12 | Simulations require a lot of computing power to simulate. |
| 245 | 55 | 30 | 0.86 | 0 | 0.0159 | 50 | National Science and Technology Week (NSTW) is a celebration of Canada’s histori |
| 246 | 34 | 25 | 0.89 | 0 | 0.0144 | 32 | Psychology is a particular interest in concepts and concept formation, as concep |
| 247 | 38 | 29 | 1.00 | 1 | 0.0095 | 43 | The meeting brought together 50 leaders from the United States and China to disc |
| 248 | 34 | 24 | 1.00 | 0 | 0.0130 | 29 | We need a Gospel that, above all voices, will brood on us with unutterable peace |
| 249 | 38 | 17 | 1.00 | 0 | 0.0306 | 17 | This is a chronic condition that may lead to irreversible neurological symptoms. |
| 250 | 24 | 15 | 1.00 | 1 | 0.0198 | 12 | This call for transparency is a demand for greater explanation and access. |
| 251 | 51 | 33 | 0.96 | 0 | 0.0292 | 55 | "You can take some simple precautions at home and when traveling to prevent pote |
| 252 | 30 | 15 | 0.25 | 0 | 0.0941 | 14 | Steve Job is a famous person who has written about his life. |
| 253 | 24 | 15 | 1.00 | 1 | 0.0096 | 13 | That doesn't mean being perfect or having all the right answers. |
| 254 | 27 | 21 | 0.77 | 0 | 0.0270 | 22 | Probiotics may be able to treat any of the various forms of gastroenteritis. |
| 255 | 40 | 10 | 0.50 | 0 | 0.2225 | 9 | Dr. John A. Snelling. |
| 256 | 47 | 28 | 1.00 | 0 | 0.0316 | 41 | The bananas are one of the most popular foods in the world because of their perf |
| 257 | 26 | 11 | 0.50 | 0 | 0.0955 | 9 | His team was able to find the complex. |
| 258 | 25 | 10 | 0.50 | 0 | 0.0360 | 8 | English is the most popular language in India. |
| 259 | 43 | 12 | 1.00 | 0 | 0.0717 | 12 | This is a case of the system being wrong. |
| 260 | 54 | 43 | 0.85 | 0 | 0.0178 | 89 | If you are using a laptop, make sure that it is stable, on a hard surface (a fol |
| 261 | 42 | 33 | 1.00 | 1 | 0.0120 | 53 | The school must notify parents about any and all ARC meetings scheduled in regar |
| 262 | 55 | 42 | 1.00 | 0 | 0.0095 | 96 | It's an astonishing run of books: The Time Machine (1895), The Island of Dr More |
| 263 | 31 | 24 | 1.00 | 1 | 0.0107 | 36 | Must be the Indians, or the French, or the witches, or even my Dollie. |
| 264 | 27 | 12 | 1.00 | 0 | 0.0176 | 10 | This workshop is for teachers working in remote community schools. |
| 265 | 26 | 11 | 0.89 | 0 | 0.0327 | 9 | We decided to stop volunteer travel to El Salvador. |
| 266 | 63 | 48 | 1.00 | 0 | 0.0050 | 256 | As your cells strive to find the aggressor, in this case, the allergen, they cau |
| 267 | 39 | 26 | 1.00 | 0 | 0.0180 | 40 | Colour negative film is very forgiving of exposure errors and will compensate fo |
| 268 | 35 | 21 | 1.00 | 0 | 0.0139 | 27 | This view creates a love of learning and a resilience that is essential for grea |
| 269 | 35 | 13 | 0.33 | 0 | 0.0847 | 13 | They were able to buy them at a discount. |
| 270 | 21 | 9 | 0.71 | 0 | 0.0264 | 6 | Disease or injury can cause nerve pain. |
| 271 | 28 | 17 | 0.73 | 0 | 0.0404 | 18 | The best way to reduce waste is to reduce the amount of waste we produce. |
| 272 | 68 | 26 | 0.94 | 0 | 0.0236 | 47 | The author has applied hydrolytic treatments, acid and alkaline, to the mother s |
| 273 | 31 | 22 | 1.00 | 1 | 0.0072 | 26 | Salts containing the sulfite ion are called sulfites. |
| 274 | 30 | 19 | 0.80 | 0 | 0.0330 | 21 | He used his best of knowledge to develop the Plum Pudding model of the atom. |
| 275 | 24 | 7 | 1.00 | 0 | 0.0524 | 5 | The coastline is very irregular. |
| 276 | 31 | 17 | 0.57 | 0 | 0.0609 | 18 | Each lesson is a lesson in which teachers are asked to use teaching strategies. |
| 277 | 51 | 21 | 0.71 | 0 | 0.0560 | 29 | India has become a major polluter of water, air, industrial pollution, waste dis |
| 278 | 37 | 10 | 0.75 | 0 | 0.0996 | 9 | Maria was a sailor. |
| 279 | 33 | 21 | 1.00 | 0 | 0.0189 | 25 | Rock Islands Southern Lagoon (Palau) was a mixed natural and cultural site. |
| 280 | 44 | 35 | 0.97 | 0 | 0.0106 | 62 | The report outlines eight domains of human activity in which AI technologies are |
| 281 | 35 | 26 | 0.89 | 0 | 0.0436 | 36 | The fish tank is then recirculated back into the tank via the bell siphon and th |
| 282 | 29 | 12 | 0.75 | 0 | 0.0295 | 11 | ICE provides little information about people it arrests. |
| 283 | 22 | 11 | 1.00 | 0 | 0.0281 | 8 | This corresponds to the total differential of . |
| 284 | 25 | 16 | 0.82 | 0 | 0.0286 | 15 | This period is considered unlucky for marriages and other such ceremonies. |
| 285 | 44 | 35 | 1.00 | 1 | 0.0167 | 63 | The procedure is relatively quick and painless; just look for a door with a sign |
| 286 | 70 | 48 | 1.00 | 0 | 0.0076 | 128 | Functional decline has been identified as the leading complication of hospitalis |
| 287 | 29 | 6 | 0.75 | 0 | 0.0287 | 9 | I am an Israeli. |
| 288 | 37 | 16 | 0.38 | 0 | 0.0633 | 18 | Graphic design is a field that is often overlooked by graphic design students. |
| 289 | 39 | 29 | 0.86 | 0 | 0.0346 | 46 | The salt from Salina Camillone is a very coarse salt, harvested by hand in limit |
| 290 | 22 | 12 | 1.00 | 0 | 0.0367 | 10 | Learn common Tamil phrases for travel with English meanings. |
| 291 | 45 | 34 | 0.90 | 0 | 0.0122 | 62 | As the number of special education students in the district increases, districts |
| 292 | 24 | 16 | 0.83 | 0 | 0.0638 | 16 | The pig was a part of the village life in Victorian England. |
| 293 | 21 | 11 | 1.00 | 0 | 0.0312 | 8 | There were two in 1874 and 1882. |
| 294 | 21 | 12 | 1.00 | 1 | 0.0289 | 10 | Its symptoms include muscle contractions and high fever. |
| 295 | 34 | 13 | 0.36 | 0 | 0.0926 | 13 | The metaphor is repeated in the second part of the passage. |
| 296 | 37 | 25 | 1.00 | 0 | 0.0089 | 35 | They could also help to generate more reliable forecasts of the space climate or |
| 297 | 35 | 23 | 1.00 | 0 | 0.0098 | 31 | Ext Js and angular Js are frameworks to develop the rich user interface in indus |
| 298 | 46 | 35 | 0.71 | 0 | 0.0384 | 66 | The key to putting power back into the hands of voters is to increase voter awar |
| 299 | 42 | 33 | 1.00 | 1 | 0.0080 | 58 | The program on France/Franco-German relations focuses on French foreign and Euro |
