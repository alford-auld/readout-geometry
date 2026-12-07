# Readout geometry on Ettin 17m: E1 and E2

Generated 2026-12-07 12:11:35 from the JSON outputs under `runs/rg/ettin17m` by `readout_geometry/experiments/report_ettin.py`. Models: `jhu-clsp/ettin-encoder-17m`, `jhu-clsp/ettin-enc-from-dec-17m`, `jhu-clsp/ettin-dec-from-enc-17m`, `jhu-clsp/ettin-decoder-17m`. Fisher in hidden space (F_h) unless stated, exact (full vocabulary); the top-K values K = 64, 256, 1024 are compared with it on a fixed subsample of 5000 positions. Visible-subspace threshold 0.95. Bootstrap: 2000 replicates, percentile 95% intervals (E1 clustered by sentence, E2 over types). `init`: same architecture with random weights, seed 0.

Studied position i = the token whose identity is predicted; all token-keyed quantities (type, frequency, word-initial flag) refer to it. The hidden state is read at i + read offset. Conditions: `masked` (token i replaced by the mask token), `visible` (input intact), `next` (input intact, causal model: the state at i - 1 cannot see token i). All four models use the same position sets (seed 0, i >= 2, so the read position is never [CLS]).

| model | attention | final objective | pretrained as | read offset | conditions (primary first) | variants | H9 reference |
|---|---|---|---|---|---|---|---|
| encoder | bidirectional | MLM | encoder (MLM) | 0 | masked, visible | trained, init | own init (ettin-encoder) |
| enc-from-dec | bidirectional | MNTP | decoder (CLM) | -1 | masked, visible | trained | none |
| dec-from-enc | causal | CLM | encoder (MLM) | -1 | next | trained | init of ettin-decoder (identical config, seed, read offset, inputs) |
| decoder | causal | CLM | decoder (CLM) | -1 | next | trained, init | own init (ettin-decoder) |

## Verdicts

Computed with the M1 rules on the primary condition of each model: `fails` if the 95% CI criterion is not met; `fails H9 check` if it is met but the random-init control shows an effect of the same sign and at least half the size; `fails sensitivity sweep` if the point estimate changes side within the K sweep (H2: K = 64, 256, 1024 and exact) or the 0.9 / 0.99 threshold sweep (H3); `holds (H9 not evaluated)` where no matching random-init control exists; else `holds`. Holm-adjusted bootstrap p-values over all rows of this table.

| model | hypothesis | condition | statistic | trained estimate [95% CI] | init estimate [95% CI] | verdict | Holm p (two-sided) |
|---|---|---|---|---|---|---|---|
| encoder | H2 (perm) | masked | median log(PR/PR_perm) | 0.124 [0.121, 0.127] | -7.68e-05 [-7.87e-05, -7.52e-05] | fails | 0.012 |
| encoder | H2 (perm_freq) | masked | median log(PR/PR_perm_freq) | 0.094 [0.092, 0.097] | -7.30e-05 [-7.49e-05, -7.12e-05] | fails | 0.012 |
| encoder | H3 | masked | median phi_S over types (0.95) | 1.101 [1.093, 1.108] | 1.000 [1.000, 1.001] | fails | 0.012 |
| enc-from-dec | H2 (perm) | masked | median log(PR/PR_perm) | 0.127 [0.124, 0.129] | n/a | fails | 0.012 |
| enc-from-dec | H2 (perm_freq) | masked | median log(PR/PR_perm_freq) | 0.099 [0.097, 0.101] | n/a | fails | 0.012 |
| enc-from-dec | H3 | masked | median phi_S over types (0.95) | 1.120 [1.111, 1.130] | n/a | fails | 0.012 |
| dec-from-enc | H2 (perm) | next | median log(PR/PR_perm) | 0.137 [0.133, 0.140] | 1.37e-05 [1.10e-05, 1.67e-05] | fails | 0.012 |
| dec-from-enc | H2 (perm_freq) | next | median log(PR/PR_perm_freq) | 0.083 [0.079, 0.087] | 1.25e-05 [1.00e-05, 1.51e-05] | fails | 0.012 |
| dec-from-enc | H3 | next | median phi_S over types (0.95) | 1.008 [1.001, 1.015] | 0.995 [0.994, 0.996] | fails | 0.021 |
| decoder | H2 (perm) | next | median log(PR/PR_perm) | 0.163 [0.159, 0.166] | 1.37e-05 [1.10e-05, 1.67e-05] | fails | 0.012 |
| decoder | H2 (perm_freq) | next | median log(PR/PR_perm_freq) | 0.116 [0.112, 0.119] | 1.25e-05 [1.00e-05, 1.51e-05] | fails | 0.012 |
| decoder | H3 | next | median phi_S over types (0.95) | 1.061 [1.050, 1.072] | 0.995 [0.994, 0.996] | fails | 0.012 |

## Cross-model summary

Every condition of each model (the bidirectional models: `masked` and `visible` side by side; verdicts only on the primary condition), trained and the two random-init controls; E1 quantities on the `uniform` set, E2 quantities (phi_S, PCA rho) as medians over token types. Columns in 2x2-grid order (see below).

| quantity | encoder masked (trained) | encoder visible (trained) | enc-from-dec masked (trained) | enc-from-dec visible (trained) | dec-from-enc next (trained) | decoder next (trained) | encoder masked (init) | encoder visible (init) | decoder next (init) | bert-base-uncased M1 (reference) |
|---|---|---|---|---|---|---|---|---|---|---|
| condition | masked | visible | masked | visible | next | next | masked | visible | next | masked |
| read offset | 0 | 0 | -1 | -1 | -1 | -1 | 0 | 0 | -1 | 0 |
| accuracy at read position (top-1 = studied token) | 0.533 | 0.993 | 0.516 | 0.995 | 0.266 | 0.276 | 0.000 | 0.000 | 0.000 | 0.610 |
| NLL of studied token (nats, mean) | 2.393 | 0.053 | 2.516 | 0.044 | 4.506 | 4.399 | 10.839 | 10.869 | 10.868 | n/a |
| median H(p) (nats) | 1.982 | 0.006 | 2.119 | 0.009 | 4.591 | 4.474 | 10.787 | 10.788 | 10.788 | 0.906 |
| median PR (F_h) | 5.38 | 3.31 | 5.90 | 3.15 | 18.04 | 18.64 | 123.19 | 123.96 | 123.53 | 3.48 |
| median PR / exp H(p) | 0.606 | 3.013 | 0.591 | 2.929 | 0.182 | 0.208 | 0.003 | 0.003 | 0.003 | 0.856 |
| median r at 0.9 / 0.95 / 0.99 | 28 / 55 / 133 | 11 / 25 / 94 | 31 / 58 / 132 | 9 / 18 / 68 | 83 / 121 / 194 | 83 / 118 / 185 | 128 / 153 / 195 | 128 / 154 / 195 | 128 / 153 / 195 | 12 / 28 / 98 |
| median log(PR/PR_perm) [95% CI] | 0.124 [0.121, 0.127] | 0.304 [0.300, 0.307] | 0.127 [0.124, 0.129] | 0.289 [0.286, 0.292] | 0.137 [0.133, 0.140] | 0.163 [0.159, 0.166] | -7.68e-05 [-7.87e-05, -7.52e-05] | -8.88e-06 [-1.16e-05, -6.44e-06] | 1.37e-05 [1.10e-05, 1.67e-05] | 0.086 [0.084, 0.088] |
| median log(PR/PR_perm_freq) [95% CI] | 0.094 [0.092, 0.097] | 0.285 [0.282, 0.288] | 0.099 [0.097, 0.101] | 0.276 [0.273, 0.279] | 0.083 [0.079, 0.087] | 0.116 [0.112, 0.119] | -7.30e-05 [-7.49e-05, -7.12e-05] | -1.14e-05 [-1.42e-05, -9.12e-06] | 1.25e-05 [1.00e-05, 1.51e-05] | 0.073 [0.070, 0.075] |
| H2 (perm) verdict | fails | (not primary) | fails | (not primary) | fails | fails |  | (not primary) |  | fails |
| phi_S (0.95) [95% CI] | 1.101 [1.093, 1.108] | 1.021 [1.008, 1.035] | 1.120 [1.111, 1.130] | 0.916 [0.892, 0.934] | 1.008 [1.001, 1.015] | 1.061 [1.050, 1.072] | 1.000 [1.000, 1.001] | 0.987 [0.987, 0.988] | 0.995 [0.994, 0.996] | 1.141 [1.135, 1.147] |
| phi_S mismatched [95% CI] | 0.991 [0.982, 1.000] | 0.877 [0.865, 0.885] | 1.014 [1.005, 1.020] | 0.740 [0.729, 0.754] | 0.977 [0.969, 0.983] | 1.012 [1.003, 1.022] | 1.000 [1.000, 1.001] | 0.984 [0.983, 0.984] | 1.001 [1.000, 1.002] | 0.987 [0.982, 0.994] |
| phi_S random [95% CI] | 1.000 [1.000, 1.000] | 1.001 [0.999, 1.001] | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.001] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| PCA rho Cov_S / Cov_all (ceiling) | 0.912 / 0.932 | 0.820 / 0.895 | 0.920 / 0.939 | 0.812 / 0.848 | 0.965 / 0.969 | 0.973 / 0.978 | 0.967 / 0.967 | 0.603 / 0.812 | 0.846 / 0.807 | 0.751 / 0.810 |
| H3 verdict | fails | (not primary) | fails | (not primary) | fails | fails |  | (not primary) |  | fails |
| median abs log(PR_K256 / PR_exact), sens. subsample | 0.060 | 0.022 | 0.063 | 0.014 | 0.297 | 0.303 | 0.387 | 0.398 | 0.396 | n/a |
| H2 statistic (perm) at K = 256 / exact, sens. subsample | 0.102 / 0.127 | 0.298 / 0.304 | 0.099 / 0.123 | 0.278 / 0.290 | 0.065 / 0.136 | 0.080 / 0.160 | 0.010 / -8.12e-05 | 5.28e-04 / -1.14e-05 | 7.37e-04 / 1.54e-05 | n/a |

The BERT column is copied from `runs/rg/m1/e1/summary.json` and `runs/rg/m1/e2/summary.json` (top-K Fisher, K = 256, masked condition, WordPiece tokens, all positions >= 1); n/a where that JSON has no such number. It is a reference, not part of any test here.

2x2 grid, median log(PR/PR_perm) [95% CI], primary condition, trained (H2 verdict):

| final model \ pretrained as | encoder (MLM) | decoder (CLM) |
|---|---|---|
| bidirectional, MLM / MNTP | encoder: 0.124 [0.121, 0.127] (fails) | enc-from-dec: 0.127 [0.124, 0.129] (fails) |
| causal, CLM | dec-from-enc: 0.137 [0.133, 0.140] (fails) | decoder: 0.163 [0.159, 0.166] (fails) |

2x2 grid, median phi_S (0.95) [95% CI], primary condition, trained (H3 verdict):

| final model \ pretrained as | encoder (MLM) | decoder (CLM) |
|---|---|---|
| bidirectional, MLM / MNTP | encoder: 1.101 [1.093, 1.108] (fails) | enc-from-dec: 1.120 [1.111, 1.130] (fails) |
| causal, CLM | dec-from-enc: 1.008 [1.001, 1.015] (fails) | decoder: 1.061 [1.050, 1.072] (fails) |

2x2 grid, accuracy / NLL at the read position, primary condition, trained:

| final model \ pretrained as | encoder (MLM) | decoder (CLM) |
|---|---|---|
| bidirectional, MLM / MNTP | encoder: 0.533 / 2.393 | enc-from-dec: 0.516 / 2.516 |
| causal, CLM | dec-from-enc: 0.266 / 4.506 | decoder: 0.276 / 4.399 |

## Top-K truncation against the exact Fisher (E1 sensitivity subsample, F_h)

Same positions for every K. `exact` is the full-vocabulary Fisher; `log(PR_K/PR_exact)` is per position. The last two columns are the H2 statistic computed at that K (median [95% CI]).

| model | variant/condition | K | n | dropped median | dropped mean | median PR | median log(PR_K/PR_exact) | median abs log(PR_K/PR_exact) | Spearman(PR_K, PR_exact) | median r95 | median r95 - r95_exact | log(PR/PR_perm) | log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| encoder | trained/masked | 64 | 5000 | 0.0288 | 0.0970 | 4.55 | -0.160 | 0.160 | 0.990 | 24 | -31.0 | 0.075 [0.068, 0.083] | 0.062 [0.055, 0.070] |
| encoder | trained/masked | 256 | 5000 | 0.0096 | 0.0425 | 4.95 | -0.060 | 0.060 | 0.998 | 40 | -14.0 | 0.102 [0.093, 0.110] | 0.075 [0.067, 0.082] |
| encoder | trained/masked | 1024 | 5000 | 0.0022 | 0.0129 | 5.15 | -0.016 | 0.016 | 1.000 | 50 | -4.0 | 0.110 [0.103, 0.118] | 0.090 [0.081, 0.096] |
| encoder | trained/masked | exact | 5000 | 0.0000 | 0.0000 | 5.30 | 0.000 | 0.000 | 1.000 | 55 | 0.0 | 0.127 [0.119, 0.134] | 0.088 [0.079, 0.098] |
| encoder | init/masked | 64 | 5000 | 0.9969 | 0.9969 | 41.61 | -1.085 | 1.085 | 0.031 | 50 | -103.0 | 0.006 [0.005, 0.006] | 0.006 [0.006, 0.006] |
| encoder | init/masked | 256 | 5000 | 0.9889 | 0.9889 | 83.64 | -0.387 | 0.387 | -0.003 | 116 | -37.0 | 0.010 [0.009, 0.010] | 0.010 [0.009, 0.010] |
| encoder | init/masked | 1024 | 5000 | 0.9611 | 0.9611 | 109.98 | -0.113 | 0.113 | 0.105 | 145 | -8.0 | -6.21e-04 [-7.46e-04, -4.69e-04] | -3.36e-04 [-4.88e-04, -2.12e-04] |
| encoder | init/masked | exact | 5000 | 0.0000 | 0.0000 | 123.19 | 0.000 | 0.000 | 1.000 | 153 | 0.0 | -8.12e-05 [-8.70e-05, -7.42e-05] | -7.36e-05 [-8.00e-05, -6.87e-05] |
| enc-from-dec | trained/masked | 64 | 5000 | 0.0318 | 0.1032 | 4.89 | -0.172 | 0.172 | 0.989 | 25 | -33.0 | 0.080 [0.073, 0.089] | 0.068 [0.060, 0.076] |
| enc-from-dec | trained/masked | 256 | 5000 | 0.0106 | 0.0456 | 5.43 | -0.063 | 0.063 | 0.998 | 42 | -15.0 | 0.099 [0.090, 0.105] | 0.076 [0.068, 0.086] |
| enc-from-dec | trained/masked | 1024 | 5000 | 0.0025 | 0.0141 | 5.73 | -0.017 | 0.017 | 1.000 | 53 | -4.0 | 0.115 [0.107, 0.122] | 0.093 [0.087, 0.102] |
| enc-from-dec | trained/masked | exact | 5000 | 0.0000 | 0.0000 | 5.86 | 0.000 | 0.000 | 1.000 | 58 | 0.0 | 0.123 [0.116, 0.132] | 0.103 [0.095, 0.111] |
| dec-from-enc | trained/next | 64 | 5000 | 0.2452 | 0.2760 | 9.35 | -0.627 | 0.627 | 0.945 | 35 | -87.0 | 0.028 [0.017, 0.037] | 0.006 [-0.004, 0.017] |
| dec-from-enc | trained/next | 256 | 5000 | 0.1279 | 0.1648 | 12.82 | -0.297 | 0.297 | 0.979 | 74 | -46.0 | 0.065 [0.054, 0.076] | 0.039 [0.027, 0.050] |
| dec-from-enc | trained/next | 1024 | 5000 | 0.0482 | 0.0763 | 15.57 | -0.112 | 0.112 | 0.994 | 105 | -16.0 | 0.096 [0.083, 0.108] | 0.061 [0.050, 0.073] |
| dec-from-enc | trained/next | exact | 5000 | 0.0000 | 0.0000 | 18.06 | 0.000 | 0.000 | 1.000 | 122 | 0.0 | 0.136 [0.125, 0.148] | 0.077 [0.066, 0.088] |
| decoder | trained/next | 64 | 5000 | 0.2346 | 0.2647 | 9.44 | -0.640 | 0.640 | 0.946 | 35 | -84.0 | 0.044 [0.033, 0.056] | 0.037 [0.027, 0.045] |
| decoder | trained/next | 256 | 5000 | 0.1200 | 0.1565 | 12.98 | -0.303 | 0.303 | 0.980 | 74 | -43.0 | 0.080 [0.069, 0.093] | 0.062 [0.050, 0.073] |
| decoder | trained/next | 1024 | 5000 | 0.0449 | 0.0715 | 15.85 | -0.113 | 0.113 | 0.994 | 103 | -14.0 | 0.112 [0.100, 0.124] | 0.093 [0.080, 0.107] |
| decoder | trained/next | exact | 5000 | 0.0000 | 0.0000 | 18.37 | 0.000 | 0.000 | 1.000 | 119 | 0.0 | 0.160 [0.147, 0.173] | 0.108 [0.096, 0.122] |
| decoder | init/next | 64 | 5000 | 0.9969 | 0.9969 | 41.48 | -1.091 | 1.091 | -0.003 | 51 | -102.0 | 8.89e-04 [3.39e-04, 0.001] | 4.76e-04 [-1.83e-04, 0.001] |
| decoder | init/next | 256 | 5000 | 0.9890 | 0.9890 | 83.03 | -0.396 | 0.396 | 0.104 | 117 | -36.0 | 7.37e-04 [2.85e-04, 0.001] | 5.88e-04 [2.25e-04, 0.001] |
| decoder | init/next | 1024 | 5000 | 0.9614 | 0.9614 | 110.33 | -0.113 | 0.113 | 0.469 | 146 | -7.0 | 4.47e-04 [2.20e-04, 6.37e-04] | 4.84e-04 [2.47e-04, 6.71e-04] |
| decoder | init/next | exact | 5000 | 0.0000 | 0.0000 | 123.55 | 0.000 | 0.000 | 1.000 | 153 | 0.0 | 1.54e-05 [4.65e-06, 2.43e-05] | 1.26e-05 [4.77e-06, 2.03e-05] |

### phi_S at K = 256 next to the exact Fisher (part E)

E2 rerun with the M1 top-K code path (K = 256; mean Fisher, permuted control and everything else as in M1) on the trained primary condition (and encoder `visible`), same positions and caches; written to `<model>/e2_topk/`.

| model | variant/condition | Fisher | phi_S 0.9 / 0.95 / 0.99 | phi_S 0.95 [95% CI] | phi - mismatched (0.95) | median r_S 0.9 / 0.95 / 0.99 | PCA rho Cov_S / Cov_all | median dropped mass |
|---|---|---|---|---|---|---|---|---|
| encoder | trained/masked | exact | 1.145 / 1.101 / 1.049 | 1.101 [1.093, 1.108] | 0.102 [0.094, 0.108] | 119 / 157 / 217 | 0.912 / 0.932 | 0.0000 |
| encoder | trained/masked | K = 256 | 1.156 / 1.107 / 1.052 | 1.107 [1.100, 1.115] | 0.108 [0.100, 0.115] | 115 / 153 / 215 | 0.906 / 0.928 | 0.0441 |
| encoder | trained/visible | exact | 1.096 / 1.021 / 0.976 | 1.021 [1.008, 1.035] | 0.135 [0.123, 0.142] | 67 / 110 / 192 | 0.820 / 0.895 | 0.0000 |
| encoder | trained/visible | K = 256 | 1.124 / 1.054 / 0.988 | 1.054 [1.040, 1.066] | 0.163 [0.154, 0.172] | 54 / 92 / 173 | 0.779 / 0.863 | 0.0009 |
| enc-from-dec | trained/masked | exact | 1.160 / 1.120 / 1.069 | 1.120 [1.111, 1.130] | 0.110 [0.104, 0.118] | 116 / 152 / 209 | 0.920 / 0.939 | 0.0000 |
| enc-from-dec | trained/masked | K = 256 | 1.169 / 1.130 / 1.072 | 1.130 [1.118, 1.139] | 0.118 [0.112, 0.125] | 112 / 148 / 206 | 0.915 / 0.935 | 0.0477 |
| dec-from-enc | trained/next | exact | 1.011 / 1.008 / 1.004 | 1.008 [1.001, 1.015] | 0.030 [0.028, 0.032] | 136 / 171 / 222 | 0.965 / 0.969 | 0.0000 |
| dec-from-enc | trained/next | K = 256 | 1.017 / 1.012 / 1.007 | 1.012 [1.004, 1.019] | 0.034 [0.030, 0.036] | 129 / 165 / 218 | 0.960 / 0.965 | 0.1758 |
| decoder | trained/next | exact | 1.065 / 1.061 / 1.058 | 1.061 [1.050, 1.072] | 0.037 [0.032, 0.041] | 135 / 168 / 215 | 0.973 / 0.978 | 0.0000 |
| decoder | trained/next | K = 256 | 1.072 / 1.067 / 1.059 | 1.067 [1.056, 1.077] | 0.043 [0.038, 0.047] | 130 / 163 / 213 | 0.971 / 0.976 | 0.1668 |

## A. Shuffled-context control: recheck and diagnosis

### A1. BERT M1 E2 rerun with the current code

E2 for `bert-base-uncased` (trained; masked, visible, shuffled; top-K, K = 256; M1 settings) was rerun with the current code from an APFS clone of the M1 cache into `runs/rg/m1_recheck` and compared with `runs/rg/m1/e2/summary.json` over every numeric entry of the trained blocks (1427 numbers; 0 only in M1, 0 only in the rerun). Max absolute deviation: 0 (identical).

| condition | statistic (median, 0.95) | M1 JSON | rerun | abs difference |
|---|---|---|---|---|
| masked | phi | 1.141 | 1.141 | 0.000 |
| masked | phi_mismatched | 0.987 | 0.987 | 0.000 |
| masked | phi_perm | 1.035 | 1.035 | 0.000 |
| masked | phi_random | 1.000 | 1.000 | 0.000 |
| visible | phi | 1.178 | 1.178 | 0.000 |
| visible | phi_mismatched | 0.921 | 0.921 | 0.000 |
| visible | phi_perm | 1.009 | 1.009 | 0.000 |
| visible | phi_random | 1.000 | 1.000 | 0.000 |
| shuffled | phi | 1.079 | 1.079 | 0.000 |
| shuffled | phi_mismatched | 1.065 | 1.065 | 0.000 |
| shuffled | phi_perm | 1.044 | 1.044 | 0.000 |
| shuffled | phi_random | 1.000 | 1.000 | 0.000 |

### A2. Output distribution on shuffled-context rows

Rows of the `types` set. `visible`: input intact, read at the studied position. `masked`: studied token masked. `shuffled`: the studied token written into a random other sentence (host) at a slot with the same word-initial flag, read there (the E2 shuffled-context rows, from the cache). `within-sentence`: the studied token written at another slot of its OWN sentence with the same word-initial flag (computed live on a random subsample of rows; the cached sets are also summarised on that subsample). `p(slot token)`: probability of the token originally at the read slot (host token for shuffled / within-sentence; the studied token itself for visible / masked). Per-type: median over types of the type's top-1 rate.

| model | rows | n | top-1 = studied token | per-type median top-1 rate | median p(studied) | mean p(studied) | median H(p) | mean H(p) | median p(slot token) | mean p(slot token) |
|---|---|---|---|---|---|---|---|---|---|---|
| bert-base-uncased | visible (all rows) | 167828 | 0.932 | 0.963 | 0.988 | 0.875 | 0.093 | 0.559 | 0.988 | 0.875 |
| bert-base-uncased | masked (all rows) | 167828 | 0.522 | 0.504 | 0.292 | 0.428 | 1.623 | 1.965 | 0.292 | 0.428 |
| bert-base-uncased | shuffled (all rows) | 167828 | 0.385 | 0.385 | 0.036 | 0.298 | 1.408 | 2.017 | 0.024 | 0.273 |
| bert-base-uncased | visible (subsample n = 16000) | 16000 | 0.928 | 0.962 | 0.987 | 0.872 | 0.097 | 0.575 | 0.987 | 0.872 |
| bert-base-uncased | shuffled (subsample n = 16000) | 16000 | 0.378 | 0.367 | 0.030 | 0.290 | 1.457 | 2.035 | 0.027 | 0.276 |
| bert-base-uncased | within-sentence (subsample n = 16000) | 16000 | 0.504 | 0.500 | 0.253 | 0.424 | 0.851 | 1.554 | 0.010 | 0.241 |
| ettin-encoder | visible (all rows) | 158403 | 0.997 | 1.000 | 0.999 | 0.984 | 0.012 | 0.093 | 0.999 | 0.984 |
| ettin-encoder | masked (all rows) | 158403 | 0.441 | 0.404 | 0.133 | 0.318 | 2.654 | 2.695 | 0.133 | 0.318 |
| ettin-encoder | shuffled (all rows) | 158403 | 0.288 | 0.264 | 0.005 | 0.215 | 2.090 | 2.390 | 0.051 | 0.270 |
| ettin-encoder | shuffled bpe marker matched | 121390 | 0.339 | 0.314 | 0.014 | 0.252 | 2.233 | 2.476 | 0.026 | 0.221 |
| ettin-encoder | shuffled bpe marker mismatched | 37013 | 0.122 | 0.078 | 6.79e-05 | 0.096 | 1.665 | 2.108 | 0.345 | 0.430 |
| ettin-encoder | visible (subsample n = 16000) | 16000 | 0.997 | 1.000 | 0.999 | 0.985 | 0.013 | 0.088 | 0.999 | 0.985 |
| ettin-encoder | shuffled (subsample n = 16000) | 16000 | 0.288 | 0.259 | 0.005 | 0.215 | 2.118 | 2.410 | 0.049 | 0.267 |
| ettin-encoder | within-sentence (subsample n = 16000) | 16000 | 0.560 | 0.565 | 0.397 | 0.466 | 1.219 | 1.734 | 0.009 | 0.183 |

Insertion bookkeeping (shuffled rows): share of rows whose host slot has the same word-initial flag as the studied position, share where the host token equals the inserted token, and for the BPE vocabulary the share where the inserted token and the host token agree on the `Ġ` (preceding-space) marker.

| model | word-initial flag matches | host token = inserted | Ġ marker matches host token | inserted token has Ġ | within-sentence: flag matches |
|---|---|---|---|---|---|
| bert-base-uncased | 0.975 | 0.001 | n/a | n/a | 0.992 |
| ettin-encoder | 0.977 | 0.001 | 0.766 | 0.862 | 0.992 |

### A3. phi_S with Cov_all from the same condition

In E2 the shuffled condition takes Cov_all from the `visible` `uniform` set (there is no shuffled `uniform` set), while Cov_S comes from the shuffled rows. Rerun with Cov_all = covariance of the pooled rows of the set being analysed (all shuffled rows for `shuffled`, all `types` rows for `visible`; type-weighted, 250 rows per type at most): Ettin encoder with the exact Fisher, BERT with top-K (K = 256), everything else as in E2.

| model | condition | Cov_all from | phi_S [95% CI] | phi mismatched | phi - mismatched | median rho(U; Cov_S) | median rho(U; Cov_all) | median r_S |
|---|---|---|---|---|---|---|---|---|
| ettin-encoder | visible | uniform (visible) [E2 as run] | 1.021 [1.008, 1.035] | 0.877 [0.865, 0.885] | 0.135 [0.123, 0.142] | 0.263 | 0.268 | 110 |
| ettin-encoder | visible | pooled rows of the set | 0.993 [0.979, 1.004] | 0.856 [0.847, 0.865] | 0.128 [0.119, 0.137] | 0.263 | 0.275 | 110 |
| ettin-encoder | shuffled | uniform (visible) [E2 as run] | 0.650 [0.644, 0.655] | 0.648 [0.641, 0.653] | 0.002 [0.001, 0.003] | 0.278 | 0.429 | 183 |
| ettin-encoder | shuffled | pooled rows of the set | 0.993 [0.983, 1.002] | 0.990 [0.978, 0.997] | 0.002 [0.002, 0.003] | 0.278 | 0.281 | 183 |
| bert-base-uncased | visible | uniform (visible) [E2 as run] | 1.178 [1.169, 1.189] | 0.921 [0.917, 0.928] | 0.258 [0.247, 0.269] | 0.411 | 0.344 | 190 |
| bert-base-uncased | visible | pooled rows of the set | 1.189 [1.178, 1.198] | 0.927 [0.922, 0.933] | 0.259 [0.249, 0.270] | 0.411 | 0.342 | 190 |
| bert-base-uncased | shuffled | uniform (visible) [E2 as run] | 1.079 [1.077, 1.080] | 1.065 [1.063, 1.066] | 0.014 [0.013, 0.015] | 0.676 | 0.628 | 409 |
| bert-base-uncased | shuffled | pooled rows of the set | 1.019 [1.018, 1.020] | 1.006 [1.004, 1.007] | 0.013 [0.012, 0.014] | 0.676 | 0.665 | 409 |

Computed reading:

- Recheck: max abs deviation 0.000 over 1427 numbers; the current code reproduces the M1 E2 numbers.
- Shuffled rows, top-1 = inserted token: BERT 0.385, Ettin encoder 0.288; median H(p) BERT 1.408, Ettin 2.090; median p(inserted) BERT 0.036, Ettin 0.005. The random-replacement hypothesis predicts that BERT (trained to predict visible tokens that may have been replaced) trusts the inserted token more than Ettin: the copy rate is lower for Ettin (difference -0.097) and its median entropy higher.
- As run, shuffled phi_S - phi_mismatched is 0.002 [0.001, 0.003] for Ettin and 0.014 [0.013, 0.015] for BERT: in both models the shuffled phi_S sits at the level of its mismatched-type control (Ettin phi 0.650 vs mismatched 0.648; BERT 1.079 vs 1.065), i.e. the level of phi_S there is set by how the shuffled states relate to Cov_all, not by type-specific alignment.
- With Cov_all from the pooled rows of the same condition, shuffled phi_S is 0.993 for Ettin (as run 0.650) and 1.019 for BERT; visible phi_S with pooled Cov_all is 0.993 (Ettin) and 1.189 (BERT).
- Conclusion on the bug question: the current code reproduces M1 exactly, so no code change explains 0.650. The value is explained by the Cov_all source: with Cov_all from the same (shuffled) rows phi_S moves from 0.650 to 0.993 (|phi - 1| < 0.05) while phi - mismatched stays at 0.002 (as run 0.002). The shuffled control as defined (Cov_S from shuffled rows, Cov_all from visible uniform rows) mixes two conditions; its level is not comparable across models whose shuffled states sit differently relative to their visible states.
- Random-replacement hypothesis: Ettin copies the inserted token less often than BERT in a foreign sentence (0.288 vs 0.385) but more often within its own sentence (0.560 vs 0.504); for Ettin rows whose inserted token disagrees with the host token on the Ġ marker the copy rate is 0.122 (matched 0.339). The output statistics are only partly consistent with the hypothesis, and they are not what produces phi_S = 0.650 (previous point). Whether the Ettin recipe uses random-token replacement was not verified here.

## B. Local paired H3 (pairs of positions of one type)

Per type of the `types` set, m = 64 of its positions are drawn with a fixed, model-independent seed (identical positions in all four Ettin models), split into half A (first 32) and half B (last 32); consecutive positions within a half form 16 disjoint pairs per half. Per position: the Fisher F(h) (exact F_h for Ettin; top-K, K = 256, for BERT), its eigendecomposition and visible subspace U_t(h) (top r_t eigenvectors, threshold t). Per pair (i, j), Δh = h_i - h_j:

- `own`: v = ||P Δh||² / ||Δh||² with P the projector on span(U_t(h_i)) + span(U_t(h_j)); k = dim of that span; e = v / (k/d). k/d is the exact expectation of v for a uniformly random k-dimensional subspace (checked numerically, see below).
- `other-half` (interpretation of "split-half"; please correct if meant differently): the same Δh, with P built from the pair with the same index in the OTHER half of the same type (U(h_k) + U(h_l), two other positions of the same type). own > other-half means the visible directions of the pair's own positions capture Δh better than the visible directions of other positions of the same type (local, not type-level, visibility).
- `mismatched type`: the same Δh, with P built from the pair with the same index and half of another type σ(S); its own k.
- threshold-free: tf = (Δh^T F̄ Δh / ||Δh||²) / (tr F̄ / d), F̄ = (F(h_i) + F(h_j)) / 2 from the own pair, the other-half pair or the mismatched-type pair (1 = no enrichment; no threshold, does not saturate).
- reference pairs (different types, the analogue of Cov_all): first position of pair q of S with the second position of pair q of a third type τ(S), own projector. "local phi" = median over types of e(same-type pairs) / median over types of e(reference pairs); likewise for tf.
- σ, τ: types in a fixed random order cut into blocks (24 types for Ettin, 6 for BERT); within a block σ = next type, τ = the one after (derangements, σ(S) ≠ τ(S)). Per type the median over its pairs is taken; tables show the median over types with a 95% bootstrap CI over types (2000 replicates); paired differences are formed per pair first.

Threshold 0.95, medians over types [95% CI]:

| model | variant/condition | types | pairs | v own | k/d own | e own | e other-half | e mismatched | own - other-half | own - mismatched | k/d ref | e ref (different types) | local phi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| encoder | trained/masked | 651 | 20832 | 0.479 | 0.500 | 0.978 [0.958, 0.991] | 0.689 [0.682, 0.694] | 0.627 [0.623, 0.635] | 0.289 [0.264, 0.303] | 0.330 [0.311, 0.354] | 0.484 | 0.574 [0.557, 0.587] | 1.703 [1.653, 1.763] |
| encoder | trained/visible | 651 | 20832 | 0.363 | 0.176 | 2.063 [1.948, 2.184] | 0.723 [0.712, 0.735] | 0.619 [0.611, 0.625] | 1.281 [1.166, 1.354] | 1.403 [1.300, 1.513] | 0.189 | 0.507 [0.495, 0.525] | 4.070 [3.761, 4.332] |
| encoder | init/masked | 651 | 20832 | 0.999 | 0.996 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | -2.19e-07 [-7.53e-06, 4.34e-06] | -1.41e-06 [-7.22e-06, 8.16e-06] | 0.996 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| enc-from-dec | trained/masked | 651 | 20832 | 0.455 | 0.521 | 0.899 [0.884, 0.917] | 0.669 [0.662, 0.675] | 0.613 [0.606, 0.618] | 0.231 [0.212, 0.246] | 0.275 [0.261, 0.291] | 0.500 | 0.545 [0.532, 0.560] | 1.648 [1.593, 1.706] |
| enc-from-dec | trained/visible | 651 | 20832 | 0.275 | 0.135 | 2.000 [1.915, 2.110] | 0.638 [0.627, 0.650] | 0.550 [0.543, 0.556] | 1.329 [1.240, 1.398] | 1.442 [1.354, 1.536] | 0.143 | 0.454 [0.445, 0.464] | 4.406 [4.179, 4.678] |
| dec-from-enc | trained/next | 651 | 20832 | 0.821 | 0.967 | 0.947 [0.916, 0.976] | 0.847 [0.811, 0.882] | 0.842 [0.816, 0.887] | 0.014 [0.003, 0.026] | 0.035 [0.022, 0.050] | 0.949 | 0.863 [0.846, 0.884] | 1.096 [1.063, 1.128] |
| decoder | trained/next | 651 | 20832 | 0.757 | 0.941 | 0.884 [0.869, 0.893] | 0.806 [0.779, 0.829] | 0.792 [0.768, 0.823] | 0.018 [0.013, 0.029] | 0.031 [0.015, 0.059] | 0.920 | 0.791 [0.774, 0.805] | 1.118 [1.094, 1.141] |
| decoder | init/next | 651 | 20832 | 1.000 | 1.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | -4.27e-08 [-7.35e-08, -4.77e-09] | 1.58e-08 [-4.58e-08, 6.40e-08] | 1.000 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| bert-base-uncased (top-K 256) | trained/masked | 690 | 22080 | 0.458 | 0.108 | 4.040 [3.883, 4.259] | 2.020 [2.004, 2.063] | 1.366 [1.354, 1.383] | 1.909 [1.789, 2.022] | 2.625 [2.478, 2.789] | 0.111 | 1.155 [1.126, 1.199] | 3.498 [3.308, 3.701] |
| bert-base-uncased (top-K 256) | trained/visible | 690 | 22080 | 0.430 | 0.062 | 6.882 [6.597, 7.154] | 1.597 [1.566, 1.620] | 1.171 [1.160, 1.183] | 5.128 [4.804, 5.367] | 5.714 [5.382, 5.898] | 0.066 | 1.011 [0.981, 1.032] | 6.805 [6.511, 7.134] |

Threshold sweep: k/d own / share of pairs with k >= 0.9 d / e own / e other-half / local phi. Where k approaches d the statistic saturates (e -> 1 for any Δh); the threshold-free version below does not.

| model | variant/condition | t = 0.9 | t = 0.95 | t = 0.99 | median r95 per position |
|---|---|---|---|---|---|
| encoder | trained/masked | 0.299 / 2.4e-04 / 1.185 / 0.678 / 2.464 | 0.500 / 0.04 / 0.978 / 0.689 / 1.703 | 1.000 / 0.64 / 1.000 / 1.000 / 1.000 | 60 |
| encoder | trained/visible | 0.082 / 0.00 / 3.602 / 0.795 / 7.566 | 0.176 / 3.8e-04 / 2.063 / 0.723 / 4.070 | 0.600 / 0.21 / 1.000 / 0.724 / 1.481 | 18 |
| encoder | init/masked | 0.988 / 1.00 / 1.003 / 1.003 / 1.000 | 0.996 / 1.00 / 1.000 / 1.000 / 1.000 | 1.000 / 1.00 / 1.000 / 1.000 / 1.000 | 153 |
| enc-from-dec | trained/masked | 0.320 / 2.4e-04 / 1.052 / 0.647 / 2.314 | 0.521 / 0.04 / 0.899 / 0.669 / 1.648 | 0.998 / 0.65 / 1.000 / 1.000 / 1.012 | 64 |
| enc-from-dec | trained/visible | 0.066 / 0.00 / 3.293 / 0.679 / 7.805 | 0.135 / 0.00 / 2.000 / 0.638 / 4.406 | 0.463 / 0.09 / 0.945 / 0.638 / 1.596 | 14 |
| dec-from-enc | trained/next | 0.670 / 0.04 / 0.739 / 0.587 / 1.124 | 0.967 / 0.59 / 0.947 / 0.847 / 1.096 | 1.000 / 0.96 / 1.000 / 1.000 / 1.000 | 126 |
| decoder | trained/next | 0.666 / 0.03 / 0.693 / 0.550 / 1.192 | 0.941 / 0.54 / 0.884 / 0.806 / 1.118 | 1.000 / 0.95 / 1.000 / 1.000 / 1.000 | 122 |
| decoder | init/next | 1.000 / 1.00 / 1.000 / 1.000 / 1.000 | 1.000 / 1.00 / 1.000 / 1.000 / 1.000 | 1.000 / 1.00 / 1.000 / 1.000 / 1.000 | 153 |
| bert-base-uncased (top-K 256) | trained/masked | 0.055 / 0.00 / 6.016 / 2.346 / 5.211 | 0.108 / 0.00 / 4.040 / 2.020 / 3.498 | 0.279 / 0.00 / 2.187 / 1.563 / 1.682 | 35 |
| bert-base-uncased (top-K 256) | trained/visible | 0.029 / 0.00 / 11.570 / 1.777 / 12.389 | 0.062 / 0.00 / 6.882 / 1.597 / 6.805 | 0.210 / 0.00 / 2.778 / 1.314 / 2.177 | 19 |

Threshold-free enrichment (medians over types [95% CI]) and output distances:

| model | variant/condition | tf own | tf other-half | tf mismatched | own - other-half | own - mismatched | tf ref | local phi (tf) | median sym. KL same-type pairs | median sym. KL reference pairs | median H(p) of positions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| encoder | trained/masked | 0.916 [0.888, 0.942] | 0.726 [0.714, 0.736] | 0.543 [0.535, 0.549] | 0.168 [0.144, 0.207] | 0.357 [0.326, 0.385] | 0.356 [0.351, 0.365] | 2.570 [2.461, 2.655] | 10.436 | 25.654 | 2.678 |
| encoder | trained/visible | 3.491 [3.427, 3.587] | 0.794 [0.760, 0.809] | 0.522 [0.508, 0.538] | 2.394 [2.354, 2.476] | 2.794 [2.691, 2.908] | 0.376 [0.365, 0.389] | 9.272 [8.931, 9.678] | 0.012 | 42.190 | 0.013 |
| encoder | init/masked | 0.994 [0.993, 0.997] | 0.994 [0.993, 0.997] | 0.995 [0.993, 0.996] | -3.93e-05 [-4.58e-05, -3.18e-05] | -3.73e-05 [-4.31e-05, -3.05e-05] | 0.994 [0.992, 0.996] | 1.001 [0.998, 1.003] | 1.28e-05 | 1.30e-05 | 10.787 |
| enc-from-dec | trained/masked | 0.881 [0.838, 0.905] | 0.701 [0.688, 0.715] | 0.523 [0.516, 0.532] | 0.162 [0.128, 0.181] | 0.340 [0.309, 0.368] | 0.338 [0.329, 0.350] | 2.608 [2.461, 2.721] | 10.299 | 24.825 | 2.824 |
| enc-from-dec | trained/visible | 3.149 [3.064, 3.224] | 0.597 [0.578, 0.609] | 0.445 [0.438, 0.457] | 2.308 [2.236, 2.384] | 2.541 [2.469, 2.629] | 0.320 [0.310, 0.332] | 9.840 [9.425, 10.243] | 0.016 | 43.982 | 0.016 |
| dec-from-enc | trained/next | 0.595 [0.585, 0.609] | 0.612 [0.606, 0.623] | 0.554 [0.544, 0.562] | -0.033 [-0.038, -0.021] | 0.043 [0.031, 0.056] | 0.489 [0.481, 0.497] | 1.218 [1.189, 1.252] | 8.678 | 13.555 | 4.915 |
| decoder | trained/next | 0.528 [0.507, 0.547] | 0.527 [0.516, 0.533] | 0.468 [0.460, 0.476] | -0.005 [-0.012, 0.002] | 0.051 [0.040, 0.064] | 0.393 [0.386, 0.403] | 1.343 [1.281, 1.397] | 8.973 | 14.189 | 4.807 |
| decoder | init/next | 0.514 [0.513, 0.516] | 0.984 [0.981, 0.987] | 1.000 [0.998, 1.003] | -0.472 [-0.474, -0.468] | -0.483 [-0.486, -0.481] | 0.512 [0.510, 0.513] | 1.005 [1.002, 1.008] | 0.156 | 0.157 | 10.788 |
| bert-base-uncased (top-K 256) | trained/masked | 5.450 [5.100, 5.807] | 2.859 [2.790, 2.931] | 1.249 [1.222, 1.270] | 1.794 [1.664, 2.073] | 3.902 [3.583, 4.229] | 0.994 [0.973, 1.025] | 5.484 [5.104, 5.805] | 10.110 | 26.666 | 1.655 |
| bert-base-uncased (top-K 256) | trained/visible | 10.483 [10.130, 10.764] | 1.798 [1.737, 1.846] | 0.913 [0.894, 0.933] | 7.948 [7.621, 8.125] | 9.273 [8.947, 9.580] | 0.679 [0.669, 0.700] | 15.435 [14.704, 15.927] | 0.295 | 35.595 | 0.095 |

Random-subspace check: mean of v / (k/d) for Haar-random subspaces of the own pairs' k (0.95; first 64 pairs of the first block, 10 draws each; expected 1):

| model | variant/condition | mean v/(k/d) | sd | draws | Fisher | wall time |
|---|---|---|---|---|---|---|
| encoder | trained/masked | 0.999 | 0.111 | 640 | exact (full vocabulary) | 11m41s |
| encoder | trained/visible | 1.026 | 0.515 | 640 | exact (full vocabulary) | 9m59s |
| encoder | init/masked | 1.000 | 0.005 | 640 | exact (full vocabulary) | 15m54s |
| enc-from-dec | trained/masked | 1.003 | 0.104 | 640 | exact (full vocabulary) | 23m39s |
| enc-from-dec | trained/visible | 0.990 | 0.308 | 640 | exact (full vocabulary) | 12m51s |
| dec-from-enc | trained/next | 0.997 | 0.049 | 640 | exact (full vocabulary) | 10m29s |
| decoder | trained/next | 1.002 | 0.053 | 640 | exact (full vocabulary) | 10m47s |
| decoder | init/next | 1.000 | 0.002 | 640 | exact (full vocabulary) | 9m37s |
| bert-base-uncased (top-K 256) | trained/masked | 0.999 | 0.186 | 640 | top-K, K = 256 | 7m05s |
| bert-base-uncased (top-K 256) | trained/visible | 0.988 | 0.360 | 640 | top-K, K = 256 | 5m48s |

Caveat, own-point geometry: normalised curvature q(x) = (x^T F(h) x / ||x||²) / (tr F / d) of the exact F_h at 64 random `types` positions (median), along the position's own direction h, another position's direction, the mean state, and the centred state. q << 1 along the own direction means the Fisher at h is blind to rescaling h, so any part of Δh along h_i or h_j is invisible to the own pair's projector but not to the other-half / mismatched projectors. This biases `own` DOWN relative to the controls (and affects own and reference pairs alike, so local phi compares like with like).

| model/variant/condition | q(own h) | q(other h) | q(mean state) | q(centred h) |
|---|---|---|---|---|
| ettin-encoder/trained/masked | 7.66e-04 | 0.097 | 0.024 | 0.147 |
| ettin-encoder/trained/visible | 6.80e-04 | 0.080 | 0.032 | 0.295 |
| ettin-encoder/init/masked | 0.009 | 0.009 | 0.009 | 1.009 |
| ettin-enc-from-dec/trained/masked | 0.004 | 0.179 | 0.048 | 0.165 |
| ettin-enc-from-dec/trained/visible | 0.002 | 0.149 | 0.027 | 0.107 |
| ettin-dec-from-enc/trained/next | 0.001 | 0.181 | 0.057 | 0.239 |
| ettin-decoder/trained/next | 0.007 | 0.190 | 0.055 | 0.265 |
| ettin-decoder/init/next | 0.007 | 1.001 | 1.065 | 0.033 |

Computed reading (threshold 0.95 and threshold-free; "excludes 0/1" refers to the 95% CI):

- encoder trained/masked: own - other-half above 0, own - mismatched above 0, local phi above 1 (1.703 [1.653, 1.763]); threshold-free local phi above 1 (2.570 [2.461, 2.655]), tf own - other-half above 0.
- encoder trained/visible: own - other-half above 0, own - mismatched above 0, local phi above 1 (4.070 [3.761, 4.332]); threshold-free local phi above 1 (9.272 [8.931, 9.678]), tf own - other-half above 0.
- encoder init/masked: own - other-half includes 0, own - mismatched includes 0, local phi includes 1 (1.000 [1.000, 1.000]); threshold-free local phi includes 1 (1.001 [0.998, 1.003]), tf own - other-half below 0; 1.00 of the pairs have k >= 0.9 d (saturated).
- enc-from-dec trained/masked: own - other-half above 0, own - mismatched above 0, local phi above 1 (1.648 [1.593, 1.706]); threshold-free local phi above 1 (2.608 [2.461, 2.721]), tf own - other-half above 0.
- enc-from-dec trained/visible: own - other-half above 0, own - mismatched above 0, local phi above 1 (4.406 [4.179, 4.678]); threshold-free local phi above 1 (9.840 [9.425, 10.243]), tf own - other-half above 0.
- dec-from-enc trained/next: own - other-half above 0, own - mismatched above 0, local phi above 1 (1.096 [1.063, 1.128]); threshold-free local phi above 1 (1.218 [1.189, 1.252]), tf own - other-half below 0; 0.59 of the pairs have k >= 0.9 d (saturated).
- decoder trained/next: own - other-half above 0, own - mismatched above 0, local phi above 1 (1.118 [1.094, 1.141]); threshold-free local phi above 1 (1.343 [1.281, 1.397]), tf own - other-half includes 0; 0.54 of the pairs have k >= 0.9 d (saturated).
- decoder init/next: own - other-half below 0, own - mismatched includes 0, local phi above 1 (1.000 [1.000, 1.000]); threshold-free local phi above 1 (1.005 [1.002, 1.008]), tf own - other-half below 0; 1.00 of the pairs have k >= 0.9 d (saturated).
- bert-base-uncased (top-K 256) trained/masked: own - other-half above 0, own - mismatched above 0, local phi above 1 (3.498 [3.308, 3.701]); threshold-free local phi above 1 (5.484 [5.104, 5.805]), tf own - other-half above 0.
- bert-base-uncased (top-K 256) trained/visible: own - other-half above 0, own - mismatched above 0, local phi above 1 (6.805 [6.511, 7.134]); threshold-free local phi above 1 (15.435 [14.704, 15.927]), tf own - other-half above 0.

## C. Entropy-binned tables

Fixed bin edges in nats, shared by all models: 0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, inf (half-open [a, b)). E1 quantities from the per-position E1 outputs (`uniform` set, F_h; Ettin exact, BERT top-K 256), medians per bin.

All models side by side, trained, primary condition (masked / masked / next / next / BERT masked); cell = n / median PR / median r95 / median log(PR/PR_perm_freq):

| H(p) bin | encoder masked | enc-from-dec masked | dec-from-enc next | decoder next | bert-base-uncased masked |
|---|---|---|---|---|---|
| [0, 0.1) | 4440 / 3.27 / 26 / 0.220 | 4072 / 3.38 / 27 / 0.249 | 304 / 2.77 / 52 / 0.024 | 392 / 3.25 / 54 / 0.083 | 12231 / 2.60 / 16 / 0.128 |
| [0.1, 0.5) | 7215 / 3.06 / 24 / 0.186 | 6893 / 3.27 / 25 / 0.237 | 849 / 3.47 / 54 / 0.138 | 1026 / 3.29 / 46 / 0.138 | 8047 / 2.15 / 8 / 0.098 |
| [0.5, 1) | 5375 / 2.76 / 18 / 0.142 | 5248 / 2.88 / 19 / 0.171 | 1169 / 3.38 / 46 / 0.154 | 1280 / 3.32 / 42 / 0.154 | 5644 / 2.09 / 7 / 0.075 |
| [1, 2) | 8116 / 3.72 / 26 / 0.151 | 7994 / 3.84 / 27 / 0.168 | 2914 / 4.21 / 53 / 0.173 | 3258 / 4.37 / 54 / 0.226 | 7442 / 3.28 / 17 / 0.088 |
| [2, 3) | 6573 / 6.28 / 49 / 0.109 | 6692 / 6.42 / 50 / 0.126 | 5712 / 6.62 / 70 / 0.180 | 6081 / 7.10 / 70 / 0.241 | 5514 / 5.58 / 43 / 0.056 |
| [3, 4) | 6794 / 10.54 / 74 / 0.041 | 6641 / 10.85 / 75 / 0.059 | 8386 / 11.07 / 94 / 0.183 | 8376 / 11.86 / 97 / 0.220 | 4874 / 9.32 / 72 / 0.019 |
| [4, 5) | 6408 / 18.14 / 99 / -0.014 | 6757 / 18.96 / 98 / -0.018 | 9848 / 17.87 / 118 / 0.117 | 9807 / 19.40 / 118 / 0.155 | 3791 / 15.75 / 100 / -0.020 |
| [5, 6) | 3838 / 29.69 / 123 / -0.057 | 4300 / 31.77 / 120 / -0.074 | 10334 / 28.81 / 136 / 0.052 | 10051 / 32.17 / 132 / 0.080 | 1864 / 25.61 / 125 / -0.053 |
| [6, inf) | 1241 / 44.72 / 146 / -0.082 | 1403 / 48.76 / 141 / -0.137 | 10484 / 47.16 / 152 / -0.039 | 9729 / 53.26 / 146 / -0.044 | 593 / 41.10 / 146 / -0.067 |

E1 binned, ettin-encoder/trained/masked:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 4440 | 0.041 | 3.27 | 26 | 3.130 | 0.256 | 0.220 |
| [0.1, 0.5) | 7215 | 0.249 | 3.06 | 24 | 2.348 | 0.214 | 0.186 |
| [0.5, 1) | 5375 | 0.740 | 2.76 | 18 | 1.309 | 0.162 | 0.142 |
| [1, 2) | 8116 | 1.471 | 3.72 | 26 | 0.793 | 0.170 | 0.151 |
| [2, 3) | 6573 | 2.489 | 6.28 | 49 | 0.516 | 0.139 | 0.109 |
| [3, 4) | 6794 | 3.509 | 10.54 | 74 | 0.317 | 0.083 | 0.041 |
| [4, 5) | 6408 | 4.469 | 18.14 | 99 | 0.207 | 0.030 | -0.014 |
| [5, 6) | 3838 | 5.405 | 29.69 | 123 | 0.131 | -0.010 | -0.057 |
| [6, inf) | 1241 | 6.347 | 44.72 | 146 | 0.074 | -0.039 | -0.082 |

E1 binned, ettin-encoder/trained/visible:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 42341 | 0.004 | 3.25 | 22 | 3.199 | 0.328 | 0.308 |
| [0.1, 0.5) | 4849 | 0.190 | 3.30 | 45 | 2.600 | 0.211 | 0.192 |
| [0.5, 1) | 1136 | 0.690 | 3.51 | 65 | 1.728 | 0.138 | 0.142 |
| [1, 2) | 787 | 1.376 | 3.98 | 80 | 0.961 | 0.056 | 0.057 |
| [2, 3) | 341 | 2.425 | 5.02 | 90 | 0.444 | 0.044 | 0.053 |
| [3, 4) | 220 | 3.478 | 7.86 | 99 | 0.250 | 0.007 | 0.017 |
| [4, 5) | 184 | 4.477 | 12.60 | 115 | 0.145 | -0.026 | -0.049 |
| [5, 6) | 100 | 5.420 | 24.83 | 130 | 0.104 | -0.019 | -0.011 |
| [6, inf) | 42 | 6.501 | 36.72 | 150 | 0.053 | -0.130 | -0.171 |

E1 binned, ettin-encoder/init/masked:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [0.1, 0.5) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [0.5, 1) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [1, 2) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [2, 3) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [3, 4) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [4, 5) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [5, 6) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [6, inf) | 50000 | 10.787 | 123.19 | 153 | 0.003 | -7.68e-05 | -7.30e-05 |

E1 binned, ettin-encoder/init/visible:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [0.1, 0.5) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [0.5, 1) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [1, 2) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [2, 3) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [3, 4) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [4, 5) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [5, 6) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [6, inf) | 50000 | 10.788 | 123.96 | 154 | 0.003 | -8.88e-06 | -1.14e-05 |

E1 binned, ettin-enc-from-dec/trained/masked:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 4072 | 0.038 | 3.38 | 27 | 3.249 | 0.272 | 0.249 |
| [0.1, 0.5) | 6893 | 0.255 | 3.27 | 25 | 2.474 | 0.261 | 0.237 |
| [0.5, 1) | 5248 | 0.740 | 2.88 | 19 | 1.371 | 0.188 | 0.171 |
| [1, 2) | 7994 | 1.462 | 3.84 | 27 | 0.819 | 0.186 | 0.168 |
| [2, 3) | 6692 | 2.496 | 6.42 | 50 | 0.526 | 0.152 | 0.126 |
| [3, 4) | 6641 | 3.508 | 10.85 | 75 | 0.326 | 0.095 | 0.059 |
| [4, 5) | 6757 | 4.492 | 18.96 | 98 | 0.213 | 0.026 | -0.018 |
| [5, 6) | 4300 | 5.391 | 31.77 | 120 | 0.140 | -0.031 | -0.074 |
| [6, inf) | 1403 | 6.332 | 48.76 | 141 | 0.082 | -0.076 | -0.137 |

E1 binned, ettin-enc-from-dec/trained/visible:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 43390 | 0.007 | 3.13 | 17 | 3.074 | 0.305 | 0.290 |
| [0.1, 0.5) | 4800 | 0.176 | 3.02 | 25 | 2.421 | 0.218 | 0.209 |
| [0.5, 1) | 784 | 0.671 | 3.40 | 51 | 1.664 | 0.168 | 0.165 |
| [1, 2) | 459 | 1.285 | 4.03 | 71 | 1.007 | 0.101 | 0.107 |
| [2, 3) | 213 | 2.484 | 5.30 | 81 | 0.445 | 0.049 | 0.056 |
| [3, 4) | 142 | 3.471 | 8.08 | 92 | 0.256 | -0.006 | -0.010 |
| [4, 5) | 104 | 4.391 | 13.59 | 108 | 0.171 | -0.025 | 0.002 |
| [5, 6) | 76 | 5.406 | 28.39 | 124 | 0.119 | -0.052 | -0.096 |
| [6, inf) | 32 | 6.347 | 47.79 | 145 | 0.074 | -0.107 | -0.105 |

E1 binned, ettin-dec-from-enc/trained/next:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 304 | 0.041 | 2.77 | 52 | 2.667 | 0.034 | 0.024 |
| [0.1, 0.5) | 849 | 0.300 | 3.47 | 54 | 2.559 | 0.199 | 0.138 |
| [0.5, 1) | 1169 | 0.780 | 3.38 | 46 | 1.565 | 0.189 | 0.154 |
| [1, 2) | 2914 | 1.561 | 4.21 | 53 | 0.863 | 0.221 | 0.173 |
| [2, 3) | 5712 | 2.579 | 6.62 | 70 | 0.515 | 0.211 | 0.180 |
| [3, 4) | 8386 | 3.521 | 11.07 | 94 | 0.334 | 0.220 | 0.183 |
| [4, 5) | 9848 | 4.514 | 17.87 | 118 | 0.196 | 0.164 | 0.117 |
| [5, 6) | 10334 | 5.487 | 28.81 | 136 | 0.117 | 0.126 | 0.052 |
| [6, inf) | 10484 | 6.644 | 47.16 | 152 | 0.055 | 0.029 | -0.039 |

E1 binned, ettin-decoder/trained/next:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 392 | 0.044 | 3.25 | 54 | 3.107 | 0.136 | 0.083 |
| [0.1, 0.5) | 1026 | 0.296 | 3.29 | 46 | 2.467 | 0.179 | 0.138 |
| [0.5, 1) | 1280 | 0.746 | 3.32 | 42 | 1.587 | 0.184 | 0.154 |
| [1, 2) | 3258 | 1.562 | 4.37 | 54 | 0.880 | 0.261 | 0.226 |
| [2, 3) | 6081 | 2.569 | 7.10 | 70 | 0.560 | 0.276 | 0.241 |
| [3, 4) | 8376 | 3.518 | 11.86 | 97 | 0.354 | 0.258 | 0.220 |
| [4, 5) | 9807 | 4.510 | 19.40 | 118 | 0.211 | 0.213 | 0.155 |
| [5, 6) | 10051 | 5.484 | 32.17 | 132 | 0.131 | 0.140 | 0.080 |
| [6, inf) | 9729 | 6.634 | 53.26 | 146 | 0.063 | 0.004 | -0.044 |

E1 binned, ettin-decoder/init/next:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [0.1, 0.5) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [0.5, 1) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [1, 2) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [2, 3) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [3, 4) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [4, 5) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [5, 6) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [6, inf) | 50000 | 10.788 | 123.53 | 153 | 0.003 | 1.37e-05 | 1.25e-05 |

E1 binned, bert-base-uncased/trained/masked:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 12231 | 0.017 | 2.60 | 16 | 2.537 | 0.129 | 0.128 |
| [0.1, 0.5) | 8047 | 0.236 | 2.15 | 8 | 1.672 | 0.100 | 0.098 |
| [0.5, 1) | 5644 | 0.737 | 2.09 | 7 | 0.987 | 0.081 | 0.075 |
| [1, 2) | 7442 | 1.447 | 3.28 | 17 | 0.713 | 0.104 | 0.088 |
| [2, 3) | 5514 | 2.486 | 5.58 | 43 | 0.462 | 0.079 | 0.056 |
| [3, 4) | 4874 | 3.478 | 9.32 | 72 | 0.289 | 0.047 | 0.019 |
| [4, 5) | 3791 | 4.442 | 15.75 | 100 | 0.185 | 0.016 | -0.020 |
| [5, 6) | 1864 | 5.375 | 25.61 | 125 | 0.115 | -0.016 | -0.053 |
| [6, inf) | 593 | 6.370 | 41.10 | 146 | 0.062 | -0.058 | -0.067 |

E1 binned, bert-base-uncased/trained/visible:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 30948 | 0.006 | 2.75 | 13 | 2.697 | 0.212 | 0.212 |
| [0.1, 0.5) | 8891 | 0.215 | 2.72 | 21 | 2.111 | 0.122 | 0.120 |
| [0.5, 1) | 3430 | 0.702 | 2.77 | 22 | 1.339 | 0.085 | 0.082 |
| [1, 2) | 2749 | 1.383 | 3.39 | 35 | 0.772 | 0.082 | 0.066 |
| [2, 3) | 1331 | 2.456 | 5.00 | 57 | 0.430 | 0.046 | 0.026 |
| [3, 4) | 965 | 3.473 | 8.15 | 78 | 0.251 | 0.010 | -0.011 |
| [4, 5) | 678 | 4.456 | 12.91 | 101 | 0.150 | -0.014 | -0.029 |
| [5, 6) | 423 | 5.420 | 13.28 | 111 | 0.057 | 0.001 | 0.024 |
| [6, inf) | 585 | 6.865 | 15.25 | 107 | 0.015 | 0.292 | 0.295 |

E1 binned, bert-base-uncased/init/masked:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [0.1, 0.5) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [0.5, 1) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [1, 2) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [2, 3) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [3, 4) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [4, 5) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [5, 6) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [6, inf) | 50000 | 10.172 | 125.67 | 174 | 0.005 | -0.002 | -0.002 |

E1 binned, bert-base-uncased/init/visible:

| H(p) bin | n | median H | median PR | median r95 | median PR/exp H | median log(PR/PR_perm) | median log(PR/PR_perm_freq) |
|---|---|---|---|---|---|---|---|
| [0, 0.1) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [0.1, 0.5) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [0.5, 1) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [1, 2) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [2, 3) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [3, 4) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [4, 5) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [5, 6) | 0 | n/a | n/a | n/a | n/a | n/a | n/a |
| [6, inf) | 50000 | 10.172 | 125.51 | 174 | 0.005 | -0.001 | -0.001 |

Type-level phi_S (0.95) with types binned by the type's mean H(p) (coarser edges 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, inf); medians over the types in a bin:

| model/variant/condition | mean H bin | types | median phi_S | median phi mismatched | median phi - mismatched | median r_S |
|---|---|---|---|---|---|---|
| ettin-encoder/trained/masked | [0, 0.5) | 8 | 1.122 | 0.946 | 0.191 | 98 |
| ettin-encoder/trained/masked | [0.5, 1) | 29 | 1.083 | 0.953 | 0.163 | 113 |
| ettin-encoder/trained/masked | [1, 2) | 123 | 1.100 | 0.973 | 0.131 | 131 |
| ettin-encoder/trained/masked | [2, 3) | 203 | 1.096 | 0.977 | 0.104 | 155 |
| ettin-encoder/trained/masked | [3, 4) | 265 | 1.102 | 1.009 | 0.086 | 163 |
| ettin-encoder/trained/masked | [4, inf) | 23 | 1.127 | 1.064 | 0.069 | 170 |
| ettin-encoder/trained/visible | [0, 0.5) | 651 | 1.021 | 0.877 | 0.135 | 110 |
| ettin-encoder/init/masked | [4, inf) | 651 | 1.000 | 1.000 | -1.27e-07 | 153 |
| ettin-encoder/init/visible | [4, inf) | 651 | 0.987 | 0.984 | 0.004 | 154 |
| ettin-enc-from-dec/trained/masked | [0, 0.5) | 7 | 1.125 | 0.987 | 0.138 | 104 |
| ettin-enc-from-dec/trained/masked | [0.5, 1) | 26 | 1.165 | 1.020 | 0.167 | 114 |
| ettin-enc-from-dec/trained/masked | [1, 2) | 115 | 1.133 | 1.016 | 0.128 | 131 |
| ettin-enc-from-dec/trained/masked | [2, 3) | 180 | 1.136 | 1.024 | 0.114 | 148 |
| ettin-enc-from-dec/trained/masked | [3, 4) | 266 | 1.106 | 1.007 | 0.102 | 157 |
| ettin-enc-from-dec/trained/masked | [4, inf) | 57 | 1.072 | 1.003 | 0.085 | 162 |
| ettin-enc-from-dec/trained/visible | [0, 0.5) | 651 | 0.916 | 0.740 | 0.155 | 93 |
| ettin-dec-from-enc/trained/next | [0.5, 1) | 1 | 0.960 | 0.729 | 0.231 | 79 |
| ettin-dec-from-enc/trained/next | [1, 2) | 9 | 1.001 | 0.760 | 0.209 | 135 |
| ettin-dec-from-enc/trained/next | [2, 3) | 27 | 0.940 | 0.858 | 0.092 | 154 |
| ettin-dec-from-enc/trained/next | [3, 4) | 86 | 0.968 | 0.938 | 0.027 | 156 |
| ettin-dec-from-enc/trained/next | [4, inf) | 528 | 1.019 | 0.985 | 0.029 | 173 |
| ettin-decoder/trained/next | [0.5, 1) | 1 | 1.257 | 0.934 | 0.323 | 84 |
| ettin-decoder/trained/next | [1, 2) | 11 | 1.211 | 0.997 | 0.221 | 140 |
| ettin-decoder/trained/next | [2, 3) | 33 | 1.169 | 1.077 | 0.109 | 155 |
| ettin-decoder/trained/next | [3, 4) | 100 | 1.109 | 1.075 | 0.038 | 160 |
| ettin-decoder/trained/next | [4, inf) | 506 | 1.041 | 1.004 | 0.034 | 170 |
| ettin-decoder/init/next | [4, inf) | 651 | 0.995 | 1.001 | -0.004 | 156 |
| bert-base-uncased/trained/masked | [0, 0.5) | 30 | 1.072 | 0.874 | 0.205 | 224 |
| bert-base-uncased/trained/masked | [0.5, 1) | 75 | 1.108 | 0.905 | 0.173 | 270 |
| bert-base-uncased/trained/masked | [1, 2) | 228 | 1.133 | 0.960 | 0.157 | 333 |
| bert-base-uncased/trained/masked | [2, 3) | 278 | 1.154 | 1.013 | 0.134 | 378 |
| bert-base-uncased/trained/masked | [3, 4) | 79 | 1.147 | 1.027 | 0.116 | 408 |
| bert-base-uncased/trained/visible | [0, 0.5) | 392 | 1.182 | 0.900 | 0.289 | 171 |
| bert-base-uncased/trained/visible | [0.5, 1) | 212 | 1.184 | 0.945 | 0.237 | 213 |
| bert-base-uncased/trained/visible | [1, 2) | 73 | 1.132 | 0.971 | 0.133 | 285 |
| bert-base-uncased/trained/visible | [2, 3) | 8 | 1.054 | 1.013 | 0.066 | 380 |
| bert-base-uncased/trained/visible | [3, 4) | 5 | 1.264 | 1.048 | 0.050 | 247 |
| bert-base-uncased/init/masked | [4, inf) | 690 | 1.001 | 0.999 | 0.001 | 342 |
| bert-base-uncased/init/visible | [4, inf) | 690 | 1.007 | 1.003 | 0.004 | 344 |

Local paired enrichment (part B, 0.95) with pairs binned by (H(p_i) + H(p_j)) / 2 (fixed edges); medians over pairs in the bin (not over types); reference pairs binned the same way; local phi = e own / e ref within the bin:

| model/variant/condition | pair mean H bin | pairs | ref pairs | k/d own | e own | e other-half | e mismatched | e ref | local phi | tf own | tf other-half | tf mismatched | tf ref | local phi (tf) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ettin-encoder/trained/masked | [0, 0.1) | 355 | 46 | 0.195 | 1.979 | 0.633 | 0.605 | 0.487 | 4.063 | 2.044 | 0.499 | 0.520 | 0.366 | 5.589 |
| ettin-encoder/trained/masked | [0.1, 0.5) | 963 | 552 | 0.168 | 2.025 | 0.675 | 0.603 | 0.404 | 5.013 | 2.331 | 0.594 | 0.504 | 0.282 | 8.263 |
| ettin-encoder/trained/masked | [0.5, 1) | 1396 | 1238 | 0.170 | 1.990 | 0.703 | 0.614 | 0.441 | 4.516 | 2.166 | 0.719 | 0.534 | 0.302 | 7.161 |
| ettin-encoder/trained/masked | [1, 2) | 3916 | 4352 | 0.254 | 1.501 | 0.703 | 0.616 | 0.467 | 3.217 | 1.472 | 0.779 | 0.532 | 0.323 | 4.551 |
| ettin-encoder/trained/masked | [2, 3) | 5125 | 6115 | 0.441 | 1.032 | 0.692 | 0.619 | 0.522 | 1.977 | 0.987 | 0.749 | 0.538 | 0.341 | 2.895 |
| ettin-encoder/trained/masked | [3, 4) | 5028 | 5259 | 0.590 | 0.888 | 0.683 | 0.629 | 0.620 | 1.431 | 0.751 | 0.721 | 0.544 | 0.383 | 1.961 |
| ettin-encoder/trained/masked | [4, 5) | 3135 | 2614 | 0.762 | 0.819 | 0.686 | 0.643 | 0.719 | 1.139 | 0.654 | 0.696 | 0.563 | 0.420 | 1.559 |
| ettin-encoder/trained/masked | [5, 6) | 836 | 622 | 0.934 | 0.864 | 0.696 | 0.644 | 0.854 | 1.011 | 0.605 | 0.697 | 0.585 | 0.463 | 1.308 |
| ettin-encoder/trained/masked | [6, inf) | 78 | 34 | 1.000 | 1.000 | 0.694 | 0.622 | 1.000 | 1.000 | 0.539 | 0.613 | 0.546 | 0.469 | 1.149 |
| ettin-encoder/trained/visible | [0, 0.1) | 17110 | 17161 | 0.156 | 2.236 | 0.723 | 0.619 | 0.510 | 4.387 | 3.268 | 0.731 | 0.514 | 0.387 | 8.448 |
| ettin-encoder/trained/visible | [0.1, 0.5) | 2835 | 2801 | 0.273 | 1.438 | 0.751 | 0.619 | 0.540 | 2.665 | 4.492 | 0.929 | 0.562 | 0.380 | 11.806 |
| ettin-encoder/trained/visible | [0.5, 1) | 487 | 483 | 0.383 | 1.105 | 0.747 | 0.633 | 0.534 | 2.068 | 5.418 | 1.145 | 0.550 | 0.349 | 15.543 |
| ettin-encoder/trained/visible | [1, 2) | 287 | 279 | 0.465 | 0.845 | 0.688 | 0.584 | 0.547 | 1.545 | 4.200 | 0.961 | 0.570 | 0.342 | 12.279 |
| ettin-encoder/trained/visible | [2, 3) | 102 | 95 | 0.545 | 0.631 | 0.713 | 0.522 | 0.468 | 1.350 | 2.448 | 1.197 | 0.459 | 0.315 | 7.777 |
| ettin-encoder/trained/visible | [3, 4) | 11 | 11 | 0.676 | 0.534 | 0.570 | 0.594 | 0.474 | 1.126 | 1.265 | 0.705 | 0.793 | 0.372 | 3.406 |
| ettin-encoder/trained/visible | [4, 5) | 0 | 2 | n/a | n/a | n/a | n/a | 0.577 | n/a | n/a | n/a | n/a | 0.511 | n/a |
| ettin-encoder/init/masked | [6, inf) | 20832 | 20832 | 0.996 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.995 | 0.995 | 0.995 | 0.994 | 1.001 |
| ettin-enc-from-dec/trained/masked | [0, 0.1) | 317 | 37 | 0.184 | 1.887 | 0.658 | 0.634 | 0.366 | 5.154 | 2.205 | 0.532 | 0.537 | 0.239 | 9.233 |
| ettin-enc-from-dec/trained/masked | [0.1, 0.5) | 893 | 487 | 0.184 | 1.767 | 0.669 | 0.613 | 0.396 | 4.458 | 2.479 | 0.619 | 0.520 | 0.308 | 8.039 |
| ettin-enc-from-dec/trained/masked | [0.5, 1) | 1332 | 1127 | 0.172 | 1.794 | 0.697 | 0.612 | 0.413 | 4.346 | 2.117 | 0.750 | 0.541 | 0.289 | 7.330 |
| ettin-enc-from-dec/trained/masked | [1, 2) | 3646 | 3889 | 0.266 | 1.313 | 0.696 | 0.612 | 0.443 | 2.961 | 1.444 | 0.775 | 0.519 | 0.309 | 4.679 |
| ettin-enc-from-dec/trained/masked | [2, 3) | 4905 | 6095 | 0.441 | 0.949 | 0.672 | 0.614 | 0.490 | 1.937 | 0.983 | 0.742 | 0.515 | 0.329 | 2.990 |
| ettin-enc-from-dec/trained/masked | [3, 4) | 5064 | 5339 | 0.590 | 0.811 | 0.656 | 0.603 | 0.579 | 1.401 | 0.742 | 0.686 | 0.513 | 0.357 | 2.081 |
| ettin-enc-from-dec/trained/masked | [4, 5) | 3549 | 3032 | 0.758 | 0.771 | 0.655 | 0.606 | 0.673 | 1.146 | 0.626 | 0.649 | 0.526 | 0.391 | 1.601 |
| ettin-enc-from-dec/trained/masked | [5, 6) | 1064 | 773 | 0.914 | 0.824 | 0.653 | 0.614 | 0.788 | 1.045 | 0.563 | 0.618 | 0.528 | 0.413 | 1.363 |
| ettin-enc-from-dec/trained/masked | [6, inf) | 62 | 53 | 1.000 | 1.000 | 0.649 | 0.640 | 1.000 | 1.000 | 0.547 | 0.573 | 0.542 | 0.427 | 1.282 |
| ettin-enc-from-dec/trained/visible | [0, 0.1) | 17532 | 17635 | 0.129 | 2.098 | 0.638 | 0.550 | 0.457 | 4.587 | 3.030 | 0.574 | 0.447 | 0.329 | 9.208 |
| ettin-enc-from-dec/trained/visible | [0.1, 0.5) | 2790 | 2711 | 0.180 | 1.501 | 0.656 | 0.552 | 0.456 | 3.293 | 3.929 | 0.716 | 0.465 | 0.314 | 12.513 |
| ettin-enc-from-dec/trained/visible | [0.5, 1) | 295 | 275 | 0.328 | 0.996 | 0.670 | 0.576 | 0.505 | 1.973 | 5.109 | 0.925 | 0.468 | 0.317 | 16.128 |
| ettin-enc-from-dec/trained/visible | [1, 2) | 160 | 156 | 0.420 | 0.794 | 0.660 | 0.539 | 0.531 | 1.494 | 4.282 | 0.969 | 0.435 | 0.300 | 14.286 |
| ettin-enc-from-dec/trained/visible | [2, 3) | 50 | 50 | 0.533 | 0.625 | 0.703 | 0.626 | 0.505 | 1.238 | 2.007 | 1.182 | 0.506 | 0.359 | 5.593 |
| ettin-enc-from-dec/trained/visible | [3, 4) | 5 | 5 | 0.605 | 0.556 | 0.942 | 0.764 | 0.773 | 0.719 | 1.093 | 1.223 | 0.698 | 0.654 | 1.672 |
| ettin-dec-from-enc/trained/next | [0, 0.1) | 37 | 0 | 0.238 | 1.188 | 0.550 | 0.781 | n/a | n/a | 1.455 | 0.548 | 0.486 | n/a | n/a |
| ettin-dec-from-enc/trained/next | [0.1, 0.5) | 96 | 24 | 0.176 | 1.392 | 0.502 | 0.740 | 0.300 | 4.645 | 1.209 | 0.358 | 0.416 | 0.261 | 4.632 |
| ettin-dec-from-enc/trained/next | [0.5, 1) | 190 | 45 | 0.160 | 1.514 | 0.524 | 0.745 | 0.338 | 4.479 | 1.089 | 0.412 | 0.434 | 0.233 | 4.677 |
| ettin-dec-from-enc/trained/next | [1, 2) | 536 | 392 | 0.391 | 0.924 | 0.590 | 0.779 | 0.488 | 1.894 | 1.106 | 0.528 | 0.446 | 0.287 | 3.855 |
| ettin-dec-from-enc/trained/next | [2, 3) | 1510 | 1481 | 0.539 | 0.784 | 0.636 | 0.823 | 0.537 | 1.459 | 0.727 | 0.563 | 0.488 | 0.352 | 2.067 |
| ettin-dec-from-enc/trained/next | [3, 4) | 3367 | 3698 | 0.734 | 0.731 | 0.717 | 0.833 | 0.633 | 1.155 | 0.666 | 0.616 | 0.526 | 0.441 | 1.509 |
| ettin-dec-from-enc/trained/next | [4, 5) | 5548 | 6010 | 0.898 | 0.766 | 0.828 | 0.832 | 0.722 | 1.061 | 0.610 | 0.627 | 0.544 | 0.484 | 1.260 |
| ettin-dec-from-enc/trained/next | [5, 6) | 5873 | 6004 | 1.000 | 1.000 | 0.965 | 0.838 | 1.000 | 1.000 | 0.563 | 0.625 | 0.571 | 0.507 | 1.111 |
| ettin-dec-from-enc/trained/next | [6, inf) | 3675 | 3178 | 1.000 | 1.000 | 1.000 | 0.797 | 1.000 | 1.000 | 0.551 | 0.604 | 0.583 | 0.531 | 1.038 |
| ettin-decoder/trained/next | [0, 0.1) | 44 | 1 | 0.219 | 1.317 | 0.581 | 0.776 | 0.460 | 2.866 | 1.424 | 0.485 | 0.546 | 0.248 | 5.747 |
| ettin-decoder/trained/next | [0.1, 0.5) | 117 | 28 | 0.141 | 1.285 | 0.534 | 0.757 | 0.283 | 4.547 | 1.434 | 0.465 | 0.433 | 0.213 | 6.746 |
| ettin-decoder/trained/next | [0.5, 1) | 218 | 65 | 0.176 | 1.270 | 0.557 | 0.741 | 0.330 | 3.849 | 1.280 | 0.476 | 0.467 | 0.316 | 4.048 |
| ettin-decoder/trained/next | [1, 2) | 645 | 483 | 0.375 | 0.910 | 0.629 | 0.779 | 0.423 | 2.149 | 1.139 | 0.550 | 0.458 | 0.300 | 3.804 |
| ettin-decoder/trained/next | [2, 3) | 1691 | 1735 | 0.562 | 0.781 | 0.664 | 0.807 | 0.531 | 1.471 | 0.797 | 0.564 | 0.477 | 0.343 | 2.323 |
| ettin-decoder/trained/next | [3, 4) | 3624 | 3962 | 0.734 | 0.726 | 0.713 | 0.781 | 0.608 | 1.196 | 0.645 | 0.569 | 0.478 | 0.397 | 1.626 |
| ettin-decoder/trained/next | [4, 5) | 5578 | 6066 | 0.895 | 0.771 | 0.787 | 0.785 | 0.712 | 1.082 | 0.562 | 0.550 | 0.475 | 0.412 | 1.364 |
| ettin-decoder/trained/next | [5, 6) | 5587 | 5693 | 1.000 | 1.000 | 0.868 | 0.768 | 1.000 | 1.000 | 0.493 | 0.519 | 0.481 | 0.401 | 1.230 |
| ettin-decoder/trained/next | [6, inf) | 3328 | 2799 | 1.000 | 1.000 | 0.972 | 0.725 | 1.000 | 1.000 | 0.418 | 0.465 | 0.453 | 0.377 | 1.107 |
| ettin-decoder/init/next | [6, inf) | 20832 | 20832 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.516 | 0.983 | 1.000 | 0.511 | 1.009 |
| bert-base-uncased/trained/masked | [0, 0.1) | 1501 | 645 | 0.046 | 8.765 | 1.860 | 1.246 | 1.046 | 8.376 | 13.684 | 2.153 | 1.137 | 1.060 | 12.912 |
| bert-base-uncased/trained/masked | [0.1, 0.5) | 2060 | 1821 | 0.034 | 8.780 | 2.268 | 1.313 | 1.106 | 7.942 | 14.940 | 3.264 | 1.200 | 0.915 | 16.333 |
| bert-base-uncased/trained/masked | [0.5, 1) | 2497 | 2750 | 0.036 | 8.254 | 2.306 | 1.329 | 1.180 | 6.994 | 11.531 | 3.474 | 1.217 | 0.885 | 13.031 |
| bert-base-uncased/trained/masked | [1, 2) | 5584 | 6506 | 0.074 | 5.457 | 2.199 | 1.366 | 1.151 | 4.742 | 7.141 | 3.387 | 1.265 | 0.975 | 7.328 |
| bert-base-uncased/trained/masked | [2, 3) | 5347 | 5929 | 0.135 | 3.492 | 2.048 | 1.402 | 1.152 | 3.031 | 4.218 | 3.039 | 1.323 | 1.045 | 4.035 |
| bert-base-uncased/trained/masked | [3, 4) | 3349 | 3125 | 0.190 | 2.839 | 1.931 | 1.420 | 1.282 | 2.214 | 2.949 | 2.646 | 1.288 | 1.083 | 2.722 |
| bert-base-uncased/trained/masked | [4, 5) | 1407 | 1071 | 0.255 | 2.332 | 1.855 | 1.436 | 1.592 | 1.465 | 2.292 | 2.376 | 1.295 | 1.171 | 1.958 |
| bert-base-uncased/trained/masked | [5, 6) | 308 | 214 | 0.315 | 2.002 | 1.765 | 1.448 | 1.723 | 1.162 | 1.916 | 2.153 | 1.369 | 1.246 | 1.538 |
| bert-base-uncased/trained/masked | [6, inf) | 27 | 19 | 0.371 | 1.731 | 1.651 | 1.365 | 1.599 | 1.082 | 1.722 | 1.757 | 1.078 | 1.250 | 1.378 |
| bert-base-uncased/trained/visible | [0, 0.1) | 8567 | 7750 | 0.047 | 9.454 | 1.575 | 1.168 | 0.999 | 9.459 | 11.873 | 1.638 | 0.908 | 0.680 | 17.468 |
| bert-base-uncased/trained/visible | [0.1, 0.5) | 7097 | 7688 | 0.055 | 7.288 | 1.618 | 1.172 | 0.989 | 7.369 | 11.061 | 1.883 | 0.913 | 0.657 | 16.842 |
| bert-base-uncased/trained/visible | [0.5, 1) | 2739 | 2878 | 0.065 | 5.929 | 1.592 | 1.174 | 1.003 | 5.913 | 9.936 | 1.961 | 0.934 | 0.671 | 14.811 |
| bert-base-uncased/trained/visible | [1, 2) | 1885 | 2040 | 0.102 | 3.896 | 1.497 | 1.161 | 1.168 | 3.335 | 7.567 | 2.090 | 0.919 | 0.733 | 10.324 |
| bert-base-uncased/trained/visible | [2, 3) | 876 | 926 | 0.154 | 2.419 | 1.403 | 1.183 | 1.174 | 2.060 | 4.115 | 1.776 | 0.974 | 1.003 | 4.102 |
| bert-base-uncased/trained/visible | [3, 4) | 667 | 650 | 0.171 | 1.664 | 1.507 | 1.212 | 1.115 | 1.492 | 2.781 | 1.957 | 0.950 | 1.504 | 1.849 |
| bert-base-uncased/trained/visible | [4, 5) | 175 | 121 | 0.230 | 1.617 | 1.265 | 1.272 | 1.120 | 1.444 | 1.725 | 1.430 | 0.959 | 0.994 | 1.736 |
| bert-base-uncased/trained/visible | [5, 6) | 31 | 19 | 0.257 | 1.463 | 1.326 | 1.228 | 1.401 | 1.044 | 1.834 | 1.831 | 1.213 | 0.933 | 1.965 |
| bert-base-uncased/trained/visible | [6, inf) | 43 | 8 | 0.279 | 1.429 | 1.382 | 1.138 | 1.470 | 0.972 | 1.866 | 1.736 | 0.956 | 2.857 | 0.653 |

## D. H2 by trace

Statistic: per position log(tr F / tr F_control), median over positions with a 95% bootstrap CI clustered by sentence (2000 replicates), for F_h and F_g, against the uniform permuted codebook (`perm`) and the frequency-matched one (`perm_freq`), on the E1 `uniform` positions. E1 stores tr of both controls for every position, so nothing was recomputed. No trace-based H2 statistic existed for BERT M1: it is not in `readout_geometry` (E1 computes and stores tr but summarises only PR), not in `runs/rg/m1/e1/summary.json`, and not in `report/rg/M1-results.md`; the BERT rows below apply the definition above to the M1 E1 parquet files (top-K, K = 256, with the K = 256 controls). Negative = the trained readout's Fisher has less total mass than with a random codebook (alternatives closer together in embedding space).

| model/variant/condition | F_h vs perm | F_h vs perm_freq | F_g vs perm | F_g vs perm_freq | share > 0 (F_h, perm) | median tr F_h | median tr F_h perm | median tr F_h perm_freq | n |
|---|---|---|---|---|---|---|---|---|---|
| ettin-encoder/trained/masked | -0.626 [-0.629, -0.623] | -0.444 [-0.447, -0.440] | -0.437 [-0.439, -0.434] | -0.311 [-0.313, -0.309] | 0.002 | 6.4937 | 13.5082 | 11.2295 | 50000 |
| ettin-encoder/trained/visible | -0.898 [-0.903, -0.894] | -0.702 [-0.707, -0.698] | -0.709 [-0.713, -0.706] | -0.579 [-0.582, -0.575] | 0.003 | 0.0135 | 0.0346 | 0.0289 | 50000 |
| ettin-encoder/init/masked | -2.09e-04 [-2.10e-04, -2.07e-04] | -2.10e-04 [-2.11e-04, -2.08e-04] | -2.80e-04 [-2.81e-04, -2.79e-04] | -2.80e-04 [-2.81e-04, -2.79e-04] | 0.083 | 0.0643 | 0.0643 | 0.0643 | 50000 |
| ettin-encoder/init/visible | -9.91e-05 [-1.02e-04, -9.65e-05] | -9.72e-05 [-9.96e-05, -9.48e-05] | -1.12e-04 [-1.13e-04, -1.10e-04] | -1.11e-04 [-1.13e-04, -1.10e-04] | 0.313 | 0.0793 | 0.0793 | 0.0793 | 50000 |
| ettin-enc-from-dec/trained/masked | -0.606 [-0.610, -0.602] | -0.444 [-0.447, -0.441] | -0.412 [-0.415, -0.409] | -0.324 [-0.326, -0.321] | 0.002 | 10.2735 | 20.6339 | 17.5512 | 50000 |
| ettin-enc-from-dec/trained/visible | -0.945 [-0.949, -0.941] | -0.780 [-0.783, -0.776] | -0.719 [-0.721, -0.716] | -0.623 [-0.626, -0.620] | 0.004 | 0.0371 | 0.0979 | 0.0839 | 50000 |
| ettin-dec-from-enc/trained/next | -0.603 [-0.606, -0.600] | -0.393 [-0.396, -0.390] | -0.445 [-0.447, -0.443] | -0.312 [-0.314, -0.310] | 0.011 | 4.6397 | 8.6147 | 6.9807 | 50000 |
| ettin-decoder/trained/next | -0.669 [-0.672, -0.666] | -0.430 [-0.433, -0.427] | -0.427 [-0.429, -0.425] | -0.277 [-0.279, -0.275] | 0.006 | 15.5645 | 30.9864 | 24.3977 | 50000 |
| ettin-decoder/init/next | -1.06e-04 [-1.08e-04, -1.04e-04] | -1.06e-04 [-1.08e-04, -1.03e-04] | -9.78e-05 [-9.94e-05, -9.61e-05] | -9.76e-05 [-9.89e-05, -9.59e-05] | 0.303 | 0.0782 | 0.0782 | 0.0782 | 50000 |
| bert-base-uncased/trained/masked | -0.402 [-0.407, -0.397] | -0.416 [-0.420, -0.411] | -0.460 [-0.465, -0.454] | -0.387 [-0.392, -0.382] | 0.088 | 4.6905 | 8.9073 | 9.0910 | 50000 |
| bert-base-uncased/trained/visible | -0.566 [-0.571, -0.561] | -0.577 [-0.581, -0.572] | -0.645 [-0.651, -0.639] | -0.562 [-0.566, -0.556] | 0.081 | 0.1138 | 0.1977 | 0.2010 | 50000 |
| bert-base-uncased/init/masked | 0.005 [0.005, 0.005] | 0.005 [0.005, 0.005] | 2.53e-04 [2.00e-04, 2.97e-04] | 2.19e-04 [1.69e-04, 2.62e-04] | 0.736 | 0.3856 | 0.3843 | 0.3843 | 50000 |
| bert-base-uncased/init/visible | 0.003 [0.003, 0.003] | 0.003 [0.003, 0.003] | 5.08e-04 [4.61e-04, 5.56e-04] | 5.93e-04 [5.37e-04, 6.43e-04] | 0.637 | 0.4036 | 0.4026 | 0.4026 | 50000 |

## Sample sizes

Corpus: 50000 sentences; sentences with >= 1 studied position: 48109 (`uniform` 30617, `types` 46363). The same position sets are used by all four models.

| model | variant/condition | types | type positions | uniform positions | sentences of uniform positions | pairs in B (same-type + reference) |
|---|---|---|---|---|---|---|
| encoder | trained/masked | 651 | 158403 | 50000 | 30617 | 20832 + 20832 ref (651 types) |
| encoder | trained/visible | 651 | 158403 | 50000 | 30617 | 20832 + 20832 ref (651 types) |
| encoder | trained/shuffled | 651 | 158403 | n/a | n/a | not run |
| encoder | init/masked | 651 | 158403 | 50000 | 30617 | 20832 + 20832 ref (651 types) |
| encoder | init/visible | 651 | 158403 | 50000 | 30617 | not run |
| encoder | init/shuffled | 651 | 158403 | n/a | n/a | not run |
| enc-from-dec | trained/masked | 651 | 158403 | 50000 | 30617 | 20832 + 20832 ref (651 types) |
| enc-from-dec | trained/visible | 651 | 158403 | 50000 | 30617 | 20832 + 20832 ref (651 types) |
| dec-from-enc | trained/next | 651 | 158403 | 50000 | 30617 | 20832 + 20832 ref (651 types) |
| decoder | trained/next | 651 | 158403 | 50000 | 30617 | 20832 + 20832 ref (651 types) |
| decoder | init/next | 651 | 158403 | 50000 | 30617 | 20832 + 20832 ref (651 types) |

## jhu-clsp/ettin-encoder-17m

Final model: bidirectional attention, MLM; pretrained as encoder (MLM). Conditions: `masked`, `visible` (primary `masked`). Variants: `trained`, `init`. H9 reference: own init (ettin-encoder).

### H2 (E1, `uniform` set)

| control | variant/condition | space | median log ratio [95% CI] | median PR | median PR_control | n positions | excluded (invalid) |
|---|---|---|---|---|---|---|---|
| perm | trained/masked | F_h | 0.124 [0.121, 0.127] | 5.38 | 4.30 | 50000 | 0 |
| perm | trained/masked | F_g | 0.071 [0.068, 0.073] | 5.19 | 4.40 | 50000 | 0 |
| perm | trained/visible | F_h | 0.304 [0.300, 0.307] | 3.31 | 2.35 | 50000 | 0 |
| perm | trained/visible | F_g | 0.287 [0.284, 0.289] | 3.33 | 2.36 | 50000 | 0 |
| perm | init/masked | F_h | -7.68e-05 [-7.87e-05, -7.52e-05] | 123.19 | 123.19 | 50000 | 0 |
| perm | init/masked | F_g | -5.19e-06 [-5.36e-06, -5.01e-06] | 254.60 | 254.60 | 50000 | 0 |
| perm | init/visible | F_h | -8.88e-06 [-1.16e-05, -6.44e-06] | 123.96 | 123.96 | 50000 | 0 |
| perm | init/visible | F_g | 4.77e-07 [1.77e-07, 7.15e-07] | 254.61 | 254.61 | 50000 | 0 |
| perm_freq | trained/masked | F_h | 0.094 [0.092, 0.097] | 5.38 | 4.45 | 50000 | 0 |
| perm_freq | trained/masked | F_g | 0.054 [0.052, 0.056] | 5.19 | 4.47 | 50000 | 0 |
| perm_freq | trained/visible | F_h | 0.285 [0.282, 0.288] | 3.31 | 2.38 | 50000 | 0 |
| perm_freq | trained/visible | F_g | 0.279 [0.276, 0.282] | 3.33 | 2.40 | 50000 | 0 |
| perm_freq | init/masked | F_h | -7.30e-05 [-7.49e-05, -7.12e-05] | 123.19 | 123.19 | 50000 | 0 |
| perm_freq | init/masked | F_g | -5.25e-06 [-5.42e-06, -5.07e-06] | 254.60 | 254.60 | 50000 | 0 |
| perm_freq | init/visible | F_h | -1.14e-05 [-1.42e-05, -9.12e-06] | 123.96 | 123.96 | 50000 | 0 |
| perm_freq | init/visible | F_g | 2.38e-07 [0.000, 4.77e-07] | 254.61 | 254.61 | 50000 | 0 |

Descriptive (D2), F_h:

| variant/condition | accuracy | NLL mean | median H(p) | PR/expH q25 / median / q75 | share PR <= exp H | rho(PR, exp H) | rho(PR, log freq) | rho(PR, word-initial) | median PR | median entropy rank | median r at 0.9 / 0.95 / 0.99 | median tr F_h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trained/masked | 0.533 | 2.393 | 1.982 | 0.270 / 0.606 / 1.534 | 0.657 | 0.868 | -0.458 | -0.045 | 5.38 | 15.34 | 28 / 55 / 133 | 6.4937 |
| trained/visible | 0.993 | 0.053 | 0.006 | 2.023 / 3.013 / 4.070 | 0.036 | -0.081 | 0.134 | 0.059 | 3.31 | 7.76 | 11 / 25 / 94 | 0.0135 |
| init/masked | 0.000 | 10.839 | 10.787 | 0.003 / 0.003 / 0.003 | 1.000 | 0.054 | -0.012 | 0.027 | 123.19 | 150.85 | 128 / 153 / 195 | 0.0643 |
| init/visible | 0.000 | 10.869 | 10.788 | 0.003 / 0.003 / 0.003 | 1.000 | -0.039 | -0.080 | -0.034 | 123.96 | 151.52 | 128 / 154 / 195 | 0.0793 |

PR against exp H(p), 10 quantile bins, F_h, trained/masked (medians per bin):

| bin | exp H range | n | PR | PR_perm | PR_perm_freq |
|---|---|---|---|---|---|
| 0 | 1.00-1.13 | 5000 | 3.25 | 2.53 | 2.60 |
| 1 | 1.13-1.45 | 5000 | 3.09 | 2.46 | 2.53 |
| 2 | 1.45-2.23 | 5000 | 2.83 | 2.33 | 2.38 |
| 3 | 2.23-3.80 | 5000 | 2.96 | 2.46 | 2.49 |
| 4 | 3.80-7.25 | 5000 | 3.99 | 3.37 | 3.43 |
| 5 | 7.25-15.42 | 5000 | 5.85 | 4.97 | 5.15 |
| 6 | 15.42-32.87 | 5000 | 8.61 | 7.53 | 7.90 |
| 7 | 32.87-68.07 | 5000 | 12.81 | 12.01 | 12.50 |
| 8 | 68.07-150.35 | 5000 | 19.56 | 19.12 | 20.09 |
| 9 | 150.35-3467.42 | 5000 | 32.36 | 34.09 | 35.86 |

PR against exp H(p), 10 quantile bins, F_h, init/masked (medians per bin):

| bin | exp H range | n | PR | PR_perm | PR_perm_freq |
|---|---|---|---|---|---|
| 0 | 48390.50-48391.29 | 4363 | 123.18 | 123.19 | 123.19 |
| 1 | 48391.29-48391.38 | 3720 | 123.18 | 123.19 | 123.19 |
| 2 | 48391.38-48391.47 | 5235 | 123.18 | 123.19 | 123.19 |
| 3 | 48391.47-48391.56 | 6453 | 123.18 | 123.19 | 123.19 |
| 4 | 48391.56-48391.61 | 4815 | 123.19 | 123.19 | 123.19 |
| 5 | 48391.61-48391.66 | 2331 | 123.19 | 123.19 | 123.19 |
| 6 | 48391.66-48391.75 | 6892 | 123.19 | 123.19 | 123.19 |
| 7 | 48391.75-48391.84 | 5903 | 123.19 | 123.19 | 123.19 |
| 8 | 48391.84-48391.93 | 4428 | 123.19 | 123.20 | 123.19 |
| 9 | 48391.93-48392.58 | 5860 | 123.19 | 123.19 | 123.19 |

### H3 (E2, `types` set)

| variant/condition | types | median r_S | phi [95% CI] | phi random | phi mismatched | phi perm | PCA rho Cov_S / Cov_all (ceiling) | eta Cov_S / Cov_all | median kappa |
|---|---|---|---|---|---|---|---|---|---|
| trained/masked | 651 | 157 | 1.101 [1.093, 1.108] | 1.000 [1.000, 1.000] | 0.991 [0.982, 1.000] | 1.009 [1.000, 1.014] | 0.912 / 0.932 | 0.62 / 0.56 | 2.0766 |
| trained/visible | 651 | 110 | 1.021 [1.008, 1.035] | 1.001 [0.999, 1.001] | 0.877 [0.865, 0.885] | 0.899 [0.891, 0.904] | 0.820 / 0.895 | 0.63 / 0.62 | 0.0318 |
| trained/shuffled | 651 | 183 | 0.650 [0.644, 0.655] | 1.000 [0.999, 1.000] | 0.648 [0.641, 0.653] | 0.631 [0.626, 0.637] | 0.952 / 0.972 | 0.39 / 0.60 | 1.6304 |
| init/masked | 651 | 153 | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.001] | 0.967 / 0.967 | 0.99 / 0.99 | 3.348e-06 |
| init/visible | 651 | 154 | 0.987 [0.987, 0.988] | 1.000 [1.000, 1.001] | 0.984 [0.983, 0.984] | 0.987 [0.987, 0.988] | 0.603 / 0.812 | 0.99 / 1.00 | 4.100e-06 |
| init/shuffled | 651 | 154 | 0.987 [0.987, 0.988] | 1.000 [1.000, 1.000] | 0.984 [0.983, 0.984] | 0.988 [0.987, 0.988] | 0.603 / 0.812 | 0.99 / 1.00 | 4.692e-06 |

Threshold sweep (median phi_S [95% CI] at 0.9 / 0.95 / 0.99), paired differences and the anisotropy rerun (top-3 principal directions of Cov_all removed):

| variant/condition | phi at 0.9 / 0.95 / 0.99 | phi - phi_mismatched | phi - phi_random | phi - phi_perm | aniso phi | aniso phi - mismatched |
|---|---|---|---|---|---|---|
| trained/masked | 1.145 [1.137, 1.154] / 1.101 [1.093, 1.108] / 1.049 [1.045, 1.054] | 0.102 [0.094, 0.108] | 0.099 [0.092, 0.109] | 0.086 [0.084, 0.091] | 1.094 [1.087, 1.097] | 0.100 [0.093, 0.105] |
| trained/visible | 1.096 [1.082, 1.111] / 1.021 [1.008, 1.035] / 0.976 [0.970, 0.981] | 0.135 [0.123, 0.142] | 0.020 [0.009, 0.034] | 0.124 [0.115, 0.132] | 1.021 [1.011, 1.030] | 0.132 [0.122, 0.143] |
| trained/shuffled | 0.634 [0.628, 0.641] / 0.650 [0.644, 0.655] / 0.687 [0.683, 0.693] | 0.002 [0.001, 0.003] | -0.349 [-0.356, -0.344] | 0.021 [0.020, 0.023] | 0.879 [0.878, 0.880] | 1.22e-04 [-6.13e-04, 9.39e-04] |
| init/masked | 1.000 [1.000, 1.001] / 1.000 [1.000, 1.001] / 1.000 [0.999, 1.000] | -1.27e-07 [-4.93e-07, 3.02e-07] | -9.74e-05 [-5.10e-04, 3.33e-04] | 5.30e-06 [-4.78e-06, 1.70e-05] | 0.999 [0.999, 1.000] | 9.49e-08 [-2.14e-07, 3.70e-07] |
| init/visible | 0.989 [0.988, 0.989] / 0.987 [0.987, 0.988] / 0.996 [0.995, 0.996] | 0.004 [0.003, 0.004] | -0.013 [-0.014, -0.012] | 9.45e-06 [-1.28e-05, 3.67e-05] | 0.990 [0.990, 0.991] | 0.004 [0.003, 0.004] |
| init/shuffled | 0.989 [0.988, 0.990] / 0.987 [0.987, 0.988] / 0.995 [0.995, 0.996] | 0.004 [0.003, 0.004] | -0.013 [-0.013, -0.012] | -9.48e-06 [-4.18e-05, 2.25e-05] | 0.990 [0.990, 0.991] | 0.004 [0.003, 0.004] |

Split-half check (0.95), phi by token class, and partial Spearman of phi with the WordNet sense count (controlling for log frequency):

| variant/condition | phi out-of-sample | phi in-sample | in - out | word | continuation | other | partial rho phi ~ senses |
|---|---|---|---|---|---|---|---|
| trained/masked | 1.100 [1.095, 1.108] | 1.112 [1.104, 1.120] | 0.010 [0.010, 0.011] | 1.107 [1.099, 1.117] (n=556) | 1.070 [1.042, 1.121] (n=45) | 1.050 [1.031, 1.092] (n=50) | -0.077 [-0.162, 0.010] (n=475) |
| trained/visible | 1.019 [1.010, 1.030] | 1.063 [1.048, 1.073] | 0.039 [0.037, 0.041] | 1.026 [1.012, 1.041] (n=556) | 0.890 [0.869, 0.924] (n=45) | 1.098 [1.043, 1.163] (n=50) | -0.088 [-0.177, 0.003] (n=475) |
| trained/shuffled | 0.649 [0.643, 0.654] | 0.651 [0.646, 0.656] | 0.002 [0.002, 0.002] | 0.648 [0.641, 0.654] (n=556) | 0.618 [0.606, 0.634] (n=45) | 0.707 [0.689, 0.723] (n=50) | 0.199 [0.111, 0.286] (n=475) |
| init/masked | 1.000 [1.000, 1.001] | 1.000 [1.000, 1.001] | -1.35e-07 [-3.63e-07, 1.86e-07] | 1.000 [0.999, 1.001] (n=556) | 0.999 [0.997, 1.001] (n=45) | 1.002 [1.001, 1.005] (n=50) | -0.045 [-0.133, 0.041] (n=475) |
| init/visible | 0.987 [0.987, 0.988] | 0.987 [0.987, 0.988] | -1.71e-07 [-4.02e-07, 5.92e-08] | 0.987 [0.987, 0.988] (n=556) | 0.985 [0.983, 0.987] (n=45) | 0.990 [0.988, 0.992] (n=50) | -0.004 [-0.094, 0.083] (n=475) |
| init/shuffled | 0.987 [0.987, 0.988] | 0.987 [0.987, 0.988] | -2.85e-07 [-4.85e-07, 5.70e-10] | 0.988 [0.987, 0.988] (n=556) | 0.986 [0.984, 0.988] (n=45) | 0.987 [0.986, 0.989] (n=50) | 0.060 [-0.026, 0.148] (n=475) |

Shuffled-context contrast (per type, phi visible - phi shuffled, threshold 0.95):

| variant | median difference [95% CI] |
|---|---|
| trained | 0.380 [0.365, 0.394] |
| init | -4.64e-04 [-0.001, 3.08e-04] |

Read-offset and head-split check (first 512 `uniform` rows, HF logits):

| variant | condition | read offset | accuracy | wrong offset | accuracy at wrong offset | NLL at read offset | max abs logit diff split vs HF | head split ok | offset ok |
|---|---|---|---|---|---|---|---|---|---|
| trained | masked | 0 | 0.561 | -1 | 0.000 | 2.413 | 0.000 | yes | yes |
| trained | visible | 0 | 0.992 | -1 | 0.000 | 0.048 | 0.000 | yes | yes |
| init | masked | 0 | 0.000 | -1 | 0.000 | 10.866 | 0.000 | yes | not required |
| init | visible | 0 | 0.000 | -1 | 0.000 | 10.863 | 0.000 | yes | not required |

E1 positions and invalid Fishers (tr F = 0):

| variant/condition | positions | invalid F_h | invalid F_g | median H(p) | top-1 = studied token |
|---|---|---|---|---|---|
| trained/masked | 50000 | 0 | 0 | 1.982 | 0.533 |
| trained/visible | 50000 | 0 | 0 | 0.006 | 0.993 |
| init/masked | 50000 | 0 | 0 | 10.787 | 0.000 |
| init/visible | 50000 | 0 | 0 | 10.788 | 0.000 |

E2 types:

| variant/condition | types | positions | invalid | median of mean H(p) |
|---|---|---|---|---|
| trained/masked | 651 | 158403 | 0 | 2.884 |
| trained/visible | 651 | 158403 | 0 | 0.082 |
| trained/shuffled | 651 | 158403 | 0 | 2.426 |
| init/masked | 651 | 158403 | 0 | 10.787 |
| init/visible | 651 | 158403 | 0 | 10.788 |
| init/shuffled | 651 | 158403 | 0 | 10.788 |

Random-subspace sanity check (expected about 1):

| variant/condition | median phi_random [95% CI] | ratio-of-means median |
|---|---|---|
| trained/masked | 1.000 [1.000, 1.000] | 1.000 |
| trained/visible | 1.001 [0.999, 1.001] | 1.000 |
| trained/shuffled | 1.000 [0.999, 1.000] | 1.000 |
| init/masked | 1.000 [1.000, 1.000] | 1.000 |
| init/visible | 1.000 [1.000, 1.001] | 1.000 |
| init/shuffled | 1.000 [1.000, 1.000] | 1.000 |

Cache consistency (p from the live fp32 h against p from the fp16-cached h; PR from top-256 F_h):

| store | rows | KL mean | KL max | top-1 agreement | PR rel. diff median | max |
|---|---|---|---|---|---|---|
| trained/uniform_masked | 2048 | 1.20e-07 | 9.02e-07 | 1.0000 | 1.13e-04 | 0.001 |
| trained/uniform_visible | 2094 | 3.58e-08 | 6.03e-07 | 1.0000 | 1.12e-04 | 0.002 |
| trained/types_masked | 2048 | 1.10e-07 | 7.53e-07 | 1.0000 | 1.09e-04 | 0.001 |
| trained/types_visible | 2573 | 3.33e-08 | 5.98e-07 | 1.0000 | 1.23e-04 | 9.75e-04 |
| trained/shuffled_visible | 2048 | 1.11e-07 | 9.81e-07 | 1.0000 | 1.12e-04 | 0.001 |
| init/uniform_masked | 2048 | 1.94e-07 | 1.43e-06 | 1.0000 | 9.12e-07 | 0.002 |
| init/uniform_visible | 2094 | 2.02e-07 | 1.57e-06 | 1.0000 | 1.01e-06 | 0.002 |
| init/types_masked | 2048 | 1.97e-07 | 1.45e-06 | 1.0000 | 9.12e-07 | 0.001 |
| init/types_visible | 2573 | 2.02e-07 | 1.50e-06 | 0.9996 | 9.65e-07 | 0.002 |
| init/shuffled_visible | 2048 | 1.86e-07 | 1.57e-06 | 0.9990 | 9.21e-07 | 0.002 |

Run: extract 4m12s, e1 50m45s, e2 2h18m49s, e2_pairs 37m48s, e2_shufpool 53m50s, e2_topk 4m01s; cache 0.550 GiB.

## jhu-clsp/ettin-enc-from-dec-17m

Final model: bidirectional attention, MNTP; pretrained as decoder (CLM). Conditions: `masked`, `visible` (primary `masked`). Variants: `trained`. H9 reference: none (not evaluated).

### H2 (E1, `uniform` set)

| control | variant/condition | space | median log ratio [95% CI] | median PR | median PR_control | n positions | excluded (invalid) |
|---|---|---|---|---|---|---|---|
| perm | trained/masked | F_h | 0.127 [0.124, 0.129] | 5.90 | 4.57 | 50000 | 0 |
| perm | trained/masked | F_g | 0.072 [0.070, 0.075] | 5.70 | 4.66 | 50000 | 0 |
| perm | trained/visible | F_h | 0.289 [0.286, 0.292] | 3.15 | 2.28 | 50000 | 0 |
| perm | trained/visible | F_g | 0.275 [0.271, 0.278] | 3.14 | 2.29 | 50000 | 0 |
| perm_freq | trained/masked | F_h | 0.099 [0.097, 0.101] | 5.90 | 4.70 | 50000 | 0 |
| perm_freq | trained/masked | F_g | 0.060 [0.058, 0.063] | 5.70 | 4.71 | 50000 | 0 |
| perm_freq | trained/visible | F_h | 0.276 [0.273, 0.279] | 3.15 | 2.30 | 50000 | 0 |
| perm_freq | trained/visible | F_g | 0.269 [0.266, 0.272] | 3.14 | 2.31 | 50000 | 0 |

Descriptive (D2), F_h:

| variant/condition | accuracy | NLL mean | median H(p) | PR/expH q25 / median / q75 | share PR <= exp H | rho(PR, exp H) | rho(PR, log freq) | rho(PR, word-initial) | median PR | median entropy rank | median r at 0.9 / 0.95 / 0.99 | median tr F_h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trained/masked | 0.516 | 2.516 | 2.119 | 0.263 / 0.591 / 1.495 | 0.665 | 0.876 | -0.452 | -0.028 | 5.90 | 16.73 | 31 / 58 / 132 | 10.2735 |
| trained/visible | 0.995 | 0.044 | 0.009 | 1.983 / 2.929 / 3.965 | 0.030 | -0.149 | 0.174 | 0.061 | 3.15 | 6.88 | 9 / 18 / 68 | 0.0371 |

PR against exp H(p), 10 quantile bins, F_h, trained/masked (medians per bin):

| bin | exp H range | n | PR | PR_perm | PR_perm_freq |
|---|---|---|---|---|---|
| 0 | 1.00-1.15 | 5000 | 3.39 | 2.57 | 2.62 |
| 1 | 1.15-1.52 | 5000 | 3.24 | 2.48 | 2.53 |
| 2 | 1.52-2.40 | 5000 | 2.98 | 2.40 | 2.45 |
| 3 | 2.40-4.20 | 5000 | 3.19 | 2.61 | 2.64 |
| 4 | 4.20-8.32 | 5000 | 4.39 | 3.63 | 3.71 |
| 5 | 8.32-17.66 | 5000 | 6.39 | 5.40 | 5.56 |
| 6 | 17.66-37.48 | 5000 | 9.42 | 8.29 | 8.59 |
| 7 | 37.48-77.66 | 5000 | 14.27 | 13.28 | 13.88 |
| 8 | 77.66-167.43 | 5000 | 21.89 | 21.74 | 22.69 |
| 9 | 167.43-3689.48 | 5000 | 36.24 | 38.60 | 40.61 |

### H3 (E2, `types` set)

| variant/condition | types | median r_S | phi [95% CI] | phi random | phi mismatched | phi perm | PCA rho Cov_S / Cov_all (ceiling) | eta Cov_S / Cov_all | median kappa |
|---|---|---|---|---|---|---|---|---|---|
| trained/masked | 651 | 152 | 1.120 [1.111, 1.130] | 1.000 [0.999, 1.000] | 1.014 [1.005, 1.020] | 1.005 [0.998, 1.012] | 0.920 / 0.939 | 0.59 / 0.52 | 1.9547 |
| trained/visible | 651 | 93 | 0.916 [0.892, 0.934] | 1.000 [0.999, 1.001] | 0.740 [0.729, 0.754] | 0.710 [0.701, 0.719] | 0.812 / 0.848 | 0.63 / 0.68 | 0.0265 |

Threshold sweep (median phi_S [95% CI] at 0.9 / 0.95 / 0.99), paired differences and the anisotropy rerun (top-3 principal directions of Cov_all removed):

| variant/condition | phi at 0.9 / 0.95 / 0.99 | phi - phi_mismatched | phi - phi_random | phi - phi_perm | aniso phi | aniso phi - mismatched |
|---|---|---|---|---|---|---|
| trained/masked | 1.160 [1.149, 1.172] / 1.120 [1.111, 1.130] / 1.069 [1.062, 1.076] | 0.110 [0.104, 0.118] | 0.119 [0.110, 0.128] | 0.108 [0.101, 0.116] | 1.079 [1.076, 1.085] | 0.101 [0.094, 0.107] |
| trained/visible | 0.953 [0.933, 0.967] / 0.916 [0.892, 0.934] / 0.892 [0.883, 0.899] | 0.155 [0.147, 0.164] | -0.079 [-0.103, -0.068] | 0.169 [0.157, 0.178] | 0.932 [0.921, 0.947] | 0.150 [0.141, 0.162] |

Split-half check (0.95), phi by token class, and partial Spearman of phi with the WordNet sense count (controlling for log frequency):

| variant/condition | phi out-of-sample | phi in-sample | in - out | word | continuation | other | partial rho phi ~ senses |
|---|---|---|---|---|---|---|---|
| trained/masked | 1.117 [1.110, 1.130] | 1.130 [1.123, 1.142] | 0.010 [0.009, 0.011] | 1.112 [1.103, 1.121] (n=556) | 1.223 [1.184, 1.245] (n=45) | 1.117 [1.088, 1.170] (n=50) | 0.150 [0.065, 0.235] (n=475) |
| trained/visible | 0.910 [0.892, 0.926] | 0.971 [0.943, 0.988] | 0.049 [0.046, 0.052] | 0.889 [0.873, 0.910] (n=556) | 1.054 [1.032, 1.086] (n=45) | 0.975 [0.934, 1.043] (n=50) | 0.062 [-0.023, 0.149] (n=475) |

Shuffled-context control: not run for this model (see Notes).

Read-offset and head-split check (first 512 `uniform` rows, HF logits):

| variant | condition | read offset | accuracy | wrong offset | accuracy at wrong offset | NLL at read offset | max abs logit diff split vs HF | head split ok | offset ok |
|---|---|---|---|---|---|---|---|---|---|
| trained | masked | -1 | 0.531 | 0 | 0.000 | 2.532 | 0.000 | yes | yes |
| trained | visible | -1 | 0.998 | 0 | 0.002 | 0.024 | 0.000 | yes | yes |

E1 positions and invalid Fishers (tr F = 0):

| variant/condition | positions | invalid F_h | invalid F_g | median H(p) | top-1 = studied token |
|---|---|---|---|---|---|
| trained/masked | 50000 | 0 | 0 | 2.119 | 0.516 |
| trained/visible | 50000 | 0 | 0 | 0.009 | 0.995 |

E2 types:

| variant/condition | types | positions | invalid | median of mean H(p) |
|---|---|---|---|---|
| trained/masked | 651 | 158403 | 0 | 2.988 |
| trained/visible | 651 | 158403 | 0 | 0.068 |

Random-subspace sanity check (expected about 1):

| variant/condition | median phi_random [95% CI] | ratio-of-means median |
|---|---|---|
| trained/masked | 1.000 [0.999, 1.000] | 1.000 |
| trained/visible | 1.000 [0.999, 1.001] | 1.000 |

Cache consistency (p from the live fp32 h against p from the fp16-cached h; PR from top-256 F_h):

| store | rows | KL mean | KL max | top-1 agreement | PR rel. diff median | max |
|---|---|---|---|---|---|---|
| trained/uniform_masked | 2048 | 1.08e-07 | 7.71e-07 | 0.9990 | 1.09e-04 | 0.001 |
| trained/uniform_visible | 2094 | 3.74e-08 | 4.65e-07 | 1.0000 | 1.02e-04 | 0.001 |
| trained/types_masked | 2048 | 1.06e-07 | 7.32e-07 | 1.0000 | 1.01e-04 | 0.001 |
| trained/types_visible | 2573 | 3.65e-08 | 3.49e-07 | 1.0000 | 9.71e-05 | 7.17e-04 |

Run: extract 1m28s, e1 25m47s, e2 46m13s, e2_pairs 36m33s, e2_topk 1m57s; cache 0.199 GiB.

## jhu-clsp/ettin-dec-from-enc-17m

Final model: causal attention, CLM; pretrained as encoder (MLM). Conditions: `next` (primary `next`). Variants: `trained`. H9 reference: init of ettin-decoder (identical config, seed, read offset, inputs).

### H2 (E1, `uniform` set)

| control | variant/condition | space | median log ratio [95% CI] | median PR | median PR_control | n positions | excluded (invalid) |
|---|---|---|---|---|---|---|---|
| perm | trained/next | F_h | 0.137 [0.133, 0.140] | 18.04 | 14.50 | 50000 | 0 |
| perm | trained/next | F_g | 0.088 [0.083, 0.093] | 19.78 | 16.15 | 50000 | 0 |
| perm_freq | trained/next | F_h | 0.083 [0.079, 0.087] | 18.04 | 15.48 | 50000 | 0 |
| perm_freq | trained/next | F_g | 0.062 [0.057, 0.067] | 19.78 | 16.77 | 50000 | 0 |

Descriptive (D2), F_h:

| variant/condition | accuracy | NLL mean | median H(p) | PR/expH q25 / median / q75 | share PR <= exp H | rho(PR, exp H) | rho(PR, log freq) | rho(PR, word-initial) | median PR | median entropy rank | median r at 0.9 / 0.95 / 0.99 | median tr F_h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trained/next | 0.266 | 4.506 | 4.591 | 0.093 / 0.182 / 0.394 | 0.935 | 0.932 | -0.318 | 0.115 | 18.04 | 51.51 | 83 / 121 / 194 | 4.6397 |

PR against exp H(p), 10 quantile bins, F_h, trained/next (medians per bin):

| bin | exp H range | n | PR | PR_perm | PR_perm_freq |
|---|---|---|---|---|---|
| 0 | 1.00-6.90 | 5000 | 3.80 | 3.12 | 3.20 |
| 1 | 6.90-17.69 | 5000 | 6.26 | 5.06 | 5.23 |
| 2 | 17.69-33.23 | 5000 | 9.65 | 7.34 | 7.75 |
| 3 | 33.23-58.63 | 5000 | 12.83 | 10.12 | 10.61 |
| 4 | 58.63-98.61 | 5000 | 16.37 | 13.16 | 14.09 |
| 5 | 98.61-160.57 | 5000 | 21.05 | 17.16 | 18.35 |
| 6 | 160.57-257.38 | 5000 | 26.61 | 22.47 | 24.36 |
| 7 | 257.38-427.18 | 5000 | 32.99 | 29.42 | 32.23 |
| 8 | 427.18-799.87 | 5000 | 41.62 | 39.80 | 42.91 |
| 9 | 799.87-5602.45 | 5000 | 55.19 | 54.78 | 58.70 |

### H3 (E2, `types` set)

| variant/condition | types | median r_S | phi [95% CI] | phi random | phi mismatched | phi perm | PCA rho Cov_S / Cov_all (ceiling) | eta Cov_S / Cov_all | median kappa |
|---|---|---|---|---|---|---|---|---|---|
| trained/next | 651 | 171 | 1.008 [1.001, 1.015] | 1.000 [1.000, 1.000] | 0.977 [0.969, 0.983] | 0.972 [0.966, 0.978] | 0.965 / 0.969 | 0.49 / 0.49 | 1.8245 |

Threshold sweep (median phi_S [95% CI] at 0.9 / 0.95 / 0.99), paired differences and the anisotropy rerun (top-3 principal directions of Cov_all removed):

| variant/condition | phi at 0.9 / 0.95 / 0.99 | phi - phi_mismatched | phi - phi_random | phi - phi_perm | aniso phi | aniso phi - mismatched |
|---|---|---|---|---|---|---|
| trained/next | 1.011 [1.005, 1.020] / 1.008 [1.001, 1.015] / 1.004 [0.998, 1.012] | 0.030 [0.028, 0.032] | 0.008 [0.001, 0.014] | 0.041 [0.038, 0.045] | 1.004 [1.001, 1.006] | 0.029 [0.026, 0.031] |

Split-half check (0.95), phi by token class, and partial Spearman of phi with the WordNet sense count (controlling for log frequency):

| variant/condition | phi out-of-sample | phi in-sample | in - out | word | continuation | other | partial rho phi ~ senses |
|---|---|---|---|---|---|---|---|
| trained/next | 1.006 [0.999, 1.014] | 1.012 [1.005, 1.017] | 0.004 [0.004, 0.005] | 1.017 [1.010, 1.023] (n=556) | 0.908 [0.887, 0.920] (n=45) | 0.994 [0.973, 1.004] (n=50) | -0.142 [-0.236, -0.048] (n=475) |

Shuffled-context control: not run for this model (see Notes).

Read-offset and head-split check (first 512 `uniform` rows, HF logits):

| variant | condition | read offset | accuracy | wrong offset | accuracy at wrong offset | NLL at read offset | max abs logit diff split vs HF | head split ok | offset ok |
|---|---|---|---|---|---|---|---|---|---|
| trained | next | -1 | 0.289 | 0 | 0.000 | 4.482 | 0.000 | yes | yes |

E1 positions and invalid Fishers (tr F = 0):

| variant/condition | positions | invalid F_h | invalid F_g | median H(p) | top-1 = studied token |
|---|---|---|---|---|---|
| trained/next | 50000 | 0 | 0 | 4.591 | 0.266 |

E2 types:

| variant/condition | types | positions | invalid | median of mean H(p) |
|---|---|---|---|---|
| trained/next | 651 | 158403 | 0 | 4.905 |

Random-subspace sanity check (expected about 1):

| variant/condition | median phi_random [95% CI] | ratio-of-means median |
|---|---|---|
| trained/next | 1.000 [1.000, 1.000] | 1.000 |

Cache consistency (p from the live fp32 h against p from the fp16-cached h; PR from top-256 F_h):

| store | rows | KL mean | KL max | top-1 agreement | PR rel. diff median | max |
|---|---|---|---|---|---|---|
| trained/uniform_next | 2094 | 1.29e-07 | 8.10e-07 | 1.0000 | 1.18e-04 | 0.002 |
| trained/types_next | 2573 | 1.26e-07 | 8.34e-07 | 1.0000 | 1.10e-04 | 0.003 |

Run: extract 24s, e1 12m44s, e2 24m19s, e2_pairs 10m32s, e2_topk 17m27s; cache 0.100 GiB.

## jhu-clsp/ettin-decoder-17m

Final model: causal attention, CLM; pretrained as decoder (CLM). Conditions: `next` (primary `next`). Variants: `trained`, `init`. H9 reference: own init (ettin-decoder).

### H2 (E1, `uniform` set)

| control | variant/condition | space | median log ratio [95% CI] | median PR | median PR_control | n positions | excluded (invalid) |
|---|---|---|---|---|---|---|---|
| perm | trained/next | F_h | 0.163 [0.159, 0.166] | 18.64 | 14.08 | 50000 | 0 |
| perm | trained/next | F_g | 0.037 [0.033, 0.041] | 17.72 | 15.31 | 50000 | 0 |
| perm | init/next | F_h | 1.37e-05 [1.10e-05, 1.67e-05] | 123.53 | 123.53 | 50000 | 0 |
| perm | init/next | F_g | -1.61e-06 [-1.79e-06, -1.31e-06] | 254.61 | 254.61 | 50000 | 0 |
| perm_freq | trained/next | F_h | 0.116 [0.112, 0.119] | 18.64 | 14.97 | 50000 | 0 |
| perm_freq | trained/next | F_g | 0.014 [0.011, 0.018] | 17.72 | 15.81 | 50000 | 0 |
| perm_freq | init/next | F_h | 1.25e-05 [1.00e-05, 1.51e-05] | 123.53 | 123.53 | 50000 | 0 |
| perm_freq | init/next | F_g | -1.43e-06 [-1.67e-06, -1.19e-06] | 254.61 | 254.61 | 50000 | 0 |

Descriptive (D2), F_h:

| variant/condition | accuracy | NLL mean | median H(p) | PR/expH q25 / median / q75 | share PR <= exp H | rho(PR, exp H) | rho(PR, log freq) | rho(PR, word-initial) | median PR | median entropy rank | median r at 0.9 / 0.95 / 0.99 | median tr F_h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| trained/next | 0.276 | 4.399 | 4.474 | 0.109 / 0.208 / 0.454 | 0.924 | 0.933 | -0.293 | 0.150 | 18.64 | 52.90 | 83 / 118 / 185 | 15.5645 |
| init/next | 0.000 | 10.868 | 10.788 | 0.003 / 0.003 / 0.003 | 1.000 | 0.036 | -0.039 | 0.023 | 123.53 | 151.09 | 128 / 153 / 195 | 0.0782 |

PR against exp H(p), 10 quantile bins, F_h, trained/next (medians per bin):

| bin | exp H range | n | PR | PR_perm | PR_perm_freq |
|---|---|---|---|---|---|
| 0 | 1.00-5.88 | 5000 | 3.60 | 2.97 | 3.01 |
| 1 | 5.88-15.28 | 5000 | 6.27 | 4.70 | 4.86 |
| 2 | 15.28-28.96 | 5000 | 9.49 | 6.93 | 7.24 |
| 3 | 28.96-52.21 | 5000 | 12.85 | 9.54 | 10.10 |
| 4 | 52.21-87.73 | 5000 | 16.72 | 12.64 | 13.54 |
| 5 | 87.73-145.63 | 5000 | 21.83 | 16.85 | 17.88 |
| 6 | 145.63-235.26 | 5000 | 28.04 | 22.52 | 24.13 |
| 7 | 235.26-391.16 | 5000 | 36.18 | 30.52 | 32.91 |
| 8 | 391.16-741.59 | 5000 | 45.53 | 41.91 | 44.62 |
| 9 | 741.59-5949.69 | 5000 | 60.81 | 62.61 | 65.35 |

PR against exp H(p), 10 quantile bins, F_h, init/next (medians per bin):

| bin | exp H range | n | PR | PR_perm | PR_perm_freq |
|---|---|---|---|---|---|
| 0 | 48376.06-48408.00 | 4913 | 123.70 | 123.64 | 123.64 |
| 1 | 48408.00-48414.88 | 5083 | 123.44 | 123.44 | 123.44 |
| 2 | 48414.88-48419.68 | 4982 | 123.43 | 123.43 | 123.43 |
| 3 | 48419.68-48422.59 | 5016 | 123.49 | 123.49 | 123.49 |
| 4 | 48422.59-48426.14 | 4907 | 123.56 | 123.56 | 123.56 |
| 5 | 48426.14-48428.50 | 5015 | 123.75 | 123.76 | 123.76 |
| 6 | 48428.50-48430.99 | 4925 | 123.29 | 123.29 | 123.29 |
| 7 | 48430.99-48434.78 | 5130 | 123.49 | 123.48 | 123.49 |
| 8 | 48434.78-48441.25 | 5015 | 123.55 | 123.55 | 123.55 |
| 9 | 48441.25-48477.48 | 5014 | 123.60 | 123.60 | 123.60 |

### H3 (E2, `types` set)

| variant/condition | types | median r_S | phi [95% CI] | phi random | phi mismatched | phi perm | PCA rho Cov_S / Cov_all (ceiling) | eta Cov_S / Cov_all | median kappa |
|---|---|---|---|---|---|---|---|---|---|
| trained/next | 651 | 168 | 1.061 [1.050, 1.072] | 1.000 [1.000, 1.001] | 1.012 [1.003, 1.022] | 1.020 [1.010, 1.033] | 0.973 / 0.978 | 0.44 / 0.41 | 1.7907 |
| init/next | 651 | 156 | 0.995 [0.994, 0.996] | 1.000 [1.000, 1.000] | 1.001 [1.000, 1.002] | 0.995 [0.994, 0.996] | 0.846 / 0.807 | 1.00 / 1.00 | 0.0364 |

Threshold sweep (median phi_S [95% CI] at 0.9 / 0.95 / 0.99), paired differences and the anisotropy rerun (top-3 principal directions of Cov_all removed):

| variant/condition | phi at 0.9 / 0.95 / 0.99 | phi - phi_mismatched | phi - phi_random | phi - phi_perm | aniso phi | aniso phi - mismatched |
|---|---|---|---|---|---|---|
| trained/next | 1.065 [1.056, 1.075] / 1.061 [1.050, 1.072] / 1.058 [1.052, 1.066] | 0.037 [0.032, 0.041] | 0.060 [0.051, 0.071] | 0.033 [0.027, 0.036] | 1.024 [1.020, 1.028] | 0.035 [0.031, 0.038] |
| init/next | 0.989 [0.988, 0.990] / 0.995 [0.994, 0.996] / 1.000 [1.000, 1.001] | -0.004 [-0.004, -0.004] | -0.005 [-0.006, -0.004] | 3.65e-06 [-1.05e-06, 8.06e-06] | 0.997 [0.996, 0.998] | -0.003 [-0.003, -0.003] |

Split-half check (0.95), phi by token class, and partial Spearman of phi with the WordNet sense count (controlling for log frequency):

| variant/condition | phi out-of-sample | phi in-sample | in - out | word | continuation | other | partial rho phi ~ senses |
|---|---|---|---|---|---|---|---|
| trained/next | 1.059 [1.048, 1.069] | 1.063 [1.054, 1.075] | 0.005 [0.005, 0.006] | 1.051 [1.044, 1.061] (n=556) | 1.123 [1.110, 1.149] (n=45) | 1.108 [1.041, 1.157] (n=50) | 0.048 [-0.042, 0.134] (n=475) |
| init/next | 0.996 [0.995, 0.997] | 0.995 [0.994, 0.996] | -0.001 [-0.001, -0.001] | 0.996 [0.994, 0.997] (n=556) | 0.989 [0.987, 0.991] (n=45) | 0.997 [0.995, 0.999] (n=50) | 0.101 [0.019, 0.185] (n=475) |

Shuffled-context control: not run for this model (see Notes).

Read-offset and head-split check (first 512 `uniform` rows, HF logits):

| variant | condition | read offset | accuracy | wrong offset | accuracy at wrong offset | NLL at read offset | max abs logit diff split vs HF | head split ok | offset ok |
|---|---|---|---|---|---|---|---|---|---|
| trained | next | -1 | 0.295 | 0 | 0.000 | 4.371 | 0.000 | yes | yes |
| init | next | -1 | 0.000 | 0 | 0.000 | 10.856 | 0.000 | yes | not required |

E1 positions and invalid Fishers (tr F = 0):

| variant/condition | positions | invalid F_h | invalid F_g | median H(p) | top-1 = studied token |
|---|---|---|---|---|---|
| trained/next | 50000 | 0 | 0 | 4.474 | 0.276 |
| init/next | 50000 | 0 | 0 | 10.788 | 0.000 |

E2 types:

| variant/condition | types | positions | invalid | median of mean H(p) |
|---|---|---|---|---|
| trained/next | 651 | 158403 | 0 | 4.800 |
| init/next | 651 | 158403 | 0 | 10.788 |

Random-subspace sanity check (expected about 1):

| variant/condition | median phi_random [95% CI] | ratio-of-means median |
|---|---|---|
| trained/next | 1.000 [1.000, 1.001] | 1.000 |
| init/next | 1.000 [1.000, 1.000] | 1.000 |

Cache consistency (p from the live fp32 h against p from the fp16-cached h; PR from top-256 F_h):

| store | rows | KL mean | KL max | top-1 agreement | PR rel. diff median | max |
|---|---|---|---|---|---|---|
| trained/uniform_next | 2094 | 1.49e-07 | 1.28e-06 | 1.0000 | 1.33e-04 | 0.003 |
| trained/types_next | 2573 | 1.33e-07 | 1.06e-06 | 1.0000 | 1.12e-04 | 0.001 |
| init/uniform_next | 2094 | 1.84e-07 | 1.47e-06 | 1.0000 | 9.21e-07 | 0.002 |
| init/types_next | 2573 | 1.99e-07 | 1.38e-06 | 1.0000 | 1.01e-06 | 0.002 |

Run: extract 47s, e1 25m31s, e2 49m58s, e2_pairs 20m28s, e2_topk 1m51s; cache 0.199 GiB.

## Wall time

Per stage and condition-run, parsed from the run logs (`runs/rg/ettin17m.out`, `runs/rg/followup/e2_pairs.out`, `runs/rg/followup/e2_topk.out`, `runs/rg/followup/m1_recheck.out`, `runs/rg/followup/shuffle_diag.out`, `runs/rg/followup/tables.out`). ms/position: extraction per stored row, E1 per `uniform` position, E2 (and its reruns e2_topk, e2_shufpool, m1_recheck) per `types` position of the model's own position sets, e2_pairs per sampled position (64 per type). The follow-up jobs partly ran two at a time on the same machine, so their wall times are upper bounds. The Ettin e2_shufpool `visible` run was stopped at 300/651 types (memory) and resumed; its row covers the resumed 351 types only, so its ms/position is understated by about half.

| model | stage | run | wall time | ms/position |
|---|---|---|---|---|
| jhu-clsp/ettin-encoder-17m | extract | trained/uniform_masked | 13s | 0.26 |
| jhu-clsp/ettin-encoder-17m | extract | trained/uniform_visible | 8s | 0.15 |
| jhu-clsp/ettin-encoder-17m | extract | trained/types_masked | 39s | 0.25 |
| jhu-clsp/ettin-encoder-17m | extract | trained/types_visible | 11s | 0.07 |
| jhu-clsp/ettin-encoder-17m | extract | trained/shuffled_visible | 40s | 0.26 |
| jhu-clsp/ettin-encoder-17m | extract | init/uniform_masked | 16s | 0.32 |
| jhu-clsp/ettin-encoder-17m | extract | init/uniform_visible | 9s | 0.18 |
| jhu-clsp/ettin-encoder-17m | extract | init/types_masked | 47s | 0.29 |
| jhu-clsp/ettin-encoder-17m | extract | init/types_visible | 13s | 0.08 |
| jhu-clsp/ettin-encoder-17m | extract | init/shuffled_visible | 41s | 0.26 |
| jhu-clsp/ettin-enc-from-dec-17m | extract | trained/uniform_masked | 16s | 0.31 |
| jhu-clsp/ettin-enc-from-dec-17m | extract | trained/uniform_visible | 9s | 0.18 |
| jhu-clsp/ettin-enc-from-dec-17m | extract | trained/types_masked | 46s | 0.29 |
| jhu-clsp/ettin-enc-from-dec-17m | extract | trained/types_visible | 12s | 0.08 |
| jhu-clsp/ettin-dec-from-enc-17m | extract | trained/uniform_next | 9s | 0.17 |
| jhu-clsp/ettin-dec-from-enc-17m | extract | trained/types_next | 12s | 0.08 |
| jhu-clsp/ettin-decoder-17m | extract | trained/uniform_next | 9s | 0.17 |
| jhu-clsp/ettin-decoder-17m | extract | trained/types_next | 12s | 0.08 |
| jhu-clsp/ettin-decoder-17m | extract | init/uniform_next | 9s | 0.17 |
| jhu-clsp/ettin-decoder-17m | extract | init/types_next | 12s | 0.08 |
| jhu-clsp/ettin-encoder-17m | e1 | trained/masked | 12m25s | 14.90 |
| jhu-clsp/ettin-encoder-17m | e1 | trained/visible | 12m37s | 15.14 |
| jhu-clsp/ettin-encoder-17m | e1 | init/masked | 12m42s | 15.24 |
| jhu-clsp/ettin-encoder-17m | e1 | init/visible | 12m48s | 15.37 |
| jhu-clsp/ettin-enc-from-dec-17m | e1 | trained/masked | 12m45s | 15.31 |
| jhu-clsp/ettin-enc-from-dec-17m | e1 | trained/visible | 12m56s | 15.52 |
| jhu-clsp/ettin-dec-from-enc-17m | e1 | trained/next | 12m41s | 15.22 |
| jhu-clsp/ettin-decoder-17m | e1 | trained/next | 12m42s | 15.24 |
| jhu-clsp/ettin-decoder-17m | e1 | init/next | 12m42s | 15.23 |
| jhu-clsp/ettin-encoder-17m | e2 | trained/masked | 23m02s | 8.73 |
| jhu-clsp/ettin-encoder-17m | e2 | trained/visible | 23m04s | 8.74 |
| jhu-clsp/ettin-encoder-17m | e2 | trained/shuffled | 23m08s | 8.76 |
| jhu-clsp/ettin-encoder-17m | e2 | init/masked | 23m06s | 8.75 |
| jhu-clsp/ettin-encoder-17m | e2 | init/visible | 23m10s | 8.77 |
| jhu-clsp/ettin-encoder-17m | e2 | init/shuffled | 23m06s | 8.75 |
| jhu-clsp/ettin-enc-from-dec-17m | e2 | trained/masked | 23m02s | 8.72 |
| jhu-clsp/ettin-enc-from-dec-17m | e2 | trained/visible | 23m08s | 8.77 |
| jhu-clsp/ettin-dec-from-enc-17m | e2 | trained/next | 24m18s | 9.20 |
| jhu-clsp/ettin-decoder-17m | e2 | trained/next | 24m47s | 9.39 |
| jhu-clsp/ettin-decoder-17m | e2 | init/next | 25m06s | 9.51 |
| jhu-clsp/ettin-encoder-17m | e2_pairs | trained/masked | 11m41s | 16.82 |
| jhu-clsp/ettin-encoder-17m | e2_pairs | trained/visible | 9m59s | 14.37 |
| jhu-clsp/ettin-encoder-17m | e2_pairs | init/masked | 15m54s | 22.89 |
| jhu-clsp/ettin-enc-from-dec-17m | e2_pairs | trained/masked | 23m39s | 34.06 |
| jhu-clsp/ettin-enc-from-dec-17m | e2_pairs | trained/visible | 12m51s | 18.50 |
| jhu-clsp/ettin-dec-from-enc-17m | e2_pairs | trained/next | 10m30s | 15.11 |
| jhu-clsp/ettin-decoder-17m | e2_pairs | trained/next | 10m47s | 15.53 |
| jhu-clsp/ettin-decoder-17m | e2_pairs | init/next | 9m37s | 13.84 |
| bert-base-uncased | e2_pairs | trained/masked | 7m05s | 9.63 |
| bert-base-uncased | e2_pairs | trained/visible | 5m48s | 7.88 |
| jhu-clsp/ettin-encoder-17m | e2_topk | trained/masked | 2m05s | 0.79 |
| jhu-clsp/ettin-encoder-17m | e2_topk | trained/visible | 1m49s | 0.69 |
| jhu-clsp/ettin-enc-from-dec-17m | e2_topk | trained/masked | 1m56s | 0.73 |
| jhu-clsp/ettin-dec-from-enc-17m | e2_topk | trained/next | 17m25s | 6.60 |
| jhu-clsp/ettin-decoder-17m | e2_topk | trained/next | 1m50s | 0.69 |
| bert-base-uncased | e2 | trained/masked | 8m50s | 3.16 |
| bert-base-uncased | e2 | trained/visible | 15m11s | 5.43 |
| bert-base-uncased | e2 | trained/shuffled | 19m45s | 7.06 |
| jhu-clsp/ettin-encoder-17m | e2_shufpool | trained/visible | 19m00s | 7.20 |
| jhu-clsp/ettin-encoder-17m | e2_shufpool | trained/shuffled | 34m41s | 13.14 |
| bert-base-uncased | e2_shufpool | trained/visible | 8m20s | 2.98 |
| bert-base-uncased | e2_shufpool | trained/shuffled | 9m06s | 3.25 |

## Notes

- Read offsets are set per model (`readout_geometry.models.READ_OFFSETS`), not inferred; the extraction stage checks for each trained model that the primary condition is far more accurate at the configured offset than at the other one, and that the split head reproduces the HF logits (tables in the model sections).
- Shuffled-context control (E2): defined for a visible token read at its own position, so it is run for the encoder only. For the causal models the state at i - 1 does not depend on token i at all, so inserting the token into a random sentence would only relabel random states. For enc-from-dec the visible state at i - 1 does see token i (bidirectional attention), so an analogue (insert the token at a random host position j and read at j - 1) can be defined, but it changes the token at the read position as well; it is not run here.
- enc-from-dec `visible`: with the input intact the state at i - 1 sees token i through bidirectional attention and predicts it almost always (a copy task), which is the analogue of the encoder's `visible` condition (the encoder copies the token at its own position). `masked` is primary for both.
- H9 for enc-from-dec is not evaluated: its random-init model has the same weights as the encoder's init, but it is read at i - 1 under the mask, which the encoder's init (read at i) does not cover. dec-from-enc uses the decoder's init, which is the identical computation (same config hence same random weights at seed 0, same read offset, same condition and positions).
- Exact Fisher: F_g = W^T (diag(p) - p p^T) W over the full vocabulary (256 most probable tokens as a centred factor, the rest with one GEMM, p renormalised in fp32); permuted-codebook controls permute the probabilities of all non-special ids (uniformly or within log-frequency deciles). The top-K sweep uses the M1 top-K code.
- Token classes for the BPE vocabulary: alphabetic tokens with the `Ġ` marker are words; unmarked alphabetic tokens are words if at least half of their corpus occurrences start a word (`word_ids()`), else continuations.
- Corpus: 50000 sentences, 1248946 non-special tokens, 1198946 at i >= 2. `uniform`: 50000 positions in 30617 sentences. `types`: 651 types (word 556, other 50, continuation 45), 158403 positions; 166 types had fewer than 250 occurrences.
