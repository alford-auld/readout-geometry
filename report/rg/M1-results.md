# Readout geometry, milestone M1: results

Generated 2026-12-06 12:58:57 from the JSON outputs in `runs/rg/m1` by `readout_geometry/experiments/report.py`. Model `bert-base-uncased` (`trained`) and the same architecture with random weights, seed 0 (`init`). Fisher in hidden space (F_h) unless stated; top-K truncation K = 256; visible-subspace threshold 0.95. Bootstrap: 2000 replicates, percentile 95% intervals. Conditions: `masked` (studied position replaced by [MASK], primary) and `visible` (input intact).

## Verdicts

Each verdict is computed: `fails` if the 95% CI criterion of the spec is not met; `fails H9 check` if it is met but the `init` model shows an effect of the same sign and at least half the size; `fails sensitivity sweep` if the point estimate changes side within the K sweep (H2) or the 0.9 / 0.99 threshold sweep (H3, H4), as spec section 7 requires; else `holds`. Holm-adjusted bootstrap p-values are over the five rows below (the M1 part of the confirmatory table).

| hypothesis | condition / variant | statistic | trained estimate [95% CI] | init estimate [95% CI] | verdict | Holm p (two-sided) |
|---|---|---|---|---|---|---|
| H2 (perm) | masked, trained, F_h | median log(PR/PR_perm) | 0.086 [0.084, 0.088] | -0.002 [-0.002, -0.002] | fails | 0.005 |
| H2 (perm_freq) | masked, trained, F_h | median log(PR/PR_perm_freq) | 0.073 [0.070, 0.075] | -0.002 [-0.002, -0.002] | fails | 0.005 |
| H3 | masked, trained, threshold 0.95 | median phi_S over types | 1.141 [1.135, 1.147] | 1.001 [1.000, 1.001] | fails | 0.005 |
| H4 | masked, trained, single-subword pairs | AUC of vis_frac | 0.425 [0.404, 0.444] | 0.536 [0.519, 0.552] | fails | 0.005 |
| H4 (visible) | visible, trained, all pairs | AUC of vis_frac | 0.501 [0.480, 0.519] | 0.520 [0.502, 0.538] | fails | not in family |
| H4b | masked, trained, single-subword pairs | validation AUC(cos+vis) - AUC(cos) | 0.003 [-0.013, 0.017] | 0.013 [-0.027, 0.053] | fails | 0.769 |

## H2: clustering of the alternatives (E1, `uniform` set)

Statistic: median over positions of log(PR / PR_control), positions with a valid Fisher only, CI by cluster bootstrap over sentences. Negative = the trained alternatives are more clustered than the same p on random tokens. `perm`: uniform random codebook (specials excluded); `perm_freq`: random tokens from the same log-frequency decile.

| control | variant/condition | space | median log ratio [95% CI] | median PR | median PR_control | n positions | excluded (invalid) |
|---|---|---|---|---|---|---|---|
| perm | trained/masked | F_h | 0.086 [0.084, 0.088] | 3.48 | 2.93 | 50000 | 0 |
| perm | trained/masked | F_g | 0.081 [0.078, 0.083] | 3.52 | 2.94 | 50000 | 0 |
| perm | init/masked | F_h | -0.002 [-0.002, -0.002] | 125.67 | 126.01 | 50000 | 0 |
| perm | init/masked | F_g | -2.43e-04 [-2.80e-04, -1.99e-04] | 185.54 | 185.61 | 50000 | 0 |
| perm | trained/visible | F_h | 0.166 [0.163, 0.169] | 2.94 | 2.26 | 50000 | 0 |
| perm | trained/visible | F_g | 0.147 [0.144, 0.150] | 2.84 | 2.27 | 50000 | 0 |
| perm | init/visible | F_h | -0.001 [-0.001, -9.66e-04] | 125.51 | 125.63 | 50000 | 0 |
| perm | init/visible | F_g | -7.68e-04 [-8.05e-04, -7.31e-04] | 185.47 | 185.61 | 50000 | 0 |
| perm_freq | trained/masked | F_h | 0.073 [0.070, 0.075] | 3.48 | 2.98 | 50000 | 0 |
| perm_freq | trained/masked | F_g | 0.061 [0.059, 0.063] | 3.52 | 3.00 | 50000 | 0 |
| perm_freq | init/masked | F_h | -0.002 [-0.002, -0.002] | 125.67 | 126.02 | 50000 | 0 |
| perm_freq | init/masked | F_g | -2.23e-04 [-2.61e-04, -1.84e-04] | 185.54 | 185.61 | 50000 | 0 |
| perm_freq | trained/visible | F_h | 0.164 [0.161, 0.166] | 2.94 | 2.30 | 50000 | 0 |
| perm_freq | trained/visible | F_g | 0.142 [0.139, 0.145] | 2.84 | 2.31 | 50000 | 0 |
| perm_freq | init/visible | F_h | -0.001 [-0.001, -9.66e-04] | 125.51 | 125.63 | 50000 | 0 |
| perm_freq | init/visible | F_g | -7.88e-04 [-8.28e-04, -7.47e-04] | 185.47 | 185.62 | 50000 | 0 |

K sweep (F_h, fixed subsample; median log ratio [95% CI], dropped mass median):

| variant/condition | K | n | log(PR/PR_perm) | log(PR/PR_perm_freq) | dropped median | dropped mean |
|---|---|---|---|---|---|---|
| trained/masked | 64 | 5000 | 0.079 [0.071, 0.087] | 0.063 [0.057, 0.069] | 0.0045 | 0.0556 |
| trained/masked | 256 | 5000 | 0.093 [0.085, 0.099] | 0.074 [0.068, 0.082] | 0.0021 | 0.0269 |
| trained/masked | 1024 | 5000 | 0.099 [0.091, 0.106] | 0.082 [0.074, 0.090] | 0.0010 | 0.0113 |
| trained/visible | 64 | 5000 | 0.149 [0.140, 0.158] | 0.145 [0.136, 0.154] | 0.0001 | 0.0188 |
| trained/visible | 256 | 5000 | 0.166 [0.157, 0.175] | 0.161 [0.152, 0.169] | 3.825e-05 | 0.0116 |
| trained/visible | 1024 | 5000 | 0.175 [0.165, 0.186] | 0.171 [0.161, 0.178] | 1.171e-05 | 0.0068 |
| init/masked | 64 | 5000 | -0.005 [-0.005, -0.004] | -0.005 [-0.005, -0.005] | 0.9894 | 0.9894 |
| init/masked | 256 | 5000 | -0.003 [-0.003, -0.002] | -0.003 [-0.003, -0.002] | 0.9667 | 0.9667 |
| init/masked | 1024 | 5000 | -4.90e-04 [-6.53e-04, -3.27e-04] | -5.17e-04 [-6.75e-04, -3.57e-04] | 0.8988 | 0.8988 |
| init/visible | 64 | 5000 | -0.002 [-0.003, -0.002] | -0.002 [-0.002, -0.002] | 0.9894 | 0.9894 |
| init/visible | 256 | 5000 | -9.86e-04 [-0.001, -7.10e-04] | -9.86e-04 [-0.001, -7.05e-04] | 0.9667 | 0.9667 |
| init/visible | 1024 | 5000 | 2.74e-04 [1.34e-04, 4.26e-04] | 1.30e-04 [1.39e-05, 3.01e-04] | 0.8987 | 0.8987 |

Descriptive (D2): PR / exp H(p) (quartiles), Spearman correlations of PR with exp H(p), log frequency of the original token and the word-initial flag; F_h.

| variant/condition | PR/expH q25 / median / q75 | share PR <= exp H | rho(PR, exp H) | rho(PR, log freq) | rho(PR, word-initial) | median PR | median entropy rank | median r at 0.9 / 0.95 / 0.99 |
|---|---|---|---|---|---|---|---|---|
| trained/masked | 0.405 / 0.856 / 1.889 | 0.560 | 0.720 | -0.437 | 0.058 | 3.48 | 8.35 | 12 / 28 / 98 |
| trained/visible | 1.261 / 2.160 / 3.233 | 0.167 | 0.166 | -0.113 | -0.125 | 2.94 | 6.40 | 8 / 18 / 78 |
| init/masked | 0.005 / 0.005 / 0.005 | 1.000 | 0.002 | -0.010 | 0.017 | 125.67 | 161.47 | 142 / 174 / 224 |
| init/visible | 0.005 / 0.005 / 0.005 | 1.000 | 0.134 | 0.010 | 0.032 | 125.51 | 161.31 | 142 / 174 / 224 |

PR against exp H(p), 10 quantile bins, F_h, trained/masked (medians per bin):

| bin | exp H range | n | PR | PR_perm | PR_perm_freq |
|---|---|---|---|---|---|
| 0 | 1.00-1.01 | 5000 | 2.92 | 2.41 | 2.48 |
| 1 | 1.01-1.06 | 5000 | 2.39 | 2.01 | 2.05 |
| 2 | 1.06-1.20 | 5000 | 2.14 | 1.81 | 1.84 |
| 3 | 1.20-1.61 | 5000 | 2.17 | 1.87 | 1.89 |
| 4 | 1.61-2.48 | 5000 | 2.05 | 1.81 | 1.83 |
| 5 | 2.48-4.46 | 5000 | 2.70 | 2.38 | 2.44 |
| 6 | 4.46-9.77 | 5000 | 4.03 | 3.62 | 3.71 |
| 7 | 9.77-24.94 | 5000 | 6.33 | 5.82 | 5.97 |
| 8 | 24.94-72.14 | 5000 | 10.65 | 10.30 | 10.56 |
| 9 | 72.14-8452.45 | 5000 | 21.15 | 21.77 | 22.29 |

PR against exp H(p), 10 quantile bins, F_h, init/masked (medians per bin):

| bin | exp H range | n | PR | PR_perm | PR_perm_freq |
|---|---|---|---|---|---|
| 0 | 26079.51-26122.18 | 4990 | 125.63 | 125.97 | 125.98 |
| 1 | 26122.18-26134.90 | 5010 | 125.74 | 126.18 | 126.16 |
| 2 | 26134.90-26143.26 | 4995 | 125.67 | 126.03 | 126.07 |
| 3 | 26143.26-26149.89 | 5001 | 125.76 | 125.96 | 125.96 |
| 4 | 26149.89-26155.78 | 4982 | 125.75 | 125.99 | 126.00 |
| 5 | 26155.78-26161.44 | 5017 | 125.68 | 126.04 | 126.02 |
| 6 | 26161.44-26167.13 | 4999 | 125.54 | 125.98 | 125.98 |
| 7 | 26167.13-26173.89 | 5002 | 125.47 | 125.87 | 125.87 |
| 8 | 26173.89-26188.08 | 4998 | 125.52 | 125.90 | 125.89 |
| 9 | 26188.08-26240.58 | 5006 | 126.00 | 126.15 | 126.19 |

## H3: contextual visibility ratio phi_S (E2, `types` set)

phi_S = rho(Ū_S; Cov_S) / rho(Ū_S; Cov_all), Ū_S the visible subspace (0.95) of the type's mean F_h. Medians over types, CI by bootstrap over types. `shuffled` = shuffled-context control (visible input, own Fisher and Cov; Cov_all from the visible `uniform` set).

| variant/condition | types | median r_S | phi [95% CI] | phi random | phi mismatched | phi perm | PCA rho Cov_S / Cov_all (ceiling) | eta Cov_S / Cov_all | median kappa |
|---|---|---|---|---|---|---|---|---|---|
| trained/masked | 690 | 359 | 1.141 [1.135, 1.147] | 1.000 [1.000, 1.000] | 0.987 [0.982, 0.994] | 1.035 [1.028, 1.041] | 0.751 / 0.810 | 1.48 / 1.30 | 1.6582 |
| trained/visible | 690 | 190 | 1.178 [1.169, 1.189] | 1.000 [0.999, 1.000] | 0.921 [0.917, 0.928] | 1.009 [1.003, 1.013] | 0.605 / 0.709 | 1.65 / 1.38 | 0.3115 |
| trained/shuffled | 690 | 409 | 1.079 [1.077, 1.080] | 1.000 [1.000, 1.000] | 1.065 [1.063, 1.066] | 1.044 [1.043, 1.045] | 0.803 / 0.882 | 1.27 / 1.18 | 1.3705 |
| init/masked | 690 | 342 | 1.001 [1.000, 1.001] | 1.000 [1.000, 1.000] | 0.999 [0.999, 1.000] | 1.000 [0.999, 1.000] | 0.996 / 0.996 | 1.00 / 1.00 | 0.0417 |
| init/visible | 690 | 344 | 1.007 [1.006, 1.008] | 1.000 [1.000, 1.000] | 1.003 [1.002, 1.003] | 1.003 [1.003, 1.004] | 0.959 / 0.957 | 1.01 / 1.00 | 0.0425 |
| init/shuffled | 690 | 345 | 1.007 [1.006, 1.008] | 1.000 [1.000, 1.000] | 1.004 [1.003, 1.004] | 1.004 [1.003, 1.005] | 0.958 / 0.958 | 1.01 / 1.00 | 0.0429 |

Paired differences per type (median [95% CI]) and the anisotropy rerun (top-3 principal directions of Cov_all removed, d' = d - 3):

| variant/condition | phi - phi_mismatched | phi - phi_random | phi - phi_perm | aniso phi | aniso phi - mismatched | aniso phi - random |
|---|---|---|---|---|---|---|
| trained/masked | 0.143 [0.135, 0.150] | 0.141 [0.135, 0.146] | 0.096 [0.088, 0.102] | 1.133 [1.126, 1.140] | 0.138 [0.131, 0.147] | 0.132 [0.127, 0.139] |
| trained/visible | 0.258 [0.247, 0.269] | 0.180 [0.170, 0.189] | 0.171 [0.161, 0.183] | 1.137 [1.129, 1.144] | 0.253 [0.242, 0.262] | 0.137 [0.128, 0.147] |
| trained/shuffled | 0.014 [0.013, 0.015] | 0.078 [0.077, 0.080] | 0.034 [0.033, 0.036] | 1.035 [1.034, 1.036] | 0.014 [0.013, 0.015] | 0.035 [0.034, 0.037] |
| init/masked | 0.001 [0.001, 0.002] | 9.40e-04 [3.77e-04, 0.001] | 0.001 [0.001, 0.001] | 1.001 [1.000, 1.001] | 0.001 [0.001, 0.001] | 4.93e-04 [-2.17e-06, 0.001] |
| init/visible | 0.004 [0.003, 0.005] | 0.007 [0.006, 0.008] | 0.004 [0.003, 0.004] | 1.004 [1.003, 1.004] | 0.004 [0.003, 0.004] | 0.004 [0.003, 0.005] |
| init/shuffled | 0.004 [0.003, 0.004] | 0.007 [0.007, 0.008] | 0.003 [0.003, 0.004] | 1.004 [1.003, 1.005] | 0.004 [0.003, 0.004] | 0.004 [0.004, 0.005] |

Split-half check (Ū_S from the mean Fisher of a random half of the type's positions; Cov_S from the other half = out-of-sample, or the same half = in-sample; threshold 0.95):

| variant/condition | phi out-of-sample | phi in-sample | in - out |
|---|---|---|---|
| trained/masked | 1.156 [1.148, 1.161] | 1.173 [1.164, 1.180] | 0.016 [0.015, 0.017] |
| trained/visible | 1.155 [1.143, 1.162] | 1.228 [1.219, 1.235] | 0.067 [0.066, 0.070] |
| trained/shuffled | 1.077 [1.075, 1.078] | 1.091 [1.090, 1.093] | 0.015 [0.014, 0.015] |
| init/masked | 1.000 [0.999, 1.000] | 1.002 [1.001, 1.002] | 0.002 [0.002, 0.002] |
| init/visible | 1.006 [1.005, 1.006] | 1.008 [1.007, 1.008] | 0.002 [0.002, 0.002] |
| init/shuffled | 1.006 [1.005, 1.007] | 1.008 [1.008, 1.009] | 0.002 [0.002, 0.002] |

By token class (median phi at 0.95 [95% CI], n types):

| variant/condition | word | continuation | other |
|---|---|---|---|
| trained/masked | 1.148 [1.143, 1.154] (n=613) | 1.052 [1.034, 1.073] (n=43) | 1.038 [1.014, 1.085] (n=34) |
| trained/visible | 1.188 [1.178, 1.198] (n=613) | 1.070 [1.061, 1.078] (n=43) | 1.168 [1.151, 1.213] (n=34) |
| trained/shuffled | 1.080 [1.078, 1.081] (n=613) | 1.055 [1.053, 1.057] (n=43) | 1.085 [1.074, 1.095] (n=34) |
| init/masked | 1.001 [1.000, 1.001] (n=613) | 1.000 [0.998, 1.001] (n=43) | 1.001 [0.999, 1.003] (n=34) |
| init/visible | 1.007 [1.006, 1.008] (n=613) | 1.007 [1.004, 1.010] (n=43) | 1.006 [1.002, 1.007] (n=34) |
| init/shuffled | 1.007 [1.006, 1.008] (n=613) | 1.008 [1.005, 1.010] (n=43) | 1.005 [1.003, 1.009] (n=34) |

Partial Spearman correlation of phi_S (0.95) with the WordNet sense count, controlling for log corpus frequency (alphabetic whole-word types with at least one sense):

| variant/condition | partial rho [95% CI] | raw rho | n types |
|---|---|---|---|
| trained/masked | -0.133 [-0.223, -0.045] | -0.133 | 547 |
| trained/visible | -0.035 [-0.124, 0.052] | -0.035 | 547 |
| trained/shuffled | 0.270 [0.189, 0.345] | 0.267 | 547 |
| init/masked | 0.066 [-0.017, 0.150] | 0.066 | 547 |
| init/visible | 0.044 [-0.042, 0.129] | 0.044 | 547 |
| init/shuffled | -0.004 [-0.090, 0.086] | -0.004 | 547 |

Shuffled-context contrast (per type, phi visible - phi shuffled, threshold 0.95):

| variant | median difference [95% CI] |
|---|---|
| trained | 0.097 [0.087, 0.106] |
| init | -4.99e-04 [-9.37e-04, 5.53e-05] |

Sanity check, random-subspace control (expected about 1): median over types of the mean over 10 draws, and the median of the ratio of mean rhos:

| variant/condition | median phi_random [95% CI] | ratio-of-means median |
|---|---|---|
| trained/masked | 1.000 [1.000, 1.000] | 1.000 |
| trained/visible | 1.000 [0.999, 1.000] | 1.000 |
| trained/shuffled | 1.000 [1.000, 1.000] | 1.000 |
| init/masked | 1.000 [1.000, 1.000] | 1.000 |
| init/visible | 1.000 [1.000, 1.000] | 1.000 |
| init/shuffled | 1.000 [1.000, 1.000] | 1.000 |

## H4: visibility of sense changes (WiC)

AUC for different-sense pairs (label 0 = positive class) with a fixed orientation (larger = more different; cosine reversed). CI by cluster bootstrap over target lemmas. Masked condition is reported on single-subword pairs only (for longer targets later subwords stay visible); visible on all usable pairs.

| variant/condition | subset | n pairs | vis_frac_95 | vis_enrich_95 | fisher_norm | sym_kl | cosine | l2 | vis_rand_95 | vis_mis_95 | vis_perm_95 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| trained/masked | single_subword | 5580 | 0.425 [0.404, 0.444] | 0.393 [0.376, 0.410] | 0.409 [0.388, 0.429] | 0.656 [0.635, 0.677] | 0.729 [0.709, 0.747] | 0.688 [0.669, 0.709] | 0.529 [0.510, 0.550] | 0.504 [0.490, 0.520] | 0.511 [0.491, 0.530] |
| trained/visible | all | 6062 | 0.501 [0.480, 0.519] | 0.483 [0.461, 0.506] | 0.555 [0.536, 0.575] | 0.566 [0.547, 0.585] | 0.735 [0.717, 0.753] | 0.700 [0.680, 0.719] | 0.515 [0.493, 0.535] | 0.500 [0.487, 0.515] | 0.507 [0.485, 0.528] |
| init/masked | single_subword | 5580 | 0.536 [0.519, 0.552] | 0.535 [0.518, 0.551] | 0.523 [0.505, 0.541] | 0.580 [0.562, 0.598] | 0.559 [0.543, 0.577] | 0.559 [0.542, 0.577] | 0.491 [0.476, 0.506] | 0.542 [0.526, 0.559] | 0.535 [0.521, 0.551] |
| init/visible | all | 6062 | 0.520 [0.502, 0.538] | 0.519 [0.502, 0.535] | 0.471 [0.453, 0.489] | 0.568 [0.550, 0.586] | 0.560 [0.542, 0.577] | 0.560 [0.542, 0.576] | 0.500 [0.485, 0.514] | 0.515 [0.500, 0.531] | 0.508 [0.492, 0.523] |

vis_frac AUC by subset and threshold (all conditions; masked rows on `all` / `same_surface` include multi-subword targets and are not meaningful):

| variant/condition | subset | n pairs | lemmas | vis_frac 0.9 | vis_frac 0.95 | vis_frac 0.99 |
|---|---|---|---|---|---|---|
| trained/masked | all | 6062 | 1635 | 0.434 [0.415, 0.453] | 0.440 [0.422, 0.458] | 0.451 [0.433, 0.470] |
| trained/masked | same_surface | 3971 | 1266 | 0.432 [0.412, 0.452] | 0.439 [0.418, 0.460] | 0.452 [0.432, 0.474] |
| trained/masked | single_subword | 5580 | 1273 | 0.421 [0.401, 0.442] | 0.425 [0.404, 0.444] | 0.432 [0.411, 0.452] |
| trained/masked | single_subword_same_surface | 3698 | 1059 | 0.413 [0.393, 0.434] | 0.416 [0.396, 0.437] | 0.424 [0.404, 0.445] |
| trained/visible | all | 6062 | 1635 | 0.508 [0.488, 0.527] | 0.501 [0.480, 0.519] | 0.491 [0.471, 0.512] |
| trained/visible | same_surface | 3971 | 1266 | 0.515 [0.494, 0.536] | 0.509 [0.488, 0.531] | 0.493 [0.472, 0.515] |
| trained/visible | single_subword | 5580 | 1273 | 0.517 [0.498, 0.538] | 0.510 [0.489, 0.530] | 0.500 [0.479, 0.522] |
| trained/visible | single_subword_same_surface | 3698 | 1059 | 0.519 [0.496, 0.540] | 0.512 [0.490, 0.533] | 0.497 [0.475, 0.518] |
| init/masked | all | 6062 | 1635 | 0.539 [0.524, 0.554] | 0.533 [0.517, 0.549] | 0.537 [0.521, 0.554] |
| init/masked | same_surface | 3971 | 1266 | 0.533 [0.515, 0.551] | 0.526 [0.507, 0.545] | 0.526 [0.508, 0.546] |
| init/masked | single_subword | 5580 | 1273 | 0.541 [0.526, 0.558] | 0.536 [0.519, 0.552] | 0.539 [0.522, 0.555] |
| init/masked | single_subword_same_surface | 3698 | 1059 | 0.534 [0.515, 0.553] | 0.527 [0.507, 0.547] | 0.526 [0.507, 0.546] |
| init/visible | all | 6062 | 1635 | 0.520 [0.503, 0.537] | 0.520 [0.502, 0.538] | 0.520 [0.503, 0.536] |
| init/visible | same_surface | 3971 | 1266 | 0.527 [0.507, 0.547] | 0.522 [0.503, 0.541] | 0.522 [0.502, 0.543] |
| init/visible | single_subword | 5580 | 1273 | 0.521 [0.503, 0.540] | 0.520 [0.502, 0.539] | 0.520 [0.503, 0.537] |
| init/visible | single_subword_same_surface | 3698 | 1059 | 0.526 [0.506, 0.546] | 0.522 [0.502, 0.541] | 0.522 [0.501, 0.541] |

## H4b: value beyond cosine (WiC)

Logistic regression on standardised features (fisher_norm and sym_kl log-transformed), fit on WiC train and scored on validation; paired cluster bootstrap (lemmas) of the AUC difference; grouped 5-fold cross-validation over train + validation with lemma groups.

| variant/condition | model | val AUC cosine | val AUC model | val AUC diff [95% CI] | CV mean AUC diff |
|---|---|---|---|---|---|
| trained/masked | cosine + vis_frac_95 | 0.730 | 0.732 | 0.003 [-0.013, 0.017] | 0.007 (5/5 folds > 0) |
| trained/masked | cosine + fisher_norm | 0.730 | 0.730 | 5.24e-05 [-0.004, 0.004] | 3.67e-04 (2/5 folds > 0) |
| trained/masked | cosine + sym_kl | 0.730 | 0.730 | 3.15e-04 [-0.001, 0.002] | -7.94e-04 (3/5 folds > 0) |
| trained/visible | cosine + vis_frac_95 | 0.692 | 0.704 | 0.012 [-0.002, 0.025] | 0.010 (5/5 folds > 0) |
| trained/visible | cosine + fisher_norm | 0.692 | 0.692 | -2.65e-04 [-0.006, 0.006] | 5.36e-04 (3/5 folds > 0) |
| trained/visible | cosine + sym_kl | 0.692 | 0.700 | 0.008 [-0.002, 0.018] | 0.007 (5/5 folds > 0) |
| init/masked | cosine + vis_frac_95 | 0.539 | 0.552 | 0.013 [-0.027, 0.053] | 3.39e-04 (2/5 folds > 0) |
| init/masked | cosine + fisher_norm | 0.539 | 0.555 | 0.016 [-0.036, 0.066] | 0.015 (5/5 folds > 0) |
| init/masked | cosine + sym_kl | 0.539 | 0.547 | 0.008 [-0.060, 0.078] | -0.006 (2/5 folds > 0) |
| init/visible | cosine + vis_frac_95 | 0.563 | 0.566 | 0.003 [-0.016, 0.022] | -0.001 (3/5 folds > 0) |
| init/visible | cosine + fisher_norm | 0.563 | 0.563 | 7.96e-04 [-0.002, 0.004] | -0.002 (2/5 folds > 0) |
| init/visible | cosine + sym_kl | 0.563 | 0.570 | 0.008 [-0.013, 0.028] | 0.009 (4/5 folds > 0) |

## Sample sizes and exclusions

Corpus: 50000 sentences, 1246919 non-special tokens (max_len 64). `uniform`: 50000 positions in 30620 sentences (at most 4 per sentence). `types`: 690 types (word 613, continuation 43, other 34), 167828 positions; 171 types had fewer than 250 occurrences. WiC: 6065 of 6066 pairs usable (1 excluded: target not found or offsets not verified); 5427 train, 638 validation; 5582 single-subword, 3974 same surface form.

E1 positions, invalid Fishers (tr F = 0) and dropped mass outside the top K = 256 (median / mean / q75 / max), entropy H(p) in nats, share of positions whose top-1 is the original token:

| variant/condition | positions | invalid F_h | invalid F_g | dropped median | dropped mean | dropped q75 | dropped max | median H(p) | top-1 = original |
|---|---|---|---|---|---|---|---|---|---|
| trained/masked | 50000 | 0 | 0 | 0.0020 | 0.0262 | 0.0254 | 0.7909 | 0.906 | 0.610 |
| trained/visible | 50000 | 0 | 0 | 3.481e-05 | 0.0121 | 0.0009 | 0.7565 | 0.036 | 0.935 |
| init/masked | 50000 | 0 | 0 | 0.9667 | 0.9667 | 0.9670 | 0.9682 | 10.172 | 0.000 |
| init/visible | 50000 | 0 | 0 | 0.9667 | 0.9666 | 0.9670 | 0.9687 | 10.172 | 6.00e-05 |

E2 types (invalid = mean Fisher with zero trace), median over types of the mean dropped mass and mean H(p):

| variant/condition | types | positions | invalid | dropped | H(p) |
|---|---|---|---|---|---|
| trained/masked | 690 | 167828 | 0 | 0.0292 | 2.049 |
| trained/visible | 690 | 167828 | 0 | 0.0076 | 0.445 |
| trained/shuffled | 690 | 167828 | 0 | 0.0519 | 2.014 |
| init/masked | 690 | 167828 | 0 | 0.9667 | 10.172 |
| init/visible | 690 | 167828 | 0 | 0.9667 | 10.172 |
| init/shuffled | 690 | 167828 | 0 | 0.9667 | 10.172 |

WiC pairs (invalid = a zero-trace Fisher at either occurrence; zero delta = identical states):

| variant/condition | pairs | invalid Fisher | zero delta | median r12 (0.95) | dropped median |
|---|---|---|---|---|---|
| trained/masked | 6065 | 0 | 3 | 130 | 0.0330 |
| trained/visible | 6065 | 0 | 3 | 77 | 0.0005 |
| init/masked | 6065 | 0 | 3 | 349 | 0.9669 |
| init/visible | 6065 | 0 | 3 | 348 | 0.9669 |

Cache consistency (p from the live fp32 h against p from the fp16-cached h; first rows of each store):

| store | rows | KL mean | KL max | top-1 agreement | PR(F_h) rel. diff median | max |
|---|---|---|---|---|---|---|
| trained/uniform_masked | 2048 | 5.63e-08 | 5.42e-07 | 1.0000 | 6.14e-05 | 8.09e-04 |
| trained/uniform_visible | 2106 | 4.05e-08 | 5.29e-07 | 1.0000 | 8.01e-05 | 7.88e-04 |
| trained/types_masked | 2048 | 5.58e-08 | 4.58e-07 | 1.0000 | 6.37e-05 | 0.002 |
| trained/types_visible | 2745 | 4.78e-08 | 4.75e-07 | 1.0000 | 7.78e-05 | 8.10e-04 |
| trained/shuffled_visible | 2048 | 7.33e-08 | 5.09e-07 | 0.9995 | 7.01e-05 | 0.001 |
| trained/wic_masked | 2048 | 6.51e-08 | 4.48e-07 | 1.0000 | 8.70e-05 | 8.87e-04 |
| trained/wic_visible | 2048 | 6.13e-08 | 5.29e-07 | 1.0000 | 8.29e-05 | 0.001 |
| init/uniform_masked | 2048 | 1.99e-07 | 1.46e-06 | 1.0000 | 2.98e-06 | 0.001 |
| init/uniform_visible | 2106 | 1.90e-07 | 1.40e-06 | 0.9995 | 3.12e-06 | 9.76e-04 |
| init/types_masked | 2048 | 1.82e-07 | 1.36e-06 | 0.9995 | 3.05e-06 | 0.001 |
| init/types_visible | 2745 | 1.91e-07 | 1.37e-06 | 0.9989 | 3.12e-06 | 0.001 |
| init/shuffled_visible | 2048 | 1.95e-07 | 1.48e-06 | 0.9995 | 3.05e-06 | 0.001 |
| init/wic_masked | 2048 | 1.96e-07 | 1.51e-06 | 0.9995 | 2.98e-06 | 0.001 |
| init/wic_visible | 2048 | 1.88e-07 | 1.55e-06 | 1.0000 | 3.11e-06 | 0.002 |

Run: extract 57m28s, e1 17m53s, e2 51m16s, wic 35s; cache 1.80 GiB.
