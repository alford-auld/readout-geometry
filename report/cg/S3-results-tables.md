# S3: where sense and context variation go (tables)

Generated 2026-12-06 21:09:16 by `codebook_geometry/experiments/s3_sense.py --phase analyse` from the caches under `runs/cg/s3`. Model `google/flan-t5-base`; Fisher about the final normed encoder output, accumulated over the teacher-forced greedy output; visible subspace = top eigenvectors carrying 90/95/99% of tr F. Enrichment = visible fraction / (r/d) (random-subspace expectation 1). Summaries of enrichments are geometric means; CIs are 95% percentile cluster-bootstrap intervals (2000 replicates) over target lemmas (WiC) or word types (S2).

## Design and alignment

WiC train: 5428 records, 5422 with both targets aligned in the bare sentence and in the prompts of paraphrase_reword, translate_de, paraphrase_alt (failures: {'span_mismatch': 5, 'offsets_not_verified': 1}); 416 lemmas with both labels, 73 dropped because their records share a sentence; 343 blocks = at most 686 pairs.

Task feasibility (greedy generation on the first design sentences; rule: kept iff empty + <=2-word outputs <= 10%, exact copies <= 50%, span corruption in sentinel format >= 50%):

| task | empty | <=2 words | exact copy | out-in-src overlap | sentinel format | mean words | kept |
|---|---|---|---|---|---|---|---|
| paraphrase_reword | 0.00 | 0.00 | 0.45 | 0.83 | 0.00 | 7.0 | True |
| correct | 0.05 | 0.10 | 0.50 | 0.78 | 0.00 | 6.5 | False |
| translate_de | 0.00 | 0.00 | 0.00 | 0.05 | 0.00 | 7.8 | True |
| span_sentinel | 0.00 | 0.00 | 0.20 | 0.55 | 0.00 | 9.7 | False |

Cached sets:

| set | blocks | pairs | sentences | load failures | exact-copy rate | overlap | mean L | mean T | mean dropped mass | median r95 at target | mean s/sentence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| wic/paraphrase_alt/K128 | 8 | 16 | 32 | 0 | 0.438 | 0.8 | 24.1 | 10.9 | 0.0371 | 56 | 14.2 |
| wic/paraphrase_reword/K128 | 100 | 200 | 400 | 0 | 0.45 | 0.799 | 19.7 | 10.2 | 0.0425 | 63 | 11.6 |
| shuffled/paraphrase_reword/K128 | 30 | 60 | 120 | 0 | 0.317 | 0.769 | 19.8 | 10.3 | 0.0619 | 61 | 36.9 |
| wic/translate_de/K128 | 20 | 40 | 80 | 0 | 0 | 0.0697 | 15.6 | 14.8 | 0.0696 | 89.5 | 18.1 |
| wic/paraphrase_reword/K64 | 8 | 16 | 32 | 0 | 0.5 | 0.817 | 19.1 | 9.66 | 0.0536 | 50.5 | 5.81 |

In-sample vs cross-fitted: `own` = U(h_A)+U(h_B) (in-sample: subspace and delta from the same two forward passes); `cross` = U(h_C)+U(h_D), the other two occurrences of the lemma in the block (cross-fitted, disjoint sentences); `mis` = the same slots of another lemma's block (generic alignment floor); `pca` = top-r PCA directions (r = own dimension) of word-initial encoder states of the other half of the blocks.

## H3 — wic/paraphrase_alt/K128

(a) Enrichment of delta = h_A - h_B at the target (first piece), geometric mean [95% CI]:

| label | n | thr | own (in-sample) | cross (cross-fitted) | mis (other lemma) | PCA baseline | own frac (mean) | median own r |
|---|---|---|---|---|---|---|---|---|
| diff | 8 | 90 | 3.25 [2.58, 4.05] | 2.11 [1.96, 2.29] | 1.7 [1.56, 1.86] | 2.32 [1.94, 2.72] | 0.248 [0.204, 0.294] | 48 |
| diff | 8 | 95 | 2.36 [2.05, 2.76] | 1.72 [1.6, 1.84] | 1.61 [1.52, 1.72] | 1.92 [1.62, 2.26] | 0.348 [0.305, 0.395] | 102 |
| diff | 8 | 99 | 1.45 [1.31, 1.63] | 1.27 [1.22, 1.32] | 1.27 [1.23, 1.31] | 1.26 [1.16, 1.38] | 0.574 [0.534, 0.625] | 294 |
| same | 8 | 90 | 2.61 [2.08, 3.28] | 2.09 [1.82, 2.51] | 1.49 [1.29, 1.72] | 2.46 [1.92, 3.12] | 0.255 [0.205, 0.302] | 73.5 |
| same | 8 | 95 | 1.96 [1.64, 2.35] | 1.65 [1.49, 1.89] | 1.49 [1.29, 1.73] | 1.89 [1.55, 2.28] | 0.348 [0.293, 0.401] | 132 |
| same | 8 | 99 | 1.33 [1.25, 1.45] | 1.23 [1.18, 1.29] | 1.2 [1.13, 1.26] | 1.27 [1.16, 1.39] | 0.572 [0.524, 0.62] | 319 |

(b) Different - same, paired within block (mean log ratio [95% CI]; > 0 = different-sense delta more enriched than the context-only control):

| statistic | 90 | 95 | 99 |
|---|---|---|---|
| log enr own | 0.221 [-0.16, 0.599] | 0.189 [-0.079, 0.478] | 0.0856 [-0.0577, 0.227] |
| log enr cross | 0.012 [-0.109, 0.111] | 0.0382 [-0.0613, 0.131] | 0.0346 [-0.0153, 0.0809] |
| log enr mis | 0.131 [-0.0716, 0.329] | 0.0768 [-0.0568, 0.218] | 0.059 [0.00189, 0.111] |
| log enr pca | -0.0569 [-0.225, 0.134] | 0.0203 [-0.154, 0.223] | -0.0088 [-0.0957, 0.0773] |
| log q own / q cross | 0.00639 [-0.522, 0.531] / 0.238 [-0.121, 0.607] | | |
| log vis/PCA (95) | 0.168 [-0.0299, 0.401] | | |
| delta norm (diff - same) | 0.536 [-0.0734, 1.15] | | |
| cos(h_A, h_B) (diff - same) | -0.108 [-0.237, 0.0204] | | |

(c) Rank-free Fisher-weighted size q (1 = average direction), (d) own fraction / PCA fraction, and size of delta:

| label | q own | q cross | q mis | vis/PCA 95 | ||delta|| | ||delta|| / ||h|| | cos(h_A, h_B) |
|---|---|---|---|---|---|---|---|
| diff | 4.38 [2.95, 6.17] | 2.33 [1.91, 2.85] | 1.59 [1.39, 1.86] | 1.23 [1.09, 1.37] | 2.78 [2.48, 3.06] | 0.849 [0.752, 0.935] | 0.631 [0.557, 0.708] |
| same | 4.35 [2.61, 7.27] | 1.84 [1.36, 2.38] | 1.91 [1.45, 2.52] | 1.04 [0.845, 1.26] | 2.24 [1.72, 2.73] | 0.691 [0.538, 0.83] | 0.739 [0.65, 0.834] |

Position control: enrichment at 95% by |position difference| (tokens):

| abs dpos | own diff | own same | cross diff | cross same |
|---|---|---|---|---|
| 0-2 | 2.23 [1.86, 2.95] | 1.9 [1.56, 2.31] | 1.8 [1.71, 1.9] | 1.62 [1.44, 1.97] |
| 3-5 | 2.45 [2.04, 2.94] | 2.14 (n=2, no CI) | 1.67 [1.54, 1.86] | 1.74 (n=2, no CI) |
| 6-10 | – | – | – | – |
| 11-inf | – | – | – | – |

OLS of log enrichment (own, 95%), n = 16, cluster bootstrap over blocks (not estimable = no variation in the sample; [k/B] = replicates in which the term varied): intercept 0.853 [0.597, 1.21]; different_sense 0.246 [-0.0485, 0.546]; log1p_abs_dpos 0.0707 [-0.2, 0.26]; same_surface -0.37 [-0.586, -0.0435] [1989/2000]; multi_piece not estimable

OLS of log enrichment (cross, 95%), n = 16, cluster bootstrap over blocks (not estimable = no variation in the sample; [k/B] = replicates in which the term varied): intercept 0.564 [0.433, 0.853]; different_sense 0.0484 [-0.0921, 0.252]; log1p_abs_dpos 0.0705 [-0.0637, 0.189]; same_surface -0.179 [-0.448, -0.0415] [1989/2000]; multi_piece not estimable

Strata (95%, geometric mean enrichment):

| stratum | own diff | own same | cross diff | cross same |
|---|---|---|---|---|
| no_copy | 1.89 (n=1, no CI) | 1.69 [1.44, 1.99] | 1.6 (n=1, no CI) | 1.49 [1.41, 1.65] |
| any_copy | 2.44 [2.09, 2.87] | 2.27 [1.76, 2.91] | 1.73 [1.6, 1.88] | 1.83 [1.6, 2.26] |
| same_surface | 2.29 [1.99, 2.7] | 1.66 [1.46, 1.9] | 1.71 [1.58, 1.86] | 1.51 [1.41, 1.64] |
| diff_surface | 2.95 (n=1, no CI) | 2.57 [2, 2.94] | 1.79 (n=1, no CI) | 1.93 [1.64, 2.52] |
| single_piece | 2.36 [2.05, 2.76] | 1.96 [1.64, 2.35] | 1.72 [1.6, 1.84] | 1.65 [1.49, 1.89] |

Secondary, mean over pieces (multi-piece pairs only; subspace = sum over pieces):

| label | own 95 | cross 95 |
|---|---|---|
| diff | – | – |
| same | – | – |

## H3 — wic/paraphrase_reword/K128

(a) Enrichment of delta = h_A - h_B at the target (first piece), geometric mean [95% CI]:

| label | n | thr | own (in-sample) | cross (cross-fitted) | mis (other lemma) | PCA baseline | own frac (mean) | median own r |
|---|---|---|---|---|---|---|---|---|
| diff | 100 | 90 | 3.03 [2.87, 3.19] | 2.05 [1.96, 2.15] | 1.7 [1.62, 1.78] | 3.65 [3.47, 3.85] | 0.266 [0.255, 0.277] | 67 |
| diff | 100 | 95 | 2.22 [2.13, 2.31] | 1.73 [1.67, 1.8] | 1.51 [1.46, 1.57] | 2.81 [2.69, 2.92] | 0.363 [0.35, 0.375] | 128 |
| diff | 100 | 99 | 1.41 [1.38, 1.45] | 1.29 [1.26, 1.31] | 1.24 [1.21, 1.26] | 1.75 [1.71, 1.8] | 0.592 [0.577, 0.606] | 325 |
| same | 100 | 90 | 2.76 [2.63, 2.91] | 1.98 [1.88, 2.1] | 1.57 [1.5, 1.66] | 3.42 [3.2, 3.65] | 0.243 [0.231, 0.254] | 64.5 |
| same | 100 | 95 | 2.1 [2.02, 2.18] | 1.65 [1.59, 1.72] | 1.43 [1.38, 1.49] | 2.68 [2.55, 2.82] | 0.342 [0.33, 0.353] | 122 |
| same | 100 | 99 | 1.38 [1.35, 1.42] | 1.25 [1.22, 1.27] | 1.2 [1.18, 1.23] | 1.71 [1.66, 1.77] | 0.576 [0.562, 0.59] | 324 |

(b) Different - same, paired within block (mean log ratio [95% CI]; > 0 = different-sense delta more enriched than the context-only control):

| statistic | 90 | 95 | 99 |
|---|---|---|---|
| log enr own | 0.0913 [0.0238, 0.158] | 0.0562 [0.00564, 0.11] | 0.0211 [-0.00907, 0.0514] |
| log enr cross | 0.0339 [-0.0294, 0.0993] | 0.0501 [0.00379, 0.0977] | 0.0335 [0.00801, 0.0584] |
| log enr mis | 0.0769 [0.0125, 0.137] | 0.052 [0.00225, 0.102] | 0.0314 [0.00505, 0.0577] |
| log enr pca | 0.0654 [-0.0124, 0.143] | 0.0466 [-0.0129, 0.103] | 0.0234 [-0.0125, 0.0585] |
| log q own / q cross | 0.195 [0.0339, 0.359] / 0.0843 [-0.0437, 0.208] | | |
| log vis/PCA (95) | 0.00954 [-0.0395, 0.0618] | | |
| delta norm (diff - same) | 0.402 [0.25, 0.553] | | |
| cos(h_A, h_B) (diff - same) | -0.0959 [-0.129, -0.0635] | | |

(c) Rank-free Fisher-weighted size q (1 = average direction), (d) own fraction / PCA fraction, and size of delta:

| label | q own | q cross | q mis | vis/PCA 95 | ||delta|| | ||delta|| / ||h|| | cos(h_A, h_B) |
|---|---|---|---|---|---|---|---|
| diff | 4.36 [3.94, 4.84] | 2.55 [2.29, 2.85] | 1.74 [1.57, 1.94] | 0.79 [0.762, 0.819] | 2.95 [2.83, 3.07] | 0.877 [0.845, 0.908] | 0.604 [0.576, 0.631] |
| same | 3.59 [3.21, 4.01] | 2.34 [2.12, 2.58] | 1.75 [1.58, 1.94] | 0.782 [0.75, 0.815] | 2.55 [2.43, 2.67] | 0.756 [0.722, 0.791] | 0.699 [0.675, 0.724] |

Position control: enrichment at 95% by |position difference| (tokens):

| abs dpos | own diff | own same | cross diff | cross same |
|---|---|---|---|---|
| 0-2 | 2.22 [2.1, 2.34] | 2.12 [2.01, 2.24] | 1.72 [1.64, 1.8] | 1.65 [1.56, 1.75] |
| 3-5 | 2.24 [2.08, 2.41] | 2.04 [1.9, 2.19] | 1.79 [1.68, 1.9] | 1.67 [1.57, 1.78] |
| 6-10 | 2.02 [1.81, 2.25] | 2.15 [1.95, 2.37] | 1.58 [1.4, 1.78] | 1.66 [1.47, 1.9] |
| 11-inf | 2.2 (n=1, no CI) | 1.84 (n=1, no CI) | 1.7 (n=1, no CI) | 1.17 (n=1, no CI) |

OLS of log enrichment (own, 95%), n = 200, cluster bootstrap over blocks (not estimable = no variation in the sample; [k/B] = replicates in which the term varied): intercept 0.837 [0.77, 0.905]; different_sense 0.0575 [0.00897, 0.108]; log1p_abs_dpos -0.0187 [-0.0605, 0.0226]; same_surface -0.0988 [-0.161, -0.0427]; multi_piece -0.115 [-0.2, -0.0368] [1998/2000]

OLS of log enrichment (cross, 95%), n = 200, cluster bootstrap over blocks (not estimable = no variation in the sample; [k/B] = replicates in which the term varied): intercept 0.557 [0.491, 0.622]; different_sense 0.0488 [0.00218, 0.0955]; log1p_abs_dpos 0.00433 [-0.0391, 0.0488]; same_surface -0.0838 [-0.145, -0.0218]; multi_piece 0.0203 [-0.0439, 0.097] [1998/2000]

Strata (95%, geometric mean enrichment):

| stratum | own diff | own same | cross diff | cross same |
|---|---|---|---|---|
| no_copy | 2.11 [1.95, 2.27] | 1.9 [1.74, 2.07] | 1.7 [1.6, 1.79] | 1.57 [1.47, 1.68] |
| any_copy | 2.27 [2.17, 2.39] | 2.16 [2.07, 2.25] | 1.75 [1.67, 1.83] | 1.67 [1.59, 1.76] |
| same_surface | 2.18 [2.07, 2.29] | 2.03 [1.94, 2.13] | 1.69 [1.62, 1.76] | 1.62 [1.54, 1.7] |
| diff_surface | 2.33 [2.17, 2.51] | 2.28 [2.14, 2.44] | 1.86 [1.75, 1.99] | 1.74 [1.65, 1.84] |
| single_piece | 2.23 [2.14, 2.34] | 2.1 [2.01, 2.2] | 1.73 [1.66, 1.79] | 1.65 [1.58, 1.72] |

Secondary, mean over pieces (multi-piece pairs only; subspace = sum over pieces):

| label | own 95 | cross 95 |
|---|---|---|
| diff | 1.42 [1.34, 1.49] | 1.64 [1.37, 2.01] |
| same | 1.59 [1.38, 1.83] | 1.43 [1.26, 1.7] |

## H3 — shuffled/paraphrase_reword/K128

(a) Enrichment of delta = h_A - h_B at the target (first piece), geometric mean [95% CI]:

| label | n | thr | own (in-sample) | cross (cross-fitted) | mis (other lemma) | PCA baseline | own frac (mean) | median own r |
|---|---|---|---|---|---|---|---|---|
| diff | 30 | 90 | 3.09 [2.7, 3.54] | 1.81 [1.65, 1.99] | 1.68 [1.52, 1.83] | 3.74 [3.32, 4.26] | 0.231 [0.209, 0.255] | 58.5 |
| diff | 30 | 95 | 2.17 [1.97, 2.39] | 1.53 [1.43, 1.65] | 1.53 [1.42, 1.65] | 2.83 [2.57, 3.16] | 0.315 [0.29, 0.34] | 114 |
| diff | 30 | 99 | 1.41 [1.34, 1.48] | 1.2 [1.15, 1.25] | 1.21 [1.16, 1.27] | 1.71 [1.61, 1.83] | 0.548 [0.52, 0.576] | 309 |
| same | 30 | 90 | 2.74 [2.45, 3.1] | 1.9 [1.72, 2.11] | 1.5 [1.37, 1.64] | 3.12 [2.88, 3.39] | 0.259 [0.241, 0.276] | 76.5 |
| same | 30 | 95 | 1.98 [1.81, 2.2] | 1.6 [1.49, 1.71] | 1.33 [1.26, 1.41] | 2.34 [2.2, 2.48] | 0.353 [0.333, 0.372] | 143 |
| same | 30 | 99 | 1.32 [1.26, 1.39] | 1.24 [1.2, 1.29] | 1.14 [1.1, 1.19] | 1.52 [1.46, 1.59] | 0.592 [0.567, 0.617] | 359 |

(b) Different - same, paired within block (mean log ratio [95% CI]; > 0 = different-sense delta more enriched than the context-only control):

| statistic | 90 | 95 | 99 |
|---|---|---|---|
| log enr own | 0.123 [-0.0169, 0.257] | 0.091 [-0.02, 0.198] | 0.0688 [0.00807, 0.128] |
| log enr cross | -0.0495 [-0.185, 0.0897] | -0.0405 [-0.13, 0.0493] | -0.0386 [-0.0862, 0.0104] |
| log enr mis | 0.113 [-0.00416, 0.237] | 0.138 [0.0483, 0.234] | 0.062 [0.00204, 0.12] |
| log enr pca | 0.182 [0.0475, 0.325] | 0.191 [0.0861, 0.307] | 0.12 [0.0516, 0.192] |
| log q own / q cross | 0.0506 [-0.231, 0.307] / 0.174 [-0.0979, 0.458] | | |
| log vis/PCA (95) | -0.1 [-0.209, 0.011] | | |
| delta norm (diff - same) | 0.0444 [-0.186, 0.307] | | |
| cos(h_A, h_B) (diff - same) | -0.00842 [-0.0743, 0.0513] | | |

(c) Rank-free Fisher-weighted size q (1 = average direction), (d) own fraction / PCA fraction, and size of delta:

| label | q own | q cross | q mis | vis/PCA 95 | ||delta|| | ||delta|| / ||h|| | cos(h_A, h_B) |
|---|---|---|---|---|---|---|---|
| diff | 5.73 [4.76, 6.9] | 2.56 [2.09, 3.09] | 2.03 [1.59, 2.61] | 0.766 [0.689, 0.843] | 3.09 [2.86, 3.31] | 0.903 [0.846, 0.958] | 0.582 [0.532, 0.633] |
| same | 5.44 [4.37, 6.82] | 2.15 [1.73, 2.7] | 1.88 [1.52, 2.32] | 0.847 [0.781, 0.928] | 3.04 [2.84, 3.26] | 0.897 [0.848, 0.95] | 0.591 [0.541, 0.635] |

Position control: enrichment at 95% by |position difference| (tokens):

| abs dpos | own diff | own same | cross diff | cross same |
|---|---|---|---|---|
| 0-2 | 2.25 [2.03, 2.5] | 1.77 [1.63, 1.91] | 1.55 [1.41, 1.7] | 1.58 [1.42, 1.74] |
| 3-5 | 1.81 [1.43, 2.27] | 2.27 [1.98, 2.7] | 1.48 [1.25, 1.75] | 1.53 [1.34, 1.72] |
| 6-10 | 2 [1.7, 2.38] | 1.99 [1.59, 2.62] | 1.42 [1.3, 1.54] | 1.72 [1.5, 1.96] |
| 11-inf | 3.65 (n=2, no CI) | – | 2.13 (n=2, no CI) | – |

OLS of log enrichment (own, 95%), n = 60, cluster bootstrap over blocks (not estimable = no variation in the sample; [k/B] = replicates in which the term varied): intercept 0.707 [0.553, 0.92]; different_sense 0.107 [-0.0157, 0.219]; log1p_abs_dpos 0.0715 [-0.0324, 0.153]; same_surface -0.156 [-0.321, -0.0105]; multi_piece -0.231 [-0.471, 0.015] [1911/2000]

OLS of log enrichment (cross, 95%), n = 60, cluster bootstrap over blocks (not estimable = no variation in the sample; [k/B] = replicates in which the term varied): intercept 0.477 [0.369, 0.597]; different_sense -0.0414 [-0.144, 0.0544]; log1p_abs_dpos 0.0373 [-0.0414, 0.105]; same_surface -0.0604 [-0.183, 0.0634]; multi_piece -0.298 [-0.474, -0.11] [1911/2000]

Strata (95%, geometric mean enrichment):

| stratum | own diff | own same | cross diff | cross same |
|---|---|---|---|---|
| no_copy | 1.93 [1.73, 2.15] | 1.93 [1.69, 2.28] | 1.43 [1.29, 1.58] | 1.7 [1.54, 1.87] |
| any_copy | 2.35 [2.05, 2.68] | 2.03 [1.81, 2.36] | 1.6 [1.47, 1.77] | 1.5 [1.36, 1.65] |
| same_surface | 2.14 [1.93, 2.38] | 1.9 [1.72, 2.17] | 1.51 [1.4, 1.62] | 1.63 [1.48, 1.78] |
| diff_surface | 2.34 [1.92, 3.01] | 2.14 [1.82, 2.59] | 1.65 [1.35, 2.13] | 1.54 [1.37, 1.72] |
| single_piece | 2.18 [1.97, 2.41] | 2 [1.82, 2.22] | 1.55 [1.44, 1.67] | 1.62 [1.51, 1.74] |

Secondary, mean over pieces (multi-piece pairs only; subspace = sum over pieces):

| label | own 95 | cross 95 |
|---|---|---|
| diff | 1.92 (n=1, no CI) | 1.45 (n=1, no CI) |
| same | 1.48 (n=2, no CI) | 1.26 (n=2, no CI) |

## H3 — wic/translate_de/K128

(a) Enrichment of delta = h_A - h_B at the target (first piece), geometric mean [95% CI]:

| label | n | thr | own (in-sample) | cross (cross-fitted) | mis (other lemma) | PCA baseline | own frac (mean) | median own r |
|---|---|---|---|---|---|---|---|---|
| diff | 20 | 90 | 2.32 [2.09, 2.58] | 1.7 [1.51, 1.92] | 1.49 [1.37, 1.64] | 3.14 [2.85, 3.5] | 0.346 [0.31, 0.383] | 116 |
| diff | 20 | 95 | 1.86 [1.72, 2.01] | 1.51 [1.39, 1.65] | 1.4 [1.31, 1.49] | 2.38 [2.2, 2.61] | 0.456 [0.418, 0.492] | 190 |
| diff | 20 | 99 | 1.32 [1.26, 1.39] | 1.23 [1.18, 1.29] | 1.22 [1.17, 1.27] | 1.46 [1.38, 1.56] | 0.702 [0.661, 0.74] | 412 |
| same | 20 | 90 | 2.24 [2.01, 2.52] | 1.62 [1.46, 1.79] | 1.43 [1.27, 1.64] | 3.14 [2.79, 3.53] | 0.336 [0.294, 0.379] | 120 |
| same | 20 | 95 | 1.81 [1.67, 1.97] | 1.44 [1.33, 1.56] | 1.34 [1.24, 1.46] | 2.37 [2.15, 2.6] | 0.439 [0.396, 0.484] | 187 |
| same | 20 | 99 | 1.31 [1.26, 1.35] | 1.2 [1.15, 1.25] | 1.17 [1.11, 1.24] | 1.47 [1.39, 1.56] | 0.675 [0.632, 0.726] | 383 |

(b) Different - same, paired within block (mean log ratio [95% CI]; > 0 = different-sense delta more enriched than the context-only control):

| statistic | 90 | 95 | 99 |
|---|---|---|---|
| log enr own | 0.0376 [-0.0822, 0.162] | 0.0275 [-0.0681, 0.125] | 0.0144 [-0.0387, 0.0676] |
| log enr cross | 0.0495 [-0.0939, 0.195] | 0.0444 [-0.0753, 0.155] | 0.0299 [-0.0312, 0.0869] |
| log enr mis | 0.0395 [-0.116, 0.185] | 0.0404 [-0.0645, 0.143] | 0.0378 [-0.0319, 0.106] |
| log enr pca | 0.000708 [-0.132, 0.125] | 0.00787 [-0.0922, 0.0942] | -0.00753 [-0.0763, 0.0546] |
| log q own / q cross | 0.0464 [-0.372, 0.442] / 0.269 [0.0442, 0.486] | | |
| log vis/PCA (95) | 0.0196 [-0.074, 0.11] | | |
| delta norm (diff - same) | 0.37 [0.0196, 0.715] | | |
| cos(h_A, h_B) (diff - same) | -0.072 [-0.138, 0.00132] | | |

(c) Rank-free Fisher-weighted size q (1 = average direction), (d) own fraction / PCA fraction, and size of delta:

| label | q own | q cross | q mis | vis/PCA 95 | ||delta|| | ||delta|| / ||h|| | cos(h_A, h_B) |
|---|---|---|---|---|---|---|---|
| diff | 3.17 [2.49, 3.95] | 2.32 [1.9, 2.85] | 1.39 [1.21, 1.65] | 0.781 [0.737, 0.819] | 2.42 [2.25, 2.6] | 0.768 [0.711, 0.826] | 0.697 [0.652, 0.739] |
| same | 3.03 [2.18, 4.44] | 1.77 [1.5, 2.09] | 1.42 [1.19, 1.74] | 0.766 [0.714, 0.824] | 2.05 [1.77, 2.32] | 0.656 [0.568, 0.737] | 0.769 [0.719, 0.819] |

Position control: enrichment at 95% by |position difference| (tokens):

| abs dpos | own diff | own same | cross diff | cross same |
|---|---|---|---|---|
| 0-2 | 1.85 [1.69, 2.03] | 1.75 [1.58, 1.96] | 1.51 [1.37, 1.67] | 1.48 [1.39, 1.59] |
| 3-5 | 1.84 [1.61, 2.13] | 1.82 [1.6, 2.1] | 1.53 [1.32, 1.82] | 1.35 [1.1, 1.7] |
| 6-10 | 2.24 (n=1, no CI) | 2.17 (n=2, no CI) | 1.36 (n=1, no CI) | 1.51 (n=2, no CI) |
| 11-inf | – | – | – | – |

OLS of log enrichment (own, 95%), n = 40, cluster bootstrap over blocks (not estimable = no variation in the sample; [k/B] = replicates in which the term varied): intercept 0.715 [0.544, 0.88]; different_sense 0.0615 [-0.0483, 0.18]; log1p_abs_dpos 0.0123 [-0.0894, 0.112]; same_surface -0.178 [-0.33, -0.0387]; multi_piece -0.351 [-0.507, -0.176] [1245/2000]

OLS of log enrichment (cross, 95%), n = 40, cluster bootstrap over blocks (not estimable = no variation in the sample; [k/B] = replicates in which the term varied): intercept 0.492 [0.353, 0.718]; different_sense 0.0973 [-0.0161, 0.241]; log1p_abs_dpos 0.0042 [-0.085, 0.0851]; same_surface -0.192 [-0.403, -0.0339]; multi_piece -0.08 [-0.306, 0.0619] [1245/2000]

Strata (95%, geometric mean enrichment):

| stratum | own diff | own same | cross diff | cross same |
|---|---|---|---|---|
| no_copy | 1.86 [1.72, 2.01] | 1.81 [1.67, 1.97] | 1.51 [1.39, 1.65] | 1.44 [1.33, 1.56] |
| any_copy | – | – | – | – |
| same_surface | 1.85 [1.71, 2.01] | 1.73 [1.57, 1.88] | 1.52 [1.39, 1.67] | 1.33 [1.21, 1.42] |
| diff_surface | 2.17 (n=1, no CI) | 1.97 [1.7, 2.29] | 1.37 (n=1, no CI) | 1.69 [1.51, 1.9] |
| single_piece | 1.86 [1.72, 2.01] | 1.83 [1.69, 1.98] | 1.51 [1.39, 1.65] | 1.44 [1.33, 1.57] |

Secondary, mean over pieces (multi-piece pairs only; subspace = sum over pieces):

| label | own 95 | cross 95 |
|---|---|---|
| diff | – | – |
| same | 1.36 (n=1, no CI) | 1.54 (n=1, no CI) |

## H3 — wic/paraphrase_reword/K64

(a) Enrichment of delta = h_A - h_B at the target (first piece), geometric mean [95% CI]:

| label | n | thr | own (in-sample) | cross (cross-fitted) | mis (other lemma) | PCA baseline | own frac (mean) | median own r |
|---|---|---|---|---|---|---|---|---|
| diff | 8 | 90 | 2.9 [2.38, 3.56] | 2.13 [1.9, 2.38] | 1.61 [1.4, 1.86] | 2.44 [2.06, 2.86] | 0.213 [0.178, 0.252] | 59 |
| diff | 8 | 95 | 2.3 [1.91, 2.76] | 1.83 [1.69, 2] | 1.45 [1.29, 1.62] | 2.1 [1.81, 2.45] | 0.304 [0.27, 0.341] | 109 |
| diff | 8 | 99 | 1.54 [1.37, 1.73] | 1.38 [1.34, 1.44] | 1.29 [1.23, 1.37] | 1.42 [1.28, 1.59] | 0.484 [0.447, 0.526] | 255 |
| same | 8 | 90 | 3.2 [2.65, 3.81] | 2.1 [1.8, 2.49] | 1.57 [1.32, 1.86] | 2.93 [2.34, 3.67] | 0.229 [0.197, 0.259] | 55.5 |
| same | 8 | 95 | 2.35 [2.02, 2.73] | 1.75 [1.58, 1.95] | 1.54 [1.32, 1.84] | 2.23 [1.85, 2.68] | 0.303 [0.272, 0.331] | 101 |
| same | 8 | 99 | 1.58 [1.43, 1.74] | 1.33 [1.27, 1.4] | 1.32 [1.24, 1.4] | 1.52 [1.35, 1.71] | 0.476 [0.447, 0.505] | 230 |

(b) Different - same, paired within block (mean log ratio [95% CI]; > 0 = different-sense delta more enriched than the context-only control):

| statistic | 90 | 95 | 99 |
|---|---|---|---|
| log enr own | -0.0975 [-0.401, 0.271] | -0.0216 [-0.279, 0.281] | -0.0282 [-0.204, 0.164] |
| log enr cross | 0.0106 [-0.151, 0.169] | 0.0453 [-0.0141, 0.11] | 0.0398 [-0.00368, 0.0826] |
| log enr mis | 0.0237 [-0.208, 0.293] | -0.0663 [-0.293, 0.169] | -0.0156 [-0.111, 0.0921] |
| log enr pca | -0.181 [-0.381, 0.0772] | -0.0612 [-0.242, 0.172] | -0.0705 [-0.204, 0.102] |
| log q own / q cross | -0.282 [-0.758, 0.167] / 0.315 [-0.114, 0.788] | | |
| log vis/PCA (95) | 0.0396 [-0.184, 0.294] | | |
| delta norm (diff - same) | 0.517 [-0.153, 1.18] | | |
| cos(h_A, h_B) (diff - same) | -0.0992 [-0.23, 0.0398] | | |

(c) Rank-free Fisher-weighted size q (1 = average direction), (d) own fraction / PCA fraction, and size of delta:

| label | q own | q cross | q mis | vis/PCA 95 | ||delta|| | ||delta|| / ||h|| | cos(h_A, h_B) |
|---|---|---|---|---|---|---|---|
| diff | 3.32 [2.29, 4.71] | 2.7 [1.84, 4.18] | 1.3 [1.07, 1.56] | 1.1 [0.959, 1.25] | 2.96 [2.63, 3.26] | 0.858 [0.762, 0.944] | 0.624 [0.553, 0.701] |
| same | 4.4 [3.13, 6.27] | 1.97 [1.78, 2.18] | 2.03 [1.56, 2.66] | 1.06 [0.866, 1.26] | 2.44 [1.9, 2.93] | 0.715 [0.56, 0.852] | 0.723 [0.63, 0.822] |

Position control: enrichment at 95% by |position difference| (tokens):

| abs dpos | own diff | own same | cross diff | cross same |
|---|---|---|---|---|
| 0-2 | 2.3 [1.73, 3.53] | 2.36 [1.92, 2.89] | 1.82 [1.64, 1.96] | 1.68 [1.5, 1.95] |
| 3-5 | 2.3 [1.87, 2.84] | 2.33 (n=2, no CI) | 1.83 [1.65, 2.1] | 1.96 (n=2, no CI) |
| 6-10 | – | – | – | – |
| 11-inf | – | – | – | – |

OLS of log enrichment (own, 95%), n = 16, cluster bootstrap over blocks (not estimable = no variation in the sample; [k/B] = replicates in which the term varied): intercept 1.11 [0.858, 1.37]; different_sense 0.085 [-0.228, 0.274]; log1p_abs_dpos -0.0299 [-0.193, 0.18]; same_surface -0.368 [-0.547, -0.0775] [1989/2000]; multi_piece not estimable

OLS of log enrichment (cross, 95%), n = 16, cluster bootstrap over blocks (not estimable = no variation in the sample; [k/B] = replicates in which the term varied): intercept 0.51 [0.405, 0.783]; different_sense 0.0038 [-0.114, 0.171]; log1p_abs_dpos 0.109 [-0.0359, 0.235]; same_surface -0.0476 [-0.267, 0.0917] [1989/2000]; multi_piece not estimable

Strata (95%, geometric mean enrichment):

| stratum | own diff | own same | cross diff | cross same |
|---|---|---|---|---|
| no_copy | 3.1 (n=1, no CI) | 2.01 (n=2, no CI) | 1.81 (n=1, no CI) | 1.62 (n=2, no CI) |
| any_copy | 2.21 [1.85, 2.73] | 2.48 [2.19, 2.91] | 1.83 [1.67, 2.04] | 1.79 [1.6, 2.03] |
| same_surface | 2.17 [1.83, 2.59] | 2.1 [1.77, 2.4] | 1.86 [1.7, 2.05] | 1.65 [1.47, 1.85] |
| diff_surface | 3.53 (n=1, no CI) | 2.85 [2.48, 3.52] | 1.64 (n=1, no CI) | 1.91 [1.55, 2.35] |
| single_piece | 2.3 [1.91, 2.76] | 2.35 [2.02, 2.73] | 1.83 [1.69, 2] | 1.75 [1.58, 1.95] |

Secondary, mean over pieces (multi-piece pairs only; subspace = sum over pieces):

| label | own 95 | cross 95 |
|---|---|---|
| diff | – | – |
| same | – | – |

## Shuffled context vs WiC context (same blocks; mean log(own enr 95 WiC / shuffled))

| task | diff | same |
|---|---|---|
| paraphrase_reword | 0.00665 [-0.121, 0.136] | 0.0391 [-0.0686, 0.153] |

## Within-type contextual variation

Same word in two sentences vs a matched reference (the same first occurrence paired with a different word at the nearest position of the second sentence). `cross` for within-type pairs = subspaces of up to two further occurrences of the word; for references = one further occurrence of each word.

| source | n pairs (with ref) | types | kind | own 90 | own 95 | own 99 | cross 95 | PCA 95 | q own | q cross | ||delta|| | cos | mean abs dpos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wic/paraphrase_alt | 32 (5) | 8 | within | 2.99 [2.7, 3.32] | 2.21 [2.04, 2.38] | 1.42 [1.34, 1.49] | 1.87 [1.75, 2.03] | 1.96 [1.65, 2.28] | 3.79 [3.26, 4.35] | 2.75 [2.36, 3.17] | 2.81 [2.44, 3.19] | 0.605 [0.517, 0.693] | 2.38 [1.81, 2.88] |
| wic/paraphrase_alt | 32 (5) | 8 | reference | 3.44 [3.3, 3.76] | 2.37 [2.2, 2.52] | 1.51 [1.41, 1.62] | 2.47 [2.08, 3.8] | 2.6 [1.13, 3.64] | 9.43 [6.29, 16.2] | 8.42 [6.02, 12.3] | 4.06 [3.29, 4.61] | 0.288 [0.159, 0.454] | 3.4 [0.5, 8] |
| wic/paraphrase_alt | | | within - ref (mean log) | -0.145 [-0.534, -0.0136] | -0.107 [-0.398, 0.0306] | -0.0996 [-0.232, -0.00878] | -0.427 [-0.794, -0.27] | | -0.846 [-1.61, -0.102] | -1.19 [-2.11, -0.655] | | | |
| wic/paraphrase_reword | 400 (232) | 100 | within | 2.97 [2.86, 3.08] | 2.2 [2.13, 2.26] | 1.41 [1.38, 1.43] | 1.79 [1.75, 1.85] | 2.83 [2.74, 2.93] | 4.32 [4.05, 4.61] | 2.73 [2.55, 2.92] | 2.98 [2.89, 3.08] | 0.594 [0.572, 0.615] | 2.68 [2.38, 2.98] |
| wic/paraphrase_reword | 400 (232) | 100 | reference | 3.82 [3.65, 4] | 2.63 [2.53, 2.72] | 1.55 [1.51, 1.58] | 2.24 [2.17, 2.31] | 3.26 [3.16, 3.36] | 8.16 [7.56, 8.8] | 5.24 [4.82, 5.71] | 4.26 [4.2, 4.33] | 0.211 [0.194, 0.227] | 3.33 [2.91, 3.76] |
| wic/paraphrase_reword | | | within - ref (mean log) | -0.253 [-0.3, -0.207] | -0.179 [-0.212, -0.146] | -0.0981 [-0.115, -0.0802] | -0.227 [-0.266, -0.189] | | -0.641 [-0.747, -0.537] | -0.641 [-0.757, -0.529] | | | |
| wic/translate_de | 80 (28) | 20 | within | 2.36 [2.17, 2.58] | 1.87 [1.77, 1.99] | 1.33 [1.29, 1.37] | 1.58 [1.5, 1.67] | 2.42 [2.25, 2.6] | 3.56 [2.92, 4.41] | 2.59 [2.09, 3.25] | 2.5 [2.31, 2.7] | 0.665 [0.609, 0.716] | 2.62 [2.12, 3.15] |
| wic/translate_de | 80 (28) | 20 | reference | 3.05 [2.79, 3.39] | 2.27 [2.13, 2.47] | 1.44 [1.39, 1.5] | 2.1 [2, 2.23] | 2.77 [2.66, 2.91] | 7.53 [6.53, 8.96] | 6.12 [5.23, 7.31] | 3.76 [3.61, 3.9] | 0.265 [0.223, 0.311] | 3 [1.81, 4.22] |
| wic/translate_de | | | within - ref (mean log) | -0.259 [-0.443, -0.121] | -0.202 [-0.317, -0.111] | -0.0824 [-0.126, -0.0411] | -0.29 [-0.391, -0.192] | | -0.529 [-0.933, -0.164] | -0.71 [-1.1, -0.343] | | | |
| s2/paraphrase_reword | 823 (811) | 449 | within | 3.32 [3.22, 3.43] | 2.33 [2.27, 2.39] | 1.4 [1.38, 1.42] | 1.8 [1.76, 1.85] | 2.33 [2.27, 2.38] | 6.88 [6.5, 7.27] | 2.6 [2.43, 2.78] | 3.16 [3.11, 3.21] | 0.565 [0.552, 0.578] | 11.2 [10.5, 11.9] |
| s2/paraphrase_reword | 823 (811) | 449 | reference | 4.18 [4.05, 4.31] | 2.75 [2.69, 2.82] | 1.53 [1.51, 1.55] | 2.17 [2.12, 2.22] | 2.78 [2.73, 2.84] | 13.6 [13, 14.2] | 5.54 [5.21, 5.88] | 4.44 [4.4, 4.47] | 0.161 [0.153, 0.169] | 11.1 [10.4, 11.7] |
| s2/paraphrase_reword | | | within - ref (mean log) | -0.231 [-0.259, -0.205] | -0.168 [-0.189, -0.147] | -0.0923 [-0.103, -0.0815] | -0.186 [-0.214, -0.156] | | -0.678 [-0.736, -0.623] | -0.755 [-0.845, -0.669] | | | |

## H4 — task dependence of the visible subspace at the same word

mean cos² = tr(P1 P2) / min(r1, r2) (1 = the smaller subspace lies inside the larger); random expectation max(r1, r2)/d; matched = leading min(r1, r2) eigenvectors of both. cos(h) = cosine of the encoder states at the word under the two prompts (the instruction is part of the encoder input, so the states differ; the comparison is at the same word, not the same state). Floors: `floor_K` = same task, K = 64 vs 128 (same states); `floor_template` = two paraphrase templates.

| comparison | kind | scope | n | mean cos² 95 | random 95 | enrichment 95 | matched mean cos² 95 | mean cos² 90 / 99 | top-1 cos 95 | cos(h) | median r1 / r2 (95) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| paraphrase_reword/K128 vs paraphrase_alt/K128 | floor_template | target | 32 | 0.661 [0.593, 0.724] | 0.0921 [0.08, 0.104] | 7.19 [6.05, 8.65] | 0.586 [0.514, 0.657] | 0.624 / 0.737 | 0.984 [0.978, 0.989] | 0.936 [0.921, 0.949] | 64 / 56 |
| paraphrase_reword/K128 vs paraphrase_alt/K128 | floor_template | target_no_copy | 11 | 0.65 [0.544, 0.735] | 0.0993 [0.0853, 0.115] | 6.44 [4.99, 8.05] | 0.586 [0.484, 0.674] | 0.622 / 0.725 | 0.985 [0.975, 0.992] | 0.935 [0.908, 0.953] | 70 / 62 |
| paraphrase_reword/K128 vs paraphrase_alt/K128 | floor_template | all_words | 228 | 0.691 [0.637, 0.73] | 0.0808 [0.0698, 0.094] | 9.13 [7.41, 10.9] | 0.61 [0.553, 0.654] | – / – | 0.987 [0.984, 0.99] | 0.943 [0.935, 0.948] | 56 / 46 |
| paraphrase_alt/K128 vs translate_de/K128 | cross_task | target | 32 | 0.395 [0.362, 0.437] | 0.128 [0.106, 0.156] | 3.2 [2.88, 3.56] | 0.28 [0.261, 0.298] | 0.306 / 0.568 | 0.934 [0.928, 0.94] | 0.816 [0.797, 0.834] | 56 / 86 |
| paraphrase_alt/K128 vs translate_de/K128 | cross_task | target_no_copy | 18 | 0.405 [0.367, 0.456] | 0.135 [0.115, 0.16] | 3.05 [2.85, 3.34] | 0.297 [0.274, 0.316] | 0.315 / 0.578 | 0.942 [0.933, 0.95] | 0.809 [0.775, 0.839] | 66 / 94 |
| paraphrase_alt/K128 vs translate_de/K128 | cross_task | all_words | 228 | 0.391 [0.368, 0.426] | 0.12 [0.103, 0.142] | 3.41 [3.11, 3.73] | 0.25 [0.237, 0.269] | – / – | 0.935 [0.93, 0.941] | 0.819 [0.812, 0.826] | 46 / 82 |
| paraphrase_reword/K128 vs translate_de/K128 | cross_task | target | 80 | 0.374 [0.352, 0.399] | 0.127 [0.115, 0.14] | 3.02 [2.83, 3.23] | 0.276 [0.261, 0.291] | 0.293 / 0.54 | 0.927 [0.92, 0.934] | 0.832 [0.82, 0.844] | 65 / 90 |
| paraphrase_reword/K128 vs translate_de/K128 | cross_task | target_no_copy | 40 | 0.37 [0.34, 0.402] | 0.137 [0.123, 0.153] | 2.74 [2.58, 2.92] | 0.274 [0.255, 0.296] | 0.286 / 0.539 | 0.926 [0.916, 0.935] | 0.826 [0.812, 0.838] | 70 / 96 |
| paraphrase_reword/K128 vs translate_de/K128 | cross_task | all_words | 600 | 0.371 [0.358, 0.386] | 0.124 [0.115, 0.133] | 3.11 [2.96, 3.28] | 0.26 [0.252, 0.269] | – / – | 0.936 [0.933, 0.94] | 0.825 [0.819, 0.83] | 56 / 87 |
| paraphrase_reword/K128 vs paraphrase_reword/K64 | floor_K | target | 32 | 0.992 [0.991, 0.993] | 0.0816 [0.0736, 0.0898] | 12.5 [11.3, 13.7] | 0.971 [0.966, 0.976] | 0.995 / 0.988 | 1 [1, 1] | 1 [1, 1] | 64 / 50 |
| paraphrase_reword/K128 vs paraphrase_reword/K64 | floor_K | target_no_copy | 16 | 0.993 [0.992, 0.994] | 0.0873 [0.0771, 0.0984] | 11.7 [10.3, 13.1] | 0.975 [0.971, 0.979] | 0.995 / 0.989 | 1 [1, 1] | 1 [1, 1] | 68 / 56 |
| paraphrase_reword/K128 vs paraphrase_reword/K64 | floor_K | all_words | 228 | 0.995 [0.993, 0.996] | 0.0747 [0.0663, 0.0834] | 14.6 [12.8, 16.6] | 0.979 [0.973, 0.983] | – / – | 1 [1, 1] | 1 [1, 1] | 56 / 47 |

Cross-task minus floor, paired on the same words (mean difference [95% CI]; < 0 = the subspaces differ more across tasks than within the floor):

| contrast | scope | n | mean cos² 95 | matched 95 | mean cos² 90 | mean cos² 99 | cos(h) |
|---|---|---|---|---|---|---|---|
| (paraphrase_reword/K128 vs translate_de/K128) - (paraphrase_reword/K128 vs paraphrase_alt/K128) | target | 32 | -0.28 [-0.373, -0.177] | -0.302 [-0.377, -0.226] | -0.328 [-0.436, -0.21] | -0.186 [-0.254, -0.108] | -0.112 [-0.128, -0.0973] |
| (paraphrase_reword/K128 vs translate_de/K128) - (paraphrase_reword/K128 vs paraphrase_alt/K128) | target_no_copy | 11 | -0.3 [-0.414, -0.151] | -0.306 [-0.39, -0.199] | -0.358 [-0.482, -0.199] | -0.207 [-0.295, -0.0874] | -0.112 [-0.137, -0.0899] |
| (paraphrase_reword/K128 vs translate_de/K128) - (paraphrase_reword/K128 vs paraphrase_alt/K128) | all_words | 228 | -0.321 [-0.374, -0.251] | -0.353 [-0.404, -0.287] | – | – | -0.124 [-0.132, -0.113] |
| (paraphrase_reword/K128 vs translate_de/K128) - (paraphrase_reword/K128 vs paraphrase_reword/K64) | target | 32 | -0.611 [-0.643, -0.574] | -0.687 [-0.714, -0.663] | -0.7 [-0.733, -0.665] | -0.437 [-0.461, -0.4] | -0.176 [-0.196, -0.156] |
| (paraphrase_reword/K128 vs translate_de/K128) - (paraphrase_reword/K128 vs paraphrase_reword/K64) | target_no_copy | 16 | -0.612 [-0.667, -0.564] | -0.7 [-0.728, -0.668] | -0.702 [-0.752, -0.657] | -0.437 [-0.49, -0.386] | -0.18 [-0.207, -0.152] |
| (paraphrase_reword/K128 vs translate_de/K128) - (paraphrase_reword/K128 vs paraphrase_reword/K64) | all_words | 228 | -0.625 [-0.646, -0.596] | -0.721 [-0.741, -0.699] | – | – | -0.181 [-0.188, -0.173] |

## Decision statistics (fixed in advance of the full run)

* **H3, literal criterion (a):** geometric-mean cross-fitted enrichment at 95% of different-sense delta (`cross`, row diff/95 in table (a) of `wic/paraphrase_reword/K128`). H3 as stated is falsified if its CI lies above 1. The in-sample `own` value is reported next to it.
* **H3, sense-specific (b):** paired different - same mean log enrichment (cross and own, 95%). Different-sense delta preferentially visible beyond context variation iff the CI lies above 0.
* **H3, rank-free (c):** q for different-sense delta vs 1 and the paired log q difference.
* **H3 (d):** enrichment relative to the PCA baseline (vis/PCA) and the `mis` floor, to separate Fisher-specific alignment from generic anisotropy.
* **H4:** mean cos² (95%) between task subspaces at the target, cross-task (paraphrase_reword vs translate_de) vs the template floor (paraphrase_reword vs paraphrase_alt), paired on the same words. H4's criterion ('principal angles near zero') is met (H4 falsified) if the cross-task mean cos² is not below the floor (paired CI includes 0 or lies above it); H4 is supported if the paired CI lies below 0 while the floor itself is well above the random expectation.
