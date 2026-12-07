# S1 — readout duality with untied embeddings (flan-t5-base, exploratory, milestone M1)

Spec: `flan-t5-codebook-geometry-spec.md` §2.4, §5 S1, §6 H1. Code: `codebook_geometry/experiments/s1_duality.py`,
`codebook_geometry/tasks.py`; tests `tests/test_cg_s1.py`, `tests/test_cg_tasks.py`.
Raw outputs: `runs/cg/s1/` (gitignored). The complete tables (every fit, every condition × stratum × reference,
reverse KLs, persistence, input geometry, random-init control) are in `report/cg/S1-results-tables.md`.

```
.venv/bin/python -m codebook_geometry.experiments.s1_duality            # all parts, defaults below
    [--model google/flan-t5-base] [--out runs/cg/s1] [--n-sentences 200] [--tasks paraphrase correct]
    [--parts copy s11 s12 control] [--min-count 5] [--r2-k 16] [--r2-mass 0.99] [--n-boot 1000]
```

Run: flan-t5-base, fp32, MPS, 1269 s wall in total (S1.2 forward 824 s) while two other agents shared the GPU.
`untied` check: checkpoint flag untied, E and W_U distinct tensors with different values (head scale 1).

Everything in sections 1–3 is measurement. Interpretation is only in section 4.

---

## 0. Paraphrase prompts and copying (spec §10, risk 7)

30 sentences (`load_sentences(30, seed=1)`), greedy decoding, word-level overlap (`tasks.lexical_overlap`).

| variant | template | exact copy | out-in-src | bigram out-in-src | frac bigram>0.9 | len ratio |
|---|---|---|---|---|---|---|
| plain (default `paraphrase`) | `Paraphrase the following sentence: {s}` | 0.83 | 0.99 | 0.97 | 0.97 | 0.97 |
| reword | `Rewrite the following sentence using different words: {s}` | 0.80 | 1.00 | 0.99 | 0.97 | 0.99 |
| same_meaning | `Write a sentence that means the same thing but uses different words: {s}` | 0.30 | 0.94 | 0.89 | 0.67 | 0.87 |
| another_way | `How would you say this in another way? {s}` | 0.73 | 0.96 | 0.94 | 0.87 | 0.96 |
| simpler | `Rephrase this sentence in simpler words: {s}` | 0.90 | 0.99 | 0.99 | 1.00 | 1.00 |
| **own_words** (`paraphrase_reword`) | `Express the same idea in your own words: {s}` | **0.20** | 0.79 | 0.64 | 0.30 | 0.77 |
| after_q | `{s}\n\nWhat is another way to say the sentence above, using different words?` | 0.87 | 1.00 | 0.99 | 1.00 | 0.99 |
| paraphrase_q | `{s}\n\nParaphrase the sentence above in different words.` | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 |
| correct | `Correct the sentence: {s}` | 0.67 | 0.95 | 0.89 | 0.73 | 0.76 |

- The plain prompt copies the source verbatim for 83% of sentences. `own_words` copies least (20%); its outputs read
  as fluent English but are often shorter and drop content (e.g. "Shy, stuttering Porky Pig first appeared in a
  cartoon in 1935." → "The pig was a cartoon character in the 1930s."). It is in `TEMPLATES["paraphrase_reword"]`; the default
  `paraphrase` key is unchanged. `same_meaning` is the next option (30% exact copies, keeps more content).
- In the S1.2 sample (200 sentences, plain prompt) the exact-copy rate was 0.75 for paraphrase and 0.46 for
  correct. **Correction on clean sentences misbehaves**: 27/200 outputs have fewer than 2 tokens (empty, "no", ".")
  and many are fragments ("Gary Chuang", "when they are not in the audience"). Only 173 sentences contribute S1.2 steps
  for `correct`.

---

## 1. S1.1 input–output correspondence, E ≈ W_U M

**Rows.** "all" = all 32,128 head rows (of which 28 lie beyond the 32,100-entry tokenizer). "freq" = tokens occurring
≥ 5 times in 20,000 FineWeb-Edu sentences (545,787 tokens; seed 12345, different from the S1.2 sample), minus pad/eos/unk:
10,861 rows that carry 96.2% of the token mass; 20,202 rows occur at least once. Row norms: E ≈ 267 (freq) / 300 (all), W_U ≈ 20 / 22, a ratio of about 13.

**Coordinates.** raw = E vs W_U. gain_out = E vs W_U·diag(g), where g is the decoder final-norm gain (mean 0.51, 5–95% range 0.33–0.79).
gain_both additionally uses E·diag(g_in), the first decoder block's self-attention pre-norm gain (mean 0.17).

Held-out R² (10% of rows held out; SST taken around the training mean). Baseline: permuted rows, mean of 3 permutations. The numbers below are for centred fits; uncentred fits are within 0.04 of them (see the full tables).

| rows | coords | orthogonal | scaled-orth | lstsq | perm (lstsq) | reverse W_U≈E N, lstsq |
|---|---|---|---|---|---|---|
| all | raw | 0.066 | 0.268 | **0.386** | −0.027 | 0.393 |
| all | gain_out | 0.031 | 0.265 | 0.386 | −0.027 | 0.407 |
| all | gain_both | 0.151 | 0.262 | 0.382 | −0.027 | – |
| freq | raw | 0.077 | 0.314 | **0.439** | −0.085 | 0.421 |
| freq | gain_out | 0.036 | 0.314 | 0.439 | −0.085 | 0.445 |
| freq | gain_both | 0.177 | 0.311 | 0.434 | −0.085 | – |
| random-init, all | raw | – | −0.019 (perm −0.019) | −0.027 (perm −0.027) | | |
| random-init, freq | raw | – | −0.056 (perm −0.055) | −0.085 (perm −0.084) | | |

Plain orthogonal Procrustes has no scale, so the ~13× norm ratio makes its R² near zero. In the reverse direction its R² is −170 to −1000. Scaled orthogonal is the meaningful rigid fit.

Map structure, `map_report(M)` (distances are relative to ‖M‖_F; freq rows, centred):

| coords | method | dist scaled-I | dist diagonal | dist orthogonal | dist scaled-orth | polar ‖R−I‖/√d | ‖Ω‖/‖S‖ | cond | tr(R) |
|---|---|---|---|---|---|---|---|---|---|
| raw | scaled-orth (s = 8.53) | 1.000 | 0.999 | 0.883 | 0 | 1.403 | 0.986 | 1 | 12.3 |
| raw | lstsq | 1.000 | 0.999 | 0.956 | 0.776 | 1.404 | 0.991 | 2.4e5 | – |
| gain_out | scaled-orth | 1.000 | 0.999 | 0.947 | 0 | 1.403 | 0.986 | 1 | 12.3 |
| gain_out | lstsq | 1.000 | 1.000 | 0.999 | 0.989 | 1.404 | 1.001 | 3.6e6 | – |
| gain_both | scaled-orth | 1.000 | 0.999 | 0.693 | 0 | 1.403 | 0.987 | 1 | 12.3 |
| random-init | scaled-orth / lstsq | 1.000 | 0.999 | – | – | 1.415 | ≈1.0 | – | – |

For reference: a Haar-random orthogonal R has ‖R−I‖/√d ≈ √2 = 1.414, tr R ~ N(0, 1), and ‖Ω‖/‖S‖ ≈ 1. Here tr(R) = identity_scale·d = 0.016·768 ≈ 12.3 (freq) and 0.018·768 ≈ 13.8 (all).
The lstsq spectrum: s_max ≈ 129, median ≈ 6.7, s_min ≈ 0.001 (raw, freq).

Row-wise cosine similarity (freq rows):

| comparison | mean | q05 | q50 | q95 |
|---|---|---|---|---|
| cos(e_u, w_u), raw | 0.032 | −0.034 | 0.033 | 0.096 |
| cos(e_u, w_π(u)), rows permuted | −0.005 | −0.065 | −0.005 | 0.056 |
| cos(e_u, w_u·g) (gain_out) | 0.025 | −0.037 | 0.025 | 0.087 |
| cos(e_u − μ, ê_u − μ), scaled-orth, held-out rows | 0.577 | 0.423 | 0.593 | 0.679 |
| cos(e_u − μ, ê_u − μ), lstsq, held-out rows | 0.676 | 0.520 | 0.687 | 0.778 |
| random-init: cos(e_u, w_u) / after lstsq (all rows) | 0.000 / 0.000 | | | |

---

## 2. S1.2 soft-input test

**Setup.** 200 sentences (`load_sentences(200, seed=0)`) under each of two prompts, `paraphrase` (plain) and `correct`.
Each output is the greedy decode (HF `generate`, KV cache, max 80 new tokens), then teacher-forced. Decoder position i
reads D_{≤i} and predicts q_i; y_i = argmax q_{i−1} held at every step (the `greedy_consistent` rate is 1.000).
At each position i ≥ 1, only the input embedding at i is replaced. Earlier inputs stay hard, and later inputs stay hard
for the persistence offsets +1..+3. Implementation: `decoder(inputs_embeds=…)`, with the hard prefix's self-attention
K/V reused from one cached pass. Both paths are tested to reproduce the id-based logits: exactly in fp64/fp32 for
`inputs_embeds = E[ids]`, and to 1e-12 for the prefix cache. Sanity check: the maximum KL(R1‖d) over all steps is 6.0e-7.

Conditions: (a) Eᵀp; (a) top-K renormalised mixtures for K = 4, 16 (K = 1 is the hard token d); (b) the mapped
mean parameter Mᵀ(η−μ_W)+μ_E with η = W_Uᵀp, using M from the freq/raw/centred lstsq fit (and, as a variant, the
scaled-orthogonal fit); (b′) the literal "M⁻¹" variant (η−μ_W)M⁻¹+μ_E; (c) z_{t−1}, the final decoder state after the final
norm (mean norm 12–15); (c′) z_{t−1} rescaled to the mean freq embedding-row norm (267.2); (d) the hard greedy token;
(e) E[u] for u ~ p_{t−1}; (f) a uniformly random frequent token; (g) the unigram-frequency-weighted mean embedding.
References: R1 is the next-step distribution given the hard token. R2 is Σ_u p̃(u)·p(·|prefix, u) over the top tokens of
p_{t−1}, taken until 0.99 mass or k = 16 and renormalised.
CIs are 95% percentile cluster bootstraps over sentences (1000 replicates; `cluster_mean_ci`, the same draws as
`stats.bootstrap_ci(groups=…)`, which a test checks).

**Strata (entropy H of p_{t−1}, terciles within task).** Most steps are near-deterministic. H < 0.1 nats at 59% of
paraphrase steps and 81% of correct steps. T1 and T2 are therefore uninformative by construction: a soft input equals the hard one there.

| task | stratum | steps | sentences | H range (nats) | mean p_max | R2 k | R2 mass covered | KL(R1‖R2) |
|---|---|---|---|---|---|---|---|---|
| paraphrase | all | 5006 | 200 | 0–5.80 | 0.942 | 4.3 | 0.987 | 0.045 |
| paraphrase | T3 | 1669 | 200 | 0.15–5.80 | 0.835 | 10.5 | 0.969 | 0.133 |
| paraphrase | top 10% | 501 | 188 | 0.81–5.80 | 0.616 | 15.7 | 0.920 | 0.341 |
| correct | all | 3127 | 173 | 0–7.32 | 0.940 | 2.8 | 0.976 | 0.055 |
| correct | T3 | 1042 | 173 | 0.02–7.32 | 0.820 | 6.3 | 0.930 | 0.165 |
| correct | top 10% | 313 | 155 | 0.60–7.32 | 0.457 | 15.3 | 0.780 | 0.519 |

(T1/T2: H ≤ 0.15 for paraphrase and ≤ 0.02 for correct, mean p_max ≥ 0.99, k ≈ 1.)

### KL(R1 ‖ soft), nats, offset 0 — mean [95% CI]

| condition | paraphrase all | paraphrase T3 | paraphrase top10 | correct all | correct T3 | correct top10 |
|---|---|---|---|---|---|---|
| (d) hard token | 0 | 0 | 0 | 0 | 0 | 0 |
| (a) Eᵀp | 0.050 [0.031, 0.076] | 0.151 [0.094, 0.222] | 0.480 [0.309, 0.662] | 0.129 [0.081, 0.183] | 0.386 [0.251, 0.528] | 1.285 [0.942, 1.626] |
| (a) top-4 | 0.037 [0.021, 0.058] | 0.111 [0.064, 0.170] | 0.347 [0.195, 0.514] | 0.065 [0.037, 0.100] | 0.194 [0.114, 0.295] | 0.647 [0.422, 0.885] |
| (a) top-16 | 0.042 [0.024, 0.066] | 0.127 [0.074, 0.194] | 0.402 [0.231, 0.594] | 0.089 [0.053, 0.136] | 0.267 [0.165, 0.394] | 0.890 [0.591, 1.183] |
| (b) mapped η, lstsq | 0.267 [0.228, 0.311] | 0.535 [0.449, 0.644] | 1.051 [0.813, 1.283] | 0.342 [0.281, 0.410] | 0.687 [0.537, 0.854] | 1.834 [1.460, 2.210] |
| (b) mapped η, scaled-orth | 0.409 [0.364, 0.458] | 0.743 [0.639, 0.860] | 1.380 [1.137, 1.632] | 0.528 [0.454, 0.601] | 0.982 [0.828, 1.160] | 2.523 [2.154, 2.884] |
| (b′) literal M⁻¹ | 4.621 [4.497, 4.738] | 4.850 [4.670, 5.043] | 5.185 [4.867, 5.508] | 5.371 [5.215, 5.526] | 5.361 [5.151, 5.576] | 5.902 [5.445, 6.399] |
| (c) z_{t−1} raw | 3.535 [3.440, 3.632] | 3.574 [3.432, 3.731] | 3.957 [3.685, 4.241] | 4.164 [4.037, 4.285] | 4.053 [3.874, 4.230] | 4.755 [4.419, 5.136] |
| (c′) z_{t−1} rescaled | 3.444 [3.352, 3.534] | 3.571 [3.431, 3.713] | 4.001 [3.706, 4.286] | 4.217 [4.093, 4.333] | 4.225 [4.046, 4.412] | 5.179 [4.827, 5.608] |
| (e) E[u], u~p | 0.440 [0.367, 0.524] | 1.282 [1.079, 1.490] | 2.894 [2.423, 3.365] | 0.405 [0.320, 0.513] | 1.194 [0.962, 1.470] | 3.611 [3.042, 4.215] |
| (f) random freq token | 5.412 [5.304, 5.517] | 5.867 [5.663, 6.070] | 6.208 [5.907, 6.529] | 6.181 [6.030, 6.343] | 6.225 [5.974, 6.462] | 7.084 [6.629, 7.554] |
| (g) unigram mean | 3.261 [3.156, 3.358] | 3.399 [3.254, 3.551] | 3.914 [3.636, 4.222] | 3.576 [3.456, 3.687] | 3.697 [3.533, 3.859] | 4.497 [4.119, 4.916] |

### KL(R2 ‖ soft), nats, offset 0 — mean [95% CI]

| condition | paraphrase all | paraphrase T3 | paraphrase top10 | correct all | correct T3 | correct top10 |
|---|---|---|---|---|---|---|
| (d) hard token | 0.300 [0.264, 0.342] | 0.886 [0.806, 0.977] | 2.158 [1.994, 2.320] | 0.323 [0.267, 0.389] | 0.970 [0.842, 1.113] | 2.920 [2.640, 3.226] |
| (a) Eᵀp | 0.269 [0.239, 0.305] | 0.793 [0.727, 0.862] | 1.862 [1.732, 1.993] | 0.269 [0.225, 0.320] | 0.809 [0.710, 0.917] | 2.385 [2.158, 2.636] |
| (a) top-4 | 0.275 [0.243, 0.312] | 0.810 [0.741, 0.886] | 1.920 [1.780, 2.060] | 0.287 [0.240, 0.342] | 0.861 [0.755, 0.978] | 2.561 [2.318, 2.859] |
| (a) top-16 | 0.270 [0.240, 0.306] | 0.797 [0.731, 0.866] | 1.876 [1.741, 2.010] | 0.276 [0.230, 0.328] | 0.827 [0.725, 0.941] | 2.447 [2.203, 2.715] |
| (b) mapped η, lstsq | 0.408 [0.370, 0.448] | 0.947 [0.875, 1.029] | 1.845 [1.704, 1.983] | 0.413 [0.361, 0.468] | 0.900 [0.804, 1.012] | 2.269 [2.055, 2.510] |
| (b) mapped η, scaled-orth | 0.483 [0.441, 0.525] | 0.956 [0.878, 1.044] | 1.711 [1.576, 1.857] | 0.526 [0.466, 0.586] | 0.975 [0.868, 1.086] | 2.303 [2.085, 2.536] |
| (b′) literal M⁻¹ | 4.491 [4.363, 4.610] | 4.469 [4.289, 4.656] | 4.357 [4.077, 4.644] | 5.208 [5.050, 5.366] | 4.872 [4.645, 5.088] | 4.459 [4.077, 4.893] |
| (c) z_{t−1} raw | 3.437 [3.340, 3.537] | 3.287 [3.159, 3.434] | 3.299 [3.066, 3.530] | 4.026 [3.891, 4.157] | 3.637 [3.452, 3.824] | 3.513 [3.256, 3.811] |
| (c′) z_{t−1} rescaled | 3.336 [3.245, 3.426] | 3.257 [3.130, 3.385] | 3.301 [3.076, 3.540] | 4.075 [3.946, 4.195] | 3.800 [3.624, 3.975] | 3.914 [3.621, 4.253] |
| (e) E[u], u~p | 0.537 [0.471, 0.609] | 1.559 [1.396, 1.723] | 3.282 [2.980, 3.604] | 0.421 [0.348, 0.511] | 1.241 [1.075, 1.438] | 3.515 [3.130, 3.945] |
| (f) random freq token | 5.282 [5.175, 5.390] | 5.487 [5.287, 5.680] | 5.383 [5.109, 5.665] | 6.025 [5.873, 6.183] | 5.760 [5.527, 5.992] | 5.703 [5.336, 6.105] |
| (g) unigram mean | 3.165 [3.061, 3.264] | 3.118 [2.982, 3.259] | 3.258 [3.034, 3.499] | 3.452 [3.330, 3.567] | 3.325 [3.152, 3.500] | 3.361 [3.068, 3.699] |

The reverse directions, KL(soft‖R1) and KL(soft‖R2), give the same ordering. There (c), (c′) and (g) reach 7–15 nats because
they put mass where the reference has almost none (full tables). Top-1 agreement with R1, paraphrase / correct, all
steps: (a) 0.988 / 0.975; (b) 0.942 / 0.932; (c) 0.213 / 0.221; (c′) 0.218 / 0.195; (g) 0.275 / 0.279; (f) 0.137 / 0.121.

The distributions are heavy-tailed. Medians in the top-10% stratum, paraphrase (correct): KL(R1‖a) 0.001 (0.008),
KL(R1‖b) 0.013 (0.134), KL(R1‖c) 3.39 (4.38); KL(R2‖d) 1.65 (2.49), KL(R2‖a) 1.43 (1.99), KL(R2‖b) 1.27 (1.86).

### Paired differences, KL(cond) − KL(a), offset 0 — mean [95% CI], share of steps where cond is worse

| task | stratum | (b) vs R1 | (c) vs R1 | (c′) vs R1 | (b) vs R2 | (c) vs R2 |
|---|---|---|---|---|---|---|
| paraphrase | all | +0.217 [0.185, 0.254], 0.99 | +3.485 [3.387, 3.585], 0.99 | +3.394 [3.301, 3.485] | +0.139 [0.112, 0.170], 0.77 | +3.168 [3.052, 3.281] |
| paraphrase | T3 | +0.384 [0.320, 0.464] | +3.423 [3.273, 3.582] | +3.420 [3.276, 3.569] | +0.155 [0.108, 0.206], 0.43 | +2.495 [2.356, 2.651] |
| paraphrase | top10 | +0.571 [0.409, 0.726] | +3.476 [3.147, 3.819] | +3.521 [3.190, 3.878] | −0.016 [−0.087, 0.046], 0.35 | +1.438 [1.193, 1.690], 0.72 |
| correct | all | +0.214 [0.179, 0.250] | +4.035 [3.889, 4.175] | +4.088 [3.950, 4.219] | +0.144 [0.110, 0.177] | +3.756 [3.597, 3.906] |
| correct | T3 | +0.300 [0.231, 0.382] | +3.667 [3.432, 3.904] | +3.839 [3.612, 4.062] | +0.091 [0.034, 0.153], 0.64 | +2.828 [2.594, 3.045] |
| correct | top10 | +0.549 [0.375, 0.760] | +3.470 [2.969, 4.045] | +3.894 [3.382, 4.507] | −0.117 [−0.220, −0.014], 0.42 | +1.128 [0.864, 1.448], 0.65 |

### Persistence, KL(R1 ‖ soft) at offsets +0..+3 (stratum T3), later inputs hard

| condition | paraphrase +0 / +1 / +2 / +3 | correct +0 / +1 / +2 / +3 |
|---|---|---|
| (a) Eᵀp | 0.151 / 0.021 / 0.013 / 0.007 | 0.386 / 0.075 / 0.021 / 0.005 |
| (b) mapped η | 0.535 / 0.051 / 0.022 / 0.011 | 0.687 / 0.121 / 0.040 / 0.011 |
| (c) z raw | 3.574 / 0.338 / 0.108 / 0.049 | 4.053 / 0.528 / 0.160 / 0.059 |
| (g) unigram mean | 3.399 / 0.333 / 0.113 / 0.052 | 3.697 / 0.507 / 0.140 / 0.055 |
| (f) random token | 5.867 / 0.993 / 0.270 / 0.120 | 6.225 / 1.340 / 0.412 / 0.167 |

### Input geometry (paraphrase; correct is similar: (c) mean norm 14.6, cos values within 0.04)

| condition | mean norm | mean cos with (a) |
|---|---|---|
| (d) hard token | 200.4 | 0.990 |
| (a) Eᵀp | 192.0 | 1 |
| (b) mapped η, lstsq | 143.1 | 0.680 |
| (b) scaled-orth | 135.8 | 0.561 |
| (b′) M⁻¹ | 722.6 | 0.023 |
| (c) z raw / (c′) rescaled | 12.1 / 267.2 | 0.014 |
| (g) unigram mean | 34.4 | 0.211 |

The random-init control was not run for S1.2. Its lm_head is independent of E, so the "mapped mean parameter" has
nothing to map: R² ≈ permuted, as section 1 shows. Its predictions are near-uniform (spec §3), so there are no
low- and high-entropy strata to compare. The comparison would carry no information about H1.

---

## 3. Bugs and implementation notes

- No bugs found in `pairing.py`, `models.py` or `stats.py`. No existing module was edited.
- `readout_geometry.data.DEFAULT_DATA_DIR = "data/rg"` is cwd-relative. Calling `english_sentences` from another
  directory silently rebuilds the 50k cache from the network. This happened once in my scratch directory, and I deleted the copy.
  `codebook_geometry.tasks` uses an absolute repo path and reads the existing file, so it does not hit this.
- transformers 5.26: `T5Stack.forward` takes `inputs_embeds` and does not scale them. The `past_key_values=` argument is
  deprecated in favour of `cache=`, which the code uses.
- `CodebookModel.greedy` has no KV cache and is about 10× slower than `generate` for 80-token outputs. S1 uses `generate` and
  re-verifies the greedy property under teacher forcing (100% consistent).

## 4. Interpretation (exploratory, flan-t5-base only)

**H1, as worded: "(c) is no worse than (a), or M is near the identity up to scale" → falsified.** Neither clause holds.

1. (c) is much worse than (a): +3.4 to +4.1 nats against R1 at every stratum, with CIs far from 0. The rescaled latent (c′)
   is just as bad, so the gap is not a norm mismatch. Its top-1 agreement (~0.21) is below that of the
   uninformative unigram-mean embedding (g) (~0.28), and its KL is 0.2–0.6 nats higher than (g)'s. The decoder treats its own last state, fed back as an
   input, roughly like a content-free input. cos(z, Eᵀp) ≈ 0.01.
2. M is not near a scaled identity. dist_scaled_identity = 1.000 and dist_diagonal ≈ 1 for every fit type, row subset
   and coordinate choice, including the raw, gain-folded (W_U·diag g) and both-gains-folded fits. The polar factor's
   distance from I (1.40) is the value expected for a random rotation. There is a small identity component: tr R ≈ 12–14 where a random rotation gives O(1), and raw cos(e_u, w_u) has mean 0.03 against −0.005 for permuted rows.
   It is a negligible share of ‖M‖.

**What the data do not support as strongly:**
- The input–output correspondence is only partial. The best linear map explains 44% of held-out variance in E (freq
  rows; 39% on all rows); a rigid scaled rotation explains 31%. Both are well above the permuted (≈ −0.03 to −0.09) and
  random-init (≈ permuted) baselines. The fits are symmetric (reverse R² is similar), and the lstsq map is badly
  conditioned (cond ~10⁵–10⁶).
- "The mean parameter is the in-distribution soft input." The mapped mean parameter (b) is far better than (c), (g)
  and (f), with 94% top-1 agreement. It is still consistently worse than the input-space mixture (a) against R1
  (+0.2 to +0.6 nats). Against the expected-over-tokens reference R2 at the highest-entropy steps, (b) is
  indistinguishable from (a) (paraphrase) or slightly better (correct, −0.12 [−0.22, −0.01]). Since (b) is a lossy
  linear reconstruction of (a) (cos ≈ 0.68), the result mainly says that the decoder's first layer tolerates sizeable
  perturbations inside the embedding span, but not inputs outside it.
- Neither soft input reproduces R2. At high-entropy steps KL(R2‖a) is 1.9–2.4 nats, only somewhat below KL(R2‖hard
  token). Mixing in input space is not the same as mixing over continuations. Hardening (top-K with smaller K) moves the
  prediction toward the hard-token reference R1, monotonically in K.
- Perturbations decay quickly. With later inputs hard, KL against R1 drops 5–10× from offset +0 to +1 for all conditions, and keeps falling more slowly after that.

**Caveats.** 59–81% of steps are near-deterministic (H < 0.1 nats). The unstratified means are dominated by
whatever a condition does to a confident prediction (e.g. (b)'s fit residual), so the T3/top-10% columns are the
relevant ones. The correction task on clean text produces many degenerate outputs. The paraphrase outputs are 75%
verbatim copies, so most steps are copy steps.

## 5. Spec problems

1. **"M⁻¹-mapped"** (S1.2 b). With the spec's own fit E ≈ W_U M, the map from mean-parameter space to input space is
   η ↦ Mᵀ(η−μ_W)+μ_E (`pairing.eta_to_input`), not M⁻¹. The literal M⁻¹ variant (b′) is catastrophic (4.5–5.4 nats;
   norm 720 against 200 for embeddings) because the lstsq M is ill-conditioned. These coincide only for an orthogonal M.
2. **Orthogonal Procrustes without scale** (S1.1) cannot fit E to W_U, whose row norms differ by about 13×. A scaled-orthogonal
   fit is needed and has been added.
3. **"Instead of the sampled token"** (S1.2) conflicts with greedy decoding and teacher forcing. With greedy outputs, (a) and (d) coincide
   wherever p is peaked, which is most steps, so results need entropy stratification (done here).
4. The §5 question line calls (a) "the mean parameter". (a) is the input-space mixture Eᵀp; the mean parameter is
   η = W_Uᵀp, which is (b). H1's statement and falsification criterion compare (c) with (a), not with (b).
5. "Near the identity up to scale" is basis-dependent. E and W_U meet in the residual-stream basis only through
   per-coordinate RMSNorm gains, which is why gain-folded variants are reported. The criterion also fails in those variants.
6. H1's first falsification clause is lenient. (c) fails it decisively, but beating (c) says little about duality,
   because (c) performs like an uninformative input.
7. The "Correct the sentence:" task on clean sentences gives degenerate outputs. It should be run on the noisy
   inputs of §4 (a later milestone) before it is used as a task contrast.
