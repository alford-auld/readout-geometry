# S2: what the output reads from the encoder (flan-t5-base), milestone M2

Status: exploratory, complete. Task `paraphrase_reword`, K = 128, greedy output with teacher forcing. Data:
- main set: n = 300 sentences (74 of them exact copies of the source);
- random-init control: 24 sentences;
- K sweep (64/128/256): 10 sentences;
- per-layer pull-back (layers 0/6/11): 40 sentences.

Every number below comes from `report/cg/S2-results-tables.md` (cited as "Tables §X") or `runs/cg/s2/s2_paraphrase_reword.json`. Values are given as mean [95% CI, bootstrap clustered by sentence] at sentence positions unless stated otherwise.

## Summary

- **"The output uses a low-rank part" holds for the participation ratio and the 95% rank, not for the support.**
  - Of d = 768 dimensions, the accumulated Fisher about each source token has:
    - participation ratio (PR) 7.5 [7.2, 7.9];
    - r95 = 66 [63, 70];
    - r99 = 177;
    - r99.9 = 391 [384, 399];
    - numerical rank 682 (0.89 of the rank ceiling).
  - Relative to an isotropic null with the same factor rows and row norms, PR is 0.233 [0.217, 0.247] of the null value.
  - Clause 1 of the falsification rule ("effective rank comparable to d") is therefore **not met** for PR and r95.
  - The 99.9% support covers half of d, so "low rank" means **concentrated**, not **confined**.
- **K truncation biases the ranks downward.**
  - From K = 64 to 128 to 256, r95 grows by about 10–16% per doubling, while PR changes by only 3–4%.
  - Extrapolating to ε → 0 raises r95 by about ×1.31, r99 and r99.9 by about ×1.35, and PR by ×1.09.
  - Even at r95 ≈ 0.11·d after extrapolation, the clause-1 conclusion does not change.
  - r99 and r99.9 at K = 128 are lower bounds, not estimates.
- **The random-init control is formally passed but uninformative.**
  - Random init has r95 = 17, against 70 for the trained model on the same 24 sentences and outputs.
  - The cumulative spectra differ by up to 0.18, so clause 2 ("spectrum matches a random-init control") is not met.
  - However, the random model's softmax is close to one-hot: exp(H) = 1.44 effective tokens per step, against 22.9 for the trained model. Its Fisher gains about 0.73 visible dimensions per output step (r95/T).
  - Its low rank is therefore a property of Cov_p, not of the encoder geometry. It cannot tell us whether low rank comes from training.
- **"The unused part is structured" was not tested.** What was measured concerns the *visible* part:
  - The visible subspace captures more state variance than a random subspace of the same size: enrichment 2.17 at 95%.
  - It shares one global direction across positions: the top Fisher eigenvector has 22% of its second moment on one axis.
  - It is more similar for the same token across sentences than for different tokens: subspace-overlap enrichment 2.91 vs 2.17, against a Haar baseline of 1.
  - The invisible complement still holds 81% of the centred state variance. None of the statistics probes what that variance encodes.
- **Verdict on H2:** the low-rank half is supported, with the qualifications above (concentration rather than support; K bias). The random-init comparison should not count as evidence either way. The "structured" half is untested.

## Measurements

### A. Rank per position type (Tables §A)

| positions | PR | r95 | r99 | r99.9 | nrank / ceiling | λ₁/tr |
|---|---|---|---|---|---|---|
| sentence (7829 positions) | 7.5 [7.2, 7.9] | 66.3 [63.4, 69.6] | 176.5 | 391.3 | 0.891 | 0.402 |
| instruction prefix (2700) | 9.1 | 66.6 | 170.9 | 379.0 | 0.895 | 0.337 |
| EOS (300) | 23.4 | 148.3 | 306.0 | 535.4 | 0.994 | 0.176 |

- **Definitions:**
  - Ceiling = min(T(K−1), d). It is below d for 2% of positions (outputs with T < 7).
  - nrank = #{λ > 10⁻⁶ λ₁}.
  - r99.9 is the "visible at all" measure.
- **Dropped mass:** ε has mean 0.0325, median 0.0046 and maximum 0.58. 19.8% of 6519 steps have ε > 0.05.
- **Greedy re-check:** 1.000 under teacher forcing.
- **Exact-copy sentences** (Tables §A strata) have lower rank than the others: r95 49 vs 72, PR 5.7 vs 8.1.

### Rank growth with output steps (Tables §A, partial sums for the first 60 sentences)

| t | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| r95 | 30.2 | 37.8 | 48.1 | 59.9 | 67.9 |
| PR | 4.8 | 5.6 | 6.6 | 7.4 | 7.7 |

- r95 is still growing at t = 16.
- The t = 32 row (n = 7, r95 58) is selected on long outputs; I don't interpret it.
- Across sentences, corr(log T, r95) = −0.11: total output length does not predict rank.

### K sweep (Tables §A "K sweep" and "K-sweep extrapolation"; 10 sentences, identical outputs)

| K | ε mean | PR | r95 | r99 | r99.9 |
|---|---|---|---|---|---|
| 64 | 0.069 | 8.1 | 68.9 | 169.5 | 354.9 |
| 128 | 0.050 | 8.4 | 79.4 | 200.4 | 424.5 |
| 256 | 0.034 | 8.7 | 87.7 | 222.8 | 467.8 |

- **Extrapolation:** a per-sentence linear fit of each statistic against ε, extrapolated to ε = 0. This is a heuristic.
  - Ratios of the extrapolated value to the K = 128 value: PR ×1.09, r95 ×1.31, r99 ×1.35, r99.9 ×1.35.
  - The nrank extrapolation reaches 831 > d, so the linear form is invalid for the tail.
- **Effect on the main set:** applying these ratios gives r95 ≈ 87 (0.11 d) and PR ≈ 8.2.
- **The sweep sentences are not representative:** their ε is 0.050 vs 0.0325 in the main set, and their r95 is 79 vs 66. The ratios are therefore probably conservative (too large) for the main set.

### B. Controls (Tables §B)

- **Isotropic null** (600 positions; the analytic PR equals the simulated one):

| | observed | isotropic null |
|---|---|---|
| PR | 7.2 | 31.1 |
| r95 | 63 | 238 |
| r99.9 | 384 | 664 |

  Observed PR / null PR = 0.233 [0.217, 0.247].
- **Random init vs trained** on the same 24 sentences and outputs:
  - Ranks: r95 17.2 vs 70.5; PR 10.6 vs 7.6; r99.9 48 vs 404.
  - Paired difference, trained − random: r95 +53 [44, 64].
  - Covered mass 1 − ε: 1.0000 vs 0.9675.
- **Why random init is low-rank:**

| | exp(H) per step | entropy | r95/T | corr(T, r95) |
|---|---|---|---|---|
| random init | 1.44 [1.36, 1.52] | 0.28 nats | 0.73 | 0.73 |
| trained | 22.9 [13.2, 36.4] | 1.59 nats | 3.89 | −0.17 |

  - The random-init Fisher adds less than one visible direction per output step, and its rank tracks T.
  - This is what a near-rank-1 Cov_p per step produces. I report exp(H) rather than the rank of Cov_p itself; computing the head-space Cov_p rank would need a model forward pass.
- **Normalised cumulative spectrum** (share of the trace in the top r eigenvalues):

| r | 1 | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| trained | 0.40 | 0.67 | 0.77 | 0.85 | 0.93 |
| isotropic null | 0.19 | 0.42 | 0.53 | 0.63 | 0.76 |
| random init | 0.22 | 0.63 | 0.83 | 0.96 | 1.00 |

  - The trained spectrum has a heavier head than random init (λ₁ share 0.40 vs 0.22) but a longer tail.

### C. Covariates (Tables §C; sentence positions with an aligned word, n = 7829 in 300 sentences)

- **Raw means of r95:**
  - by part of speech:
    - determiners 106;
    - punctuation 92;
    - content words 53–61;
    - conjunctions 44;
  - frequency: top frequency quintile 101, other quintiles 52–63;
  - copying: word copied into the output 57, not copied 80;
  - sentences: exact-copy 49, other 71.
- **OLS on r95**, coefficient [cluster-bootstrap CI], pooled / with sentence fixed effects. Baseline category: a non-copied NOUN.
  - DET: +26.5 [21.9, 31.4] / +24.6 [20.9, 28.6].
  - Punctuation: +3.0 [−3.1, 9.6] pooled / +17.7 [13.1, 22.9] fixed effects. Punctuation is coded copied = 0, so the pooled term compares punctuation with non-copied nouns.
  - CONJ −27; ADP −18; PRON −16; PRT −13; ADV −14. All exclude 0 in both models.
  - log₁₀ frequency: +4.8 [3.7, 5.7] / +4.4 per decade.
  - Relative position: −6.4 / −8.3. Later tokens have slightly lower rank.
  - Copied word: −21.6 [−26.0, −16.7] pooled, but only −3.4 [−6.0, −0.7] within sentences. The copy effect is mostly a between-sentence effect.
  - Exact-copy sentence: −15.7 [−20.2, −11.9] (pooled only).
  - log T: +1.4 [−5.0, 7.6], not distinguishable from 0.
  - R² ≈ 0.21–0.23.
- **OLS on log trace:** a copied word has a *larger* trace (+0.50 pooled, +0.43 fixed effects) but a lower r95. The decoder reads copied words strongly, but along fewer directions.

### D. Structure (Tables §D; mean and PCA estimated on the other half of the sentences, split by sentence)

1. **Centred state variance inside the local visible subspace:**

| threshold | visible share | expected r/d | enrichment |
|---|---|---|---|
| 90% | 0.150 | 0.046 | 3.24 [3.06, 3.42] |
| 95% | 0.187 | 0.086 | 2.17 [2.06, 2.26] |
| 99% | 0.296 | 0.230 | 1.29 [1.25, 1.32] |

  - Removing the 9 outlier coordinates changes nothing: enrichment 3.29 / 2.19 / 1.29. This column was NaN at 90% and 99% in the previous version; it is now fixed.
  - The invisible complement holds 0.89 of its random-subspace share of the variance.
2. **Overlap of the 95% visible subspace with the state PCA subspace:**
   - top-10 PCs: 0.252 vs 0.086 expected, enrichment 2.92;
   - top-50 PCs: enrichment 2.32;
   - the 9 outlier coordinates: enrichment 0.98 [0.96, 1.00], i.e. ignored. Those coordinates carry only 4% of the energy in H, which is already final-normed.
3. **Similarity of 95% visible subspaces** (enrichment of tr(P₁P₂) over the Haar expectation):

| pairs | enrichment |
|---|---|
| within a sentence | 2.57 |
| within a sentence, adjacent positions | 2.85 |
| across sentences, same token | 2.91 [2.72, 3.13] |
| across sentences, different token | 2.17 [2.11, 2.23] |

   Mean cos² is 0.338 (same token) vs 0.243 (different token) vs a Haar baseline of 0.10.
4. **The top eigenvector v1 is partly a shared direction:**
   - Its second moment has a top eigenvalue of 0.220 [0.213, 0.227]; random unit vectors give 0.002.
   - |cos(v1, mean h)| = 0.222.
   - |cos(v1_a, v1_b)| across sentences = 0.197, against 0.029 for random directions.
   - This shared axis accounts for much of the 2.17 "different token" baseline in item 3.

### E. Per encoder layer (Tables §E; 40 sentences; the leaf is the input of block ℓ)

| leaf | PR | r95 | r99.9 |
|---|---|---|---|
| layer 0 (embeddings) | 7.1 | 35.8 [33.3, 38.9] | 241 |
| layer 6 | 8.3 | 49.4 | 319 |
| layer 11 | 8.6 | 69.3 | 396 |
| H, same sentences | 7.7 | 70.3 | 404 |

- r95 roughly doubles from the embeddings to H, while PR stays at 7–9.
- Traces are not comparable across layers, because the leaf scale differs (log₁₀ tr −3.0 / −4.3 / −5.0 vs +0.8 for H).
- **Budget fact:** the layer-0 pull-back with the MPS "replicate" strategy swapped for L ≥ 37 and took 400–1600 s per sentence, against about 60 s on CPU. The layer stage was finished on CPU; the "s/sentence" column (201 s for layer 0) mixes both devices.

## Interpretation

- **The decoder's readout of each source token is dominated by a few directions.**
  - The top eigenvalue carries 40% of the trace, and 95% of the trace fits in about 9–11% of d. That holds even after correcting for top-K truncation.
  - The readout is about 4× more concentrated than an isotropic arrangement of the same factor rows would be.
  - Readout energy does reach most of d at the 99.9% level and grows with K. "Low-rank" should therefore be stated as spectral concentration, with PR and r95 as the statistics, not as a bounded support.
- **The random-init comparison does not show that low rank comes from training.**
  - An untrained model is lower-rank only because its output distribution is close to one-hot.
  - The isotropic null is currently the only informative baseline for clause 1.
  - Whether training *concentrates* the readout relative to an untrained network with a matched output distribution is open.
- **Rank follows what the token is and how the decoder uses it.**
  - Determiners, punctuation and very frequent tokens are read along more directions: they are diffuse, context-carrying positions.
  - Conjunctions, adpositions and pronouns are read along fewer.
  - Copying lowers rank mainly through the sentence: copy outputs read everything narrowly.
- **On "structured":** the visible subspace is not random.
  - It sits in high-variance state directions.
  - It contains one global axis.
  - It is token-specific beyond that axis.
  - These facts describe the *used* part. The claim that the *unused* part is structured, e.g. that it carries lexical or syntactic information the decoder ignores, needs a test that was not run. A candidate: a split-by-sentence linear probe for token identity or part of speech on (I − P_vis) h_j, compared with the same probe on the complement of a random subspace of equal dimension.

## Checks and fixes made in this pass

- **Fix:** the `noout` columns in §D(i) were NaN at 90% and 99% (computed only at 95%). They are now computed at every threshold. New test: `test_noout_finite_when_outliers_are_few`.
- **Added analyses:**
  - the K-sweep ε→0 extrapolation, with a test that checks it is exact on linear data;
  - random-init diagnostics (exp(H), r95/T, corr(T, r95));
  - top-eigenvector shared-direction statistics.
- **Caveats in the tables** that are not bugs:
  - The K-sweep table pools positions (r95 79.4 at K = 128); the extrapolation table averages per sentence (76.7).
  - The growth row t = 32 is selected on long outputs.
  - The nrank extrapolation exceeds d.
  - Layer traces are not comparable across layers.
- **Tests:** `tests/test_cg_s2.py` + `tests/test_cg_extract.py` pass (17 tests).

## Proposed frozen confirmatory H2 (flan-t5-large)

- **Primary statistic: concentration ratio ρ.**
  - ρ = Σ PR_obs / Σ PR_iso over sentence positions.
  - PR_iso is the analytic participation ratio of the isotropic null with the same pulled-back factor rows and row norms, (Σs)² / (Σs² + ((Σs)² − Σs²)/d). It needs only the cached `row_norm2`.
  - The Fisher is accumulated about H, with K = 128, task `paraphrase_reword` and greedy teacher forcing.
- **Direction and threshold:** H2 (low-rank part) is supported if the upper bound of the 95% cluster-bootstrap CI of ρ is < 0.5.
  - It is **falsified** if the upper bound is ≥ 0.8, or if PR/d ≥ 0.25.
  - Anything in between is inconclusive.
  - On base, ρ = 0.233 [0.217, 0.247].
- **n:** 120 sentences disjoint from the base sample, `tasks.load_sentences(420, seed=0)[300:420]`, with prompts ≤ 96 tokens. The base CI half-width at n = 300 was 0.015, so n = 120 gives about ±0.025.
- **Secondaries:** reported with CIs, no decision rule, Holm correction within the set.
  1. r95/d at K = 128, with the ε→0 correction from a 10-sentence K sweep. Expected to be < 0.25.
  2. λ₁ share and r99.9/d, as a description of the tail.
  3. Same-token vs different-token visible-subspace overlap: the ratio of mean cos² (base 0.338 / 0.243) should be > 1.
  4. Visible-variance enrichment at 95%: > 1 (base 2.17).
  5. The OLS sign of DET (+) and of copied-within-sentence (−) on r95.
- **Replacing the random-init control:**
  - Use a random-init model with its output head rescaled by one global α, chosen so that its mean per-step entropy matches the trained model's on the same outputs.
  - Optionally add a hybrid: the trained head-space Cov_p pulled back through the random decoder's Jacobian.
  - Report ρ for both. These are secondary and descriptive.
- **The "structured unused part" clause** has no confirmatory test unless the invisible-part probe above is piloted on base first. Until then, freeze only secondary 3 as its proxy and label it as such.
- **Compute budget (estimates, not measured on large):**
  - Model: flan-t5-large, d = 1024, 24 + 24 layers, 3.1 GB of fp32 weights.
  - Per-step pull-back cost: about (1024/768)² × 2 ≈ 3.6× base. Base measured 48 s/sentence on average, so large ≈ 170 s/sentence on MPS.
  - 120 sentences ≈ 5.5–6 h. The K sweep (10 sentences × 64/256) ≈ 1.6 h. The matched-entropy control (24 sentences) ≈ 1.2 h.
  - Memory: the replicate strategy at chunk 128 replicates a 24-layer decoder 128 times. Given the base layer-0 swapping at L ≥ 37, expect to need chunk ≤ 32 on 16 GB.
    - `fisher_for_text` does not yet expose `chunk`; it should be added before the run (an additive keyword argument).
    - Alternatively, run on CPU at an estimated 4× the base CPU cost.
  - Disk: about 17 MB per sentence (eigenvectors to 99%), ≈ 2 GB.
  - The per-layer pull-back is not part of the confirmatory set; at about 240 s per sentence per layer on CPU, it would add about 4 h for 20 sentences × 3 layers.
