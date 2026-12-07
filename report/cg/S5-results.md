# S5: learned pairings in attention (flan-t5-base), milestone M1

Status: Parts 1, 2 and 3 have been run. Part 3 is exploratory: n = 32 sentences under the `paraphrase_reword` prompt, and the copy condition (plain `paraphrase` prompt) has only n = 5.
The complete generated tables are in `report/cg/S5-results-tables.md`; this file reproduces the main ones. Raw outputs are in `runs/cg/s5/`.

## How to run
```
.venv/bin/python -m codebook_geometry.experiments.s5_pairings --parts 1,2 --task paraphrase_reword   # weights + outlier coords, ~1 min CPU
.venv/bin/python -m codebook_geometry.experiments.s5_pairings --parts 3 --task paraphrase_reword \
    --n-sentences 32 --n-sentences-matched 6 --matched-layers 0,6,11 --time-budget 2700           # ~35 min on an idle M4
.venv/bin/python -m codebook_geometry.experiments.s5_pairings --parts 3 --task paraphrase --cached-only --n-sentences-matched 32   # copy condition
```
- Part 3 caches each sentence under `runs/cg/s5/fisher/<model>/<task>/{decode,H,Lxx}/sNNNN.npz`, so a stopped run resumes where it left off.
- Each file keeps the full spectrum per position, the eigenvectors up to 99% of the trace (float16), and the rank at 90/95/99%.
- `--cached-only` re-analyses existing caches without computing any new Fisher.
- Tests: `tests/test_cg_s5.py` has 13 tests; the full `tests/test_cg_*.py` suite passes (104).

## Conventions
- **raw**: B = W_Qᵀ W_K acts on the layer-normed stream, g ⊙ x/rms(x).
- **folded**: the gain of the sub-layer's T5LayerNorm is folded into the weights, so B acts on x/rms(x), the residual-stream coordinates.
  - Self-attention: the gain is folded on both the Q and K sides.
  - Cross-attention: only the decoder `layer[1].layer_norm` gain is folded, on Q. K reads H, which has already been through the final norm.
- The two conventions are related by a congruence D_q B D_k. **folded** is the primary one because it matches the space of the Fisher pull-back.
- Cross-attention: Q acts on the decoder stream and K on the encoder output, so the S/Ω split and the Darboux pairs are formal there. They depend on identifying the two coordinate systems by index.

## Part 1: ‖Ω‖_F/‖S‖_F per head (measured)

**Gaussian control** (W_Q, W_K of size 64×768, i.i.d.):
- Analytic value: sqrt((d−1)/(d+1)) = 0.9987.
- Monte Carlo (n = 200): mean 0.9985, sd 0.0017, range 0.9946–1.0037.
- So a ratio of about 1 for i.i.d. matrices is confirmed.

**Random-init model:** median 0.999 for every attention type, range 0.993–1.005. Its gains are all 1, so raw = folded.

| trained, folded | median | q10 | q90 | min | max | median / Gaussian |
|---|---|---|---|---|---|---|
| encoder self | 0.963 | 0.553 | 1.004 | 0.303 | 1.046 | 0.964 |
| decoder self | 0.980 | 0.892 | 1.046 | 0.401 | 1.419 | 0.982 |
| cross | 0.998 | 0.959 | 1.000 | 0.700 | 1.002 | 0.999 |

The raw values are within ±0.01 of these. The typical head is close to the i.i.d. value. A minority of heads are strongly symmetric-dominated (ratio as low as 0.30), concentrated in encoder layers 0, 1 and 6. A few decoder self-attention heads lean antisymmetric (up to 1.42). Cross-attention is the closest to the Gaussian value.

## Part 2: Darboux spectra and consistency (measured)

### Spectrum concentration
Medians over heads, folded:

| | PR of ω² | top-1 share | top-4 share | gap ω1/ω2 | gap ω4/ω5 |
|---|---|---|---|---|---|
| encoder self | 33.8 | 0.083 | 0.238 | 1.19 | 1.05 |
| decoder self | 37.8 | 0.071 | 0.207 | 1.14 | 1.04 |
| cross | 39.6 | 0.064 | 0.199 | 1.12 | 1.04 |
| random-init / Gaussian | 48.0 / 47.9 | 0.038 | 0.142 | 1.03 | 1.02 |

The trained spectra are more concentrated than random ones, but only moderately.

### Head consistency
The table gives the mean cos² of the principal angles between the top-m pair subspaces of heads in the same layer: the median over layers of the average over the 66 head pairs. It is compared with two baselines: Haar (2m/d) and own-span (2m·tr(P_A P_B)/(r_A r_B)).

| folded | m=1 obs / span | m=4 obs / span | m=8 obs / span |
|---|---|---|---|
| encoder self | 0.101 / 0.0037 | 0.103 / 0.0147 | 0.103 / 0.029 |
| decoder self | 0.044 / 0.0036 | 0.067 / 0.0142 | 0.083 / 0.028 |
| cross | 0.120 / 0.0041 | 0.132 / 0.0162 | 0.146 / 0.033 |

- The trained model is 3.5 to 28 times above the own-span baseline.
- The random-init model sits at 0.96–1.00 times both baselines.
- Cross-attention layers 4, 5 and 11 are the most consistent at m = 4 (0.36, 0.27, 0.40).

**Caveat: the gaps at the cutoff are small.** The median ω_m/ω_{m+1} is 1.03–1.2, and the minimum is about 1.003. So the top-m subspace of an individual head is poorly determined, and the consistency numbers should be read as "the leading Ω directions overlap across heads". They are not a statement about identifiable shared pairs.

**Not yet checked:** whether the overlap comes from a few outlier residual coordinates that all heads share (T5 has massive-activation dimensions). This should be tested before interpreting the consistency.

### Outlier-coordinate check for Part 2 (measured)

**How the outliers are defined.** They are defined from activations, not weights. For each coordinate I took its share x_i²/‖x‖² of the encoder residual stream, averaged over encoder layers 1–12 and over all positions of 64 `paraphrase_reword` prompts (seed 1, a different draw from the Part 3 sample). A coordinate counts as an outlier if that share is above 0.02 (uniform would be 1/768 ≈ 0.0013).

**Result.** O = {621, 685, 190, 147, 89, 589, 63, 127, 399}. Their individual shares are 0.126, 0.114, 0.073, 0.073, 0.041, 0.036, 0.035, 0.030 and 0.028; together these nine coordinates carry 55.5% of ‖x‖².

**Weights alone do not single out these coordinates:**
- Encoder self-attention, folded W_Q/W_K: energy at O is 0.04–0.24 × the median coordinate, so the model down-weights them.
- Their layer-norm gains are 0.44–0.90 × the median gain.
- Applying a weight-energy criterion (robust z > 6) finds no coordinates for encoder self-attention, {58} for decoder self-attention, and 14 coordinates for cross-attention, of which only 127, 399, 589 and 685 are in O.

**Head consistency with O projected out** (columns of W_Q and W_K set to zero; median over layers; folded):

| | m=1 obs → no O | m=4 obs → no O | m=8 obs → no O |
|---|---|---|---|
| enc self | 0.101 → 0.098 | 0.103 → 0.102 | 0.103 → 0.102 |
| dec self | 0.044 → 0.044 | 0.067 → 0.067 | 0.083 → 0.083 |
| cross | 0.120 → 0.119 | 0.132 → 0.131 | 0.146 → 0.140 |

- The span baselines do not change.
- So these coordinates explain at most about 1–4% of the cross-head overlap in the folded variant.
- In the raw variant they explain up to 17% (encoder, m=1: 0.105 → 0.088).
- The overlap is therefore **not** a massive-activation artefact.
- Caveat: O was defined from the encoder stream. The decoder stream, which the decoder self-attention and the cross-attention Q side read, may have different outlier coordinates; I did not check that.

## Timing on the idle machine (measured, MPS, K=128, one sentence each)

| prompt length L | output length T | Fisher about | pull-back | accumulation + eigh |
|---|---|---|---|---|
| 24 | 15 | H | 16.5 s | 1.3 s |
| 24 | 15 | layer 6 | 30.4 s | 1.2 s |
| 24 | 15 | layer 0 | 44.3 s | 1.2 s |
| 60 | 26 | H | 52.3 s | 3.5 s |

`paraphrase_reword` prompts have L from 23 to 60, median about 35.

## Part 3: straddle test (measured; exploratory)

### Sample and setup
- **Main condition:** prompt `paraphrase_reword` ("Express the same idea in your own words: {s}"); 32 sentences from `tasks.load_sentences(32, seed=0)`, no length limit.
  - 822 sentence positions and 288 instruction-prefix positions.
  - 9 of the 32 outputs are exact copies of the source; mean output-in-source word overlap is 0.77.
- **Copy condition:** plain `paraphrase` prompt, the 5 sentences cached by the earlier aborted run (4 exact copies, the fifth has word overlap 1.00), 110 sentence positions.
  - Its cache stores eigenvectors only up to 95% of the trace, so it has no 99% results.
- **Fisher:** K = 128, accumulated over the teacher-forced greedy output. Mean dropped top-K mass 0.037.
- **Visible subspace per position:** top eigenvectors carrying 90/95/99% of the trace.
  - Median rank at sentence positions: 29 / 60 / 172 (r/d = 0.04 / 0.08 / 0.22).
- **Pairs:** top m = 4 Darboux planes per head, folded weights.
- **Primary statistic: plane-level.** λ1 ≥ λ2 are the eigenvalues of the visible projector restricted to the plane. A plane straddles if λ1 > 0.5 and λ2 < 0.5; its score is λ1 − λ2.

**Spaces.**
- `cross`: all 12 cross-attention layers against the Fisher about H. This is the space W_K reads; the S/Ω split is formal (see Conventions).
- `enc_matched`: encoder self-attention layers 0/6/11 against the Fisher about the input of the same block. Only the first 6 sentences, all non-copies.
- `enc_mismatched`: every encoder layer against the Fisher about H. **This is a mismatched space**, kept only as a contrast.

**Baselines (nulls), each with 8 draws per (position, module, head):**
- **R^d:** spec null; Haar pairs in R^d.
- **span:** spec null, stricter; Haar pairs inside the head's own span of W_Qᵀ and W_Kᵀ.
- **re-pair:** added by me, see the fairness note below. The head's own 8 top-plane vectors are kept and re-paired by a random perfect matching, so each direction keeps its own visible energy and only the pairing is random.

Values are means over records. 95% CIs come from a bootstrap over sentences (2000 replicates), with sentence means as the units. "Δ" means observed minus null, with its CI. Everything below is at sentence positions only.

### Straddle fraction, ω-weighted

| space | thr | n | observed [CI] | null R^d | null span | Δ span [CI] | null re-pair | Δ re-pair [CI] |
|---|---|---|---|---|---|---|---|---|
| cross | 90 | 32 | 0.003 [0.002, 0.006] | 0.000 | 0.000 | 0.003 [0.002, 0.006] | 0.002 | 0.001 [0.001, 0.002] |
| cross | 95 | 32 | 0.020 [0.013, 0.028] | 0.000 | 0.000 | 0.020 [0.013, 0.028] | 0.013 | 0.006 [0.004, 0.009] |
| cross | 99 | 32 | 0.175 [0.144, 0.211] | 0.009 | 0.020 | 0.156 [0.133, 0.179] | 0.139 | 0.037 [0.032, 0.041] |
| cross, no outliers | 95 | 32 | 0.008 [0.004, 0.013] | 0.000 | 0.000 | 0.008 [0.004, 0.013] | 0.005 | 0.003 [0.002, 0.004] |
| enc_matched | 90 | 6 | 0.001 [0.000, 0.004] | 0.000 | 0.000 | 0.001 [0.000, 0.004] | 0.001 | 0.001 [0.000, 0.002] |
| enc_matched | 95 | 6 | 0.007 [0.002, 0.013] | 0.000 | 0.000 | 0.007 [0.002, 0.013] | 0.005 | 0.002 [0.001, 0.003] |
| enc_matched | 99 | 6 | 0.075 [0.041, 0.110] | 0.004 | 0.005 | 0.070 [0.040, 0.098] | 0.093 | −0.018 [−0.045, 0.003] |
| enc_matched, no outliers | 95 | 6 | 0.006 [0.002, 0.013] | 0.000 | 0.000 | 0.006 [0.002, 0.013] | 0.005 | 0.002 [0.001, 0.003] |
| enc_mismatched (mismatched space) | 95 | 32 | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

**Unweighted** straddle fraction, observed (Δ re-pair):
- cross: 90%: 0.003 (0.001 [0.000, 0.001]); 95%: 0.017 [0.011, 0.024] (0.004 [0.003, 0.006]); 99%: 0.161 [0.130, 0.196] (0.027 [0.024, 0.032]).
- cross with no outliers, 95%: 0.007 [0.004, 0.012].
- enc_matched: 95%: 0.005 [0.001, 0.010] (0.001 [0.000, 0.001]); 99%: 0.062 [0.032, 0.097] (−0.022 [−0.047, −0.003]).

### Mean plane-level score λ1 − λ2, ω-weighted

| space | thr | observed [CI] | null R^d | null span | Δ span [CI] | null re-pair | Δ re-pair [CI] |
|---|---|---|---|---|---|---|---|
| cross | 90 | 0.083 [0.078, 0.088] | 0.018 | 0.025 | 0.058 [0.054, 0.062] | 0.072 | 0.011 [0.010, 0.012] |
| cross | 95 | 0.101 [0.097, 0.106] | 0.024 | 0.032 | 0.069 [0.066, 0.072] | 0.087 | 0.015 [0.014, 0.016] |
| cross | 99 | 0.124 [0.122, 0.126] | 0.037 | 0.044 | 0.080 [0.079, 0.082] | 0.105 | 0.019 [0.018, 0.019] |
| cross, no outliers | 95 | 0.087 [0.083, 0.091] | 0.025 | 0.032 | 0.055 [0.053, 0.058] | 0.076 | 0.011 [0.010, 0.012] |
| enc_matched | 90 | 0.050 [0.046, 0.054] | 0.017 | 0.023 | 0.027 [0.025, 0.029] | 0.061 | −0.010 [−0.013, −0.008] |
| enc_matched | 95 | 0.059 [0.056, 0.063] | 0.023 | 0.029 | 0.030 [0.029, 0.031] | 0.075 | −0.016 [−0.019, −0.013] |
| enc_matched | 99 | 0.071 [0.069, 0.072] | 0.034 | 0.040 | 0.031 [0.030, 0.032] | 0.094 | −0.023 [−0.026, −0.021] |
| enc_matched, no outliers | 95 | 0.058 [0.055, 0.062] | 0.023 | 0.029 | 0.029 [0.028, 0.031] | 0.074 | −0.015 [−0.018, −0.012] |
| enc_mismatched (mismatched space) | 95 | 0.047 [0.045, 0.049] | 0.024 | 0.027 | 0.020 [0.019, 0.020] | 0.046 | 0.001 [0.001, 0.002] |

The unweighted score shows the same pattern, about 0.005 lower. For example, at 95%: cross 0.096 [0.091, 0.100], Δ re-pair 0.011 [0.010, 0.012]; enc_matched 0.055, Δ re-pair −0.016 [−0.019, −0.014].

### Copy vs non-copy (cross-attention, ω-weighted, sentence positions)

| condition | n | thr | straddle obs [CI] | Δ re-pair [CI] | score obs [CI] | Δ span [CI] | Δ re-pair [CI] |
|---|---|---|---|---|---|---|---|
| reword, exact copy | 9 | 95 | 0.006 [0.004, 0.007] | 0.002 [0.001, 0.002] | 0.089 [0.085, 0.093] | 0.061 [0.058, 0.063] | 0.012 [0.011, 0.013] |
| reword, not a copy | 23 | 95 | 0.025 [0.015, 0.036] | 0.008 [0.005, 0.011] | 0.106 [0.101, 0.111] | 0.073 [0.070, 0.076] | 0.016 [0.015, 0.017] |
| reword, exact copy | 9 | 99 | 0.115 [0.094, 0.136] | 0.028 [0.024, 0.032] | 0.120 [0.117, 0.122] | 0.078 [0.076, 0.080] | 0.018 [0.017, 0.019] |
| reword, not a copy | 23 | 99 | 0.199 [0.158, 0.243] | 0.040 [0.035, 0.046] | 0.126 [0.124, 0.128] | 0.081 [0.080, 0.083] | 0.019 [0.019, 0.020] |
| plain paraphrase (copy condition) | 5 | 95 | 0.002 [0.001, 0.004] | 0.001 [0.000, 0.001] | 0.075 [0.071, 0.079] | 0.051 [0.048, 0.054] | 0.010 [0.009, 0.011] |

- Copy-condition encoder self-attention, matched space at 95% (n = 3): score 0.045, Δ re-pair −0.007 [−0.009, −0.006].
- Copies have smaller visible ranks (median r at 95%: 46 vs 70), which accounts for part of the difference in absolute level.
- Instruction-prefix positions give values within about 0.01 of sentence positions. For example, cross at 95%: straddle 0.015 [0.008, 0.023], score 0.110, Δ re-pair 0.018 [0.017, 0.019]. Full tables are in the tables file.

### Visible fraction of the key row space (cross, 95%, sentence positions)
‖W_K P_vis‖²/‖W_K‖² is 0.138 [0.125, 0.153], against r/d = 0.089 [0.079, 0.100]. So the key spans of cross-attention heads are enriched in Fisher-visible directions by a factor of about 1.5. With the outlier coordinates projected out: 0.136 against 0.090.

### Fairness of the comparison (statistic, not interpretation)

**The spec's nulls favour H6.**
- At r/d ≤ 0.09, a random plane almost never has a direction that is more than 50% visible, because λ1 is roughly a few times r/d. So both spec nulls give a straddle fraction of about 0.000 at 90% and 95%.
- Any head whose span is merely enriched in visible directions therefore beats them, and we measured exactly that enrichment (kvis 1.5× r/d).
- Such a plane passes the straddle test regardless of how its two directions are paired: λ2 is small anyway, so the straddle criterion reduces to "the plane contains a mostly-visible direction".
- The re-pairing null removes this. It keeps each direction's visibility and randomises only the pairing, so it isolates what H6 is actually about: that the learned pairing joins visible with invisible.

**The re-pairing null may favour or disfavour H6.**
- The ω gaps inside the top 4 planes are small (median ω_m/ω_{m+1} = 1.03–1.2). Near-degenerate planes are only defined up to mixing inside their joint span, so "the learned pairing" among them is partly arbitrary.
- The re-pairing null is restricted to the top 4 planes.

**Cross-attention is formal.** Its pairs mix decoder-Q directions with encoder-K directions. Scoring both against an encoder subspace treats the Q-side direction as if it lived in encoder space.

**Threshold.** The 0.5/0.5 threshold is arbitrary. The plane score is threshold-free and gives the same signs in every comparison.

### What this means (interpretation)
- **Against the spec's baselines** (R^d and own span), the straddle fraction is above the null, with CIs excluding zero, for cross-attention at every threshold, and for matched-space encoder self-attention at 95% and 99% (n = 6). Read literally, H6's falsification criterion is therefore not met. But this comparison is not informative, for the reasons above: those nulls cannot straddle at this rank.
- **Absolute sizes are small.** At 95%, 2.0% of cross-attention top planes straddle, and 0.7% in the matched encoder space. At 99% it is 17.5% and 7.5%.
- **Against the re-pairing null**, the two attention types differ:
  - Cross-attention pairing straddles slightly more than re-pairing the same directions would. The difference is about 0.6 percentage points at 95% and 3.7 at 99%, and about +0.015 in score, consistently. It holds with and without the outlier coordinates, and for copy and non-copy outputs. But the split is formal there.
  - Encoder self-attention in its matched space, the one place where the S/Ω split and the visible subspace live in the same residual stream, has a plane score *below* the re-pairing null: −0.010 to −0.023, CIs excluding 0, at all three thresholds, with and without outliers, and in the copy condition (n = 3). Its learned pairs tend to join directions of *similar* visibility. This rests on n = 6 sentences and 3 layers (0, 6, 11).
- **Outlier coordinates** account for a large part of the cross-attention straddle fraction at 95% (0.020 → 0.008) but not for the pairing effect (Δ re-pair 0.006 → 0.003, still above 0).
- **Copying** lowers every quantity, mostly through the smaller visible rank. It does not change the signs.

## H6 so far (exploratory, flan-t5-base)

**Measured.** H6's falsification criterion is "the straddle fraction is not above the random-pair baseline". With the spec's random-pair baselines, the straddle fraction is above baseline for cross-attention (n = 32) and for encoder self-attention in its matched space (n = 6), with sentence-clustered 95% CIs excluding 0.

**Interpretation.** H6 is not supported in the sense it was meant. The spec's baseline only tests whether the head's span is enriched in visible directions, which it is (kvis ≈ 1.5 × r/d). When the visible energy of each direction is held fixed and only the pairing is randomised:
- Encoder self-attention, the only attention type where the conjugate-pair reading is not formal, pairs visible with visible and invisible with invisible *more* than chance. That is the opposite of a straddle.
- Cross-attention shows a small straddle surplus, but in a formal decomposition.

As exploratory results, these point toward falsifying the intended H6 for encoder self-attention, and toward an uninterpretable effect for cross-attention.

**Needed before the confirmatory run (flan-t5-large):**
1. Freeze the re-pairing null as the H6 baseline. Define the plane-level score as the primary statistic and the 0.5 straddle fraction as secondary.
2. Run the matched-space encoder Fisher for all sentences and all 12 layers. Currently it covers 6 sentences and layers 0/6/11.
3. Use a sample with fewer copies (9/32 copies here).
4. Use more planes (m = 8, 16), where the ω gaps are larger. This reduces the near-degeneracy problem.

## Spec issues
- §5 S5.3 ("one direction lies mainly in the visible subspace") is basis-dependent within a Darboux plane. The plane-level score is the identifiable version.
- The spec does not say in which layer's space the straddle test is done. Encoder heads of layer ℓ read the layer-ℓ stream, while "visible" (S2) is defined at H.
- For cross-attention the S/Ω split is formal.
- The spec's "random pairs of the same spectrum" is too lenient in any form that draws new directions (R^d or within-span). At visible ranks r/d < 0.1 those nulls essentially cannot straddle, so mere enrichment of a head's span in visible directions passes H6. The baseline that tests a learned *pairing* keeps the head's own directions and randomises only the pairing (the re-pairing null used here).
- The consistency statistic needs a gap at m, and the gaps are small here.

## Bugs in existing modules
None found.
