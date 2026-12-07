# S3: where sense and context variation go (flan-t5-base, exploratory)

Sources: `runs/cg/s3/summary.json` and `report/cg/S3-results-tables.md` (the "tables"), regenerated 2026-12-06 after the two fixes listed under caveats. The H3/H4 numbers did not change in that rerun. Numbers marked *ad hoc* come from the per-pair files `runs/cg/s3/pairs_*.json` / `tasks_*.json` with the same estimators: cluster bootstrap over lemmas, 2000 replicates. They are not in the generated tables.

Design: WiC train, *lemma blocks*. Each block is one lemma with one same-sense and one different-sense record, i.e. four distinct sentences. The target word is visible. Fisher is accumulated over the teacher-forced greedy output of `paraphrase_reword` (K = 128) and is taken about the final normed encoder output. Visible subspace U = the top eigenvectors carrying 95% of tr F (90/99 in the tables). Enrichment = the fraction of ‖Δh‖² inside a subspace divided by r/d (a random subspace of the same dimension gives 1). Main set: 100 blocks = 200 pairs = 400 sentences. Other sets: translate_de 20 blocks; template floor (`paraphrase_alt`) 8 blocks; K = 64 floor 8 blocks; shuffled 30 blocks. 0 load failures (tables, "Cached sets").

## Summary

| | measurement | verdict by the pre-set rule |
|---|---|---|
| H3 literal (a) | different-sense Δh, cross-fitted enrichment 1.73 [1.67, 1.80] | **criterion met: H3 falsified as worded** |
| H3 sense-specific (b) | different − same, paired, cross-fitted, 95%: +0.050 [0.004, 0.098] (log) | small; the same excess appears against another lemma's subspace and against PCA, so it is not tied to the word's visible subspace |
| H4 | cross-task mean cos² 0.374 vs template floor 0.661, paired −0.28 [−0.37, −0.18]; random 0.127 | **H4 supported** (not falsified) |

**Interpretation, separated from the measurement.**
- Sense variation is neither hidden from the decoder nor specially exposed to it. Δh between different-sense occurrences lies in the visible subspace about as much as Δh between same-sense occurrences, which differ only in context.
- In both cases the enrichment is weaker than that of a generic, equal-rank PCA basis.
- The visible subspace at a word depends on the task beyond template noise. Part of that difference comes with the encoder state itself moving with the prompt, but not all of it (see H4).

## H3: is sense variation invisible to the decoder?

### Controls (as implemented)
- **own:** U(h_A) + U(h_B), the two occurrences' own local subspaces. This is in-sample: the subspace and Δh come from the same two forward passes.
- **cross:** U(h_C) + U(h_D), the other two occurrences of the same lemma in the block, from different sentences. This is cross-fitted and is the split-half version.
- **mis:** the same slots of the next block, i.e. another lemma's subspaces in other sentences. This is the floor for generic Fisher alignment.
- **PCA baseline:** the top-r principal directions, with r = the own dimension (median 128 at 95%), of the encoder states at *all word-initial positions* (every alphabetic word, not only targets) of the WiC sentences in the *other half of the blocks* (block-index parity), under the same task. The covariance is centred; Δh is a difference, so centring does not matter.
  - **Leakage check (ad hoc):** none of the 400 sentences appears in two blocks, so a pair's own sentences are never in its PCA pool.
  - The target's surface form does occur in 30 sentence slots of the opposite half, summed over all 100 blocks. These are other contexts of the same word, inside a pool of all word-initial states of about 200 sentences; they could only make PCA more favourable to the word.
- **Shuffled control:** this is the BERT study's variant, done with words instead of tokens. Each of a block's four target occurrences, in its original surface form and case, replaces one uniformly drawn alphabetic word of a randomly drawn WiC train sentence. The host sentence belongs to a different lemma and does not contain that surface form; the draw is seeded by (block, slot).
  - The two occurrences of a WiC pair therefore sit in two unrelated, often ungrammatical contexts. Their "same/different sense" label is only inherited from the original record.
  - Fisher was extracted exactly as for the main set (30 blocks).

### Measurements (`wic/paraphrase_reword/K128`; table (a) unless noted)

| 95% | own | cross | mis | PCA (equal rank) | fraction of ‖Δh‖² in own U |
|---|---|---|---|---|---|
| different sense | 2.22 [2.13, 2.31] | 1.73 [1.67, 1.80] | 1.51 [1.46, 1.57] | 2.81 [2.69, 2.92] | 0.363 [0.350, 0.375] |
| same sense | 2.10 [2.02, 2.18] | 1.65 [1.59, 1.72] | 1.43 [1.38, 1.49] | 2.68 [2.55, 2.82] | 0.342 [0.330, 0.353] |

1. **Literal criterion (a).** Different-sense Δh is enriched in the visible subspace: cross 1.73 [1.67, 1.80], own 2.22. Same-sense Δh is enriched as well (1.65), and so is Δh measured against another lemma's subspaces (mis 1.51). At 90/99% the numbers are 2.05 and 1.29 (cross, different sense).
2. **Paired different − same, mean log enrichment** (table (b)):

   | subspace | 90% | 95% | 99% |
   |---|---|---|---|
   | own | +0.091 [0.024, 0.158] | +0.056 [0.006, 0.110] | +0.021 [−0.009, 0.051] |
   | cross | +0.034 [−0.029, 0.099] | +0.050 [0.004, 0.098] | +0.034 [0.008, 0.058] |
   | mis | | +0.052 [0.002, 0.102] | |
   | PCA | | +0.047 [−0.013, 0.103] | |
   | own/PCA (table (b), "log vis/PCA") | | +0.010 [−0.040, 0.062] | |

   *Ad hoc:* the paired different − same of log(cross/mis) is −0.002 [−0.060, 0.056] (100 blocks).
3. **Lemma-specific and context-specific components** (*ad hoc*; identical for both labels):
   - cross over mis: log ratio +0.138 [0.096, 0.183] for different sense, +0.140 for same sense;
   - own over cross: +0.246 [0.200, 0.293] for different sense, +0.239 for same sense;
   - cross over PCA: −0.48 for both.
4. **Rank-free size q** (table (c); 1 = an average direction):

   | | q own | q cross | q mis |
   |---|---|---|---|
   | different sense | 4.36 [3.94, 4.84] | 2.55 [2.29, 2.85] | 1.74 [1.57, 1.94] |
   | same sense | 3.59 [3.21, 4.01] | 2.34 [2.12, 2.58] | 1.75 [1.58, 1.94] |

   Paired log q, different − same: own +0.195 [0.034, 0.359], cross +0.084 [−0.044, 0.208].
5. **Size of Δh** (tables (b), (c)):
   - Different-sense Δh is larger: ‖Δh‖ 2.95 vs 2.55, paired +0.40 [0.25, 0.55].
   - It is less aligned: cos(h_A, h_B) 0.604 vs 0.699, paired −0.096 [−0.129, −0.064].
   - "Invisible" therefore does not mean "small".
6. **Position control.**
   - Enrichment does not vary with |Δpos| (bins 0–2 / 3–5 / 6–10: own different-sense 2.22 / 2.24 / 2.02).
   - OLS coefficients (own, 95%): log(1+|Δpos|) −0.019 [−0.061, 0.023]; different_sense +0.058 [0.009, 0.108].
   - Different surface forms (inflection) add enrichment: same_surface −0.099 [−0.161, −0.043].
7. **Copying.** Pairs without exact copies give the same picture: own 2.11 vs 1.90, cross 1.70 vs 1.57 (different vs same; strata table).
8. **Shuffled control** (`shuffled/...`, n = 30 blocks):
   - Enrichments are as large as in the natural contexts: different-sense own 2.17, cross 1.53, PCA 2.83. WiC vs shuffled own enrichment: +0.007 [−0.121, 0.136] for different sense, +0.039 [−0.069, 0.153] for same sense.
   - Paired different − same: cross −0.041 [−0.130, 0.049], own +0.091 [−0.020, 0.198], mis +0.138 [0.048, 0.234], PCA +0.191 [0.086, 0.307].
   - *Ad hoc:* log(cross/mis), different − same, is −0.179 [−0.288, −0.066].
9. **Other tasks** (table (b)), cross-fitted, 95%, paired different − same: translate_de +0.044 [−0.075, 0.155] (20 blocks); paraphrase_alt +0.038 [−0.061, 0.131] (8 blocks).

### Interpretation
- **(a) is met, so H3 is falsified as worded.** The criterion cannot separate sense from anything else: every Δh tested is enriched, including same-sense pairs, other-lemma subspaces and the shuffled contexts.
- **Generic anisotropy explains most of the enrichment.** Δh lies in high-variance directions of the encoder states. An equal-rank PCA basis of other words' states captures more of Δh than the local Fisher subspaces do (own/PCA ≈ 0.79, cross/PCA ≈ 0.62). On top of that there is a real lemma-specific part (cross > mis by ×1.15) and a context-specific part (own > cross by ×1.28). Both are the same for same- and different-sense pairs.
- **The different − same excess (+0.05 log, ≈ 5%) is not sense-specific visibility.**
  - It appears equally against another lemma's subspace and against PCA.
  - It vanishes once measured relative to mis or PCA (−0.002 and +0.010).
  - It goes with different-sense Δh being larger and less cosine-aligned.
  - In the shuffled control the cross-fitted version is −0.04, while the mis/PCA versions remain positive. So label-correlated properties of the word pair (surface forms, lemma mix) move these statistics even without the original contexts. This control does not cleanly isolate a sense effect either way.
- **What remains of H3's intent.** About 64% of ‖Δh‖² lies outside the 95% visible subspace (rank ≈ 128/768), for sense and context variation alike. The decoder-weighted size of Δh is still 3.6–4.4× that of an average direction, so the part that is visible is not negligible. The honest summary: *sense variation is as visible as context variation, and no more*.

### Within-type contextual variation (tables, "Within-type")
Each same-word pair is compared with a reference pair: the same first occurrence paired with a different word at the nearest position in the second sentence.

| source | pairs (with reference) | own 95, within vs reference | paired log, own | paired log, cross | paired log q |
|---|---|---|---|---|---|
| WiC cross-record pairs | 400 (232) | 2.20 vs 2.63 | −0.179 [−0.212, −0.146] | −0.227 [−0.266, −0.189] | −0.64 [−0.75, −0.54] |
| S2 general sentences (262 of 300; S2 extraction still running) | 823 (811), 449 word types | 2.33 vs 2.75 | −0.168 [−0.189, −0.147] | −0.186 [−0.214, −0.156] | −0.68 [−0.74, −0.62] |
| translate_de | | | −0.202 [−0.317, −0.111] | | |

Within-type cos(h) is 0.59 vs 0.21 for references.

*Interpretation.* The same word in a different context moves in directions that are enriched in the visible subspace (2.2, cross-fitted 1.8), but less so than a change of word (×0.84), and with about half the Fisher-weighted size. This holds in both data sources and both tasks. WiC different-sense pairs (own 2.22) behave like generic same-word context pairs (2.20). The decoder reads word identity preferentially; context and sense shifts of a word are read less, and not differently from each other.

## H4: does the visible subspace depend on the task?

### Measurements (tables, "H4"; target word, 95%)

| comparison | mean cos² | random max(r₁,r₂)/d | matched dimension | cos(h) | median r₁ / r₂ |
|---|---|---|---|---|---|
| reword vs translate_de (80 targets, 20 blocks) | 0.374 [0.352, 0.399] | 0.127 | 0.276 | 0.832 | 65 / 90 |
| reword vs paraphrase_alt (template floor; 32 targets, 8 blocks) | 0.661 [0.593, 0.724] | 0.092 | 0.586 | 0.936 | 64 / 56 |
| reword K128 vs K64 (K floor) | 0.992 [0.991, 0.993] | | | 1 | |

- **Paired on the same 32 targets, cross-task − template floor:** mean cos² −0.280 [−0.373, −0.177]; matched −0.302 [−0.377, −0.226]; all 228 word positions −0.321 [−0.374, −0.251]; no-copy targets (n = 11) −0.300 [−0.414, −0.151].
- **Top-1 principal cosine** is 0.927 across tasks vs 0.984 for the template floor.
- ***Ad hoc*: is the drop just the encoder state moving?** At equal state change, the cross-task overlap is still lower. Restricting all word positions to cos(h) ∈ [0.85, 0.90]: template floor mean cos² 0.61 (n = 24) vs cross-task 0.37 (n = 121). The correlation of mean cos² with cos(h) is 0.26 for the floor and 0.34 across tasks.

### Verdict
By the rule fixed in the tables, the paired CI lies below 0 and the floor (0.661) is far above random (0.092). **H4 is supported** ("principal angles near zero" is not met).

### Caveats
- The instruction is part of the encoder input, so the states differ across tasks (cos(h) 0.83 vs 0.94). The comparison is at the same word, not the same state. The matched-cos(h) check above argues against state drift as the full explanation, but it is ad hoc and uses all word positions.
- Ranks differ (65 vs 90). The matched-dimension version gives the same conclusion.
- The template floor itself is low (0.66, i.e. a third of the subspace changes with a paraphrase wording). It rests on only 32 targets from 8 blocks, and its two templates copy at different rates (exact-copy rate 0.44 for alt vs 0.45 for reword, overall; the floor's no-copy subset is n = 11).
- Translation has 20 blocks.
- The dominant direction is shared across tasks (top-1 cos 0.93). The task dependence lies in the remaining directions.

## Caveats and corrections
- **Fixes in this rerun:**
  1. The OLS `multi_piece` coefficient previously showed CIs of [0, 0]. In sets without multi-piece pairs the column was constant, and in sparse bootstrap replicates the min-norm solution reported 0. Non-varying terms are now "not estimable" and dropped per replicate; the tables give the number of valid replicates.
  2. The S2 path pointed to `runs/cg/s2/fisher`; it is now `runs/cg/fisher_cache`, and the S2 row is filled in. Because S2 extraction is still running, that row uses 262 sentences, and the PCA baseline for S2 pairs is fitted on the WiC sentences, which is disjoint data.
- **Copying.** `paraphrase_reword` copies 45% of the (short) WiC sentences exactly. All conclusions hold in the no-copy strata.
- **Precision and truncation.** Δh comes from float16-cached states. q uses the spectrum up to 99% of tr F, a lower bound off by at most 1%. Top-K truncation drops on average 4% of the mass (main set).
- **Coverage.** References exist for 232/400 WiC within-type pairs; the reference word's type must recur so that it can be cross-fitted. Multi-piece targets are rare (mean-over-pieces rows have small n).
- **Shuffled control.** It inserts the original surface form, with its case, into unrelated sentences, which are often ungrammatical. It removes context but not the properties of the word pair.

## Proposed frozen confirmatory version (flan-t5-large)
Same pipeline, `paraphrase_reword`, K = 128, threshold 95%. Use **fresh lemma blocks 101–200** of the same seeded order, so no lemma from the exploratory run is reused. Lemma-clustered bootstrap with 2000 replicates; two-sided 95% CIs.

### H3
Recommended primary, for the user to decide: **"sense-specific visibility" = the paired (different − same) mean of log(cross/mis) enrichment at 95%**. It asks whether different-sense Δh is preferentially aligned with *the word's own* visible subspace, beyond generic Fisher alignment and beyond context variation.
- n = 100 blocks (200 pairs, 400 sentences).
- Base estimate −0.002 [−0.060, 0.056].
- H3 ("sense variation is not preferentially visible") is falsified if the CI lies above 0.

**Alternatives:**
- the literal (a): cross-fitted enrichment > 1. Already 1.73 here; uninformative, and it would falsify H3 trivially;
- (b): paired different − same log cross enrichment > 0 (+0.050 here). Confounded with the size of Δh and with generic alignment;
- absolute "mainly invisible": mean fraction of ‖Δh‖² in U < 0.5 (0.36 here).

**Secondary:** (a); (b) for own and cross at 90/95/99%; own/PCA and cross/mis by label; q by label; OLS with |Δpos|; no-copy strata; shuffled control on 30 blocks; within-type vs reference (WiC and S2).

### H4
Primary: **the paired difference of mean cos² at the target, (reword vs translate_de) − (reword vs paraphrase_alt), at 95%**.
- Direction: negative.
- n = 30 blocks (120 targets), all three tasks extracted on the same blocks.
- H4 is falsified if the CI includes 0 or lies above it; it is supported if the CI lies below 0 and the floor's enrichment over random is > 2.
- Base estimate −0.28 [−0.37, −0.18], floor enrichment 7.2.

**Secondary:** matched dimension; all word positions; no-copy; K floor; cos(h); the overlap of the two task comparisons at matched cos(h).

Holm over the two primaries.
