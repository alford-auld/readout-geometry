# Codebook Geometry in Encoder–Decoder Models: An Interpretability Study on FLAN-T5

Inference-only interpretability study. No new architecture, no training.

Version: 0.1 · Platform: MacBook Air M4 (PyTorch, MPS with CPU fallback), fp32 throughout

---

## 1. Goal and non-goals

**Goal.** Understand what the projection from a latent state to discrete units does in an encoder–decoder model: what information the decoder reads out of encoder states, what is discarded when a unit is collapsed, how this depends on the granularity of the codebook (bytes, subwords, words), and whether the model has learned an explicit pairing (conjugacy) between latent states and units.

**Non-goals.** Building or training a model. Better sentence embeddings. Benchmark performance.

**Why an encoder–decoder.** In BERT the last layer is both the latent space and the input to the readout, so readout geometry and latent geometry are confounded (the main lesson of the BERT M1 run). In T5 the encoder states never pass through the readout; the decoder reads them only through cross-attention. The encoder is a clean latent space ("$q$"), the output units are the measured side ("$p$"), and their only link is a learned pairing.

---

## 2. Framing and definitions

### 2.1 Spaces

- **Encoder states** $h_j \in \mathbb{R}^d$, $j = 1..L_{\text{src}}$ (last encoder layer; per-layer as a secondary analysis).
- **Decoder measurement** at output step $t$: $p_t(u \mid h_{1..L}, y_{<t})$ over units $u$ of the codebook.
- **Codebooks:**

| Codebook | Source | Unit |
|---|---|---|
| bytes | ByT5 | UTF-8 byte |
| subwords | T5 / FLAN-T5 | SentencePiece token (32k) |
| words | FLAN-T5, aggregated | whitespace word, scored as a sequence of subwords |

### 2.2 Fisher information about an encoder state

For any codebook, define the Fisher information that the decoding step $t$ carries about encoder state $h_j$ through the score function:
$$F^{(t)}_j = \mathbb{E}_{u\sim p_t}\big[s_u s_u^\top\big],\qquad s_u = \nabla_{h_j}\log p_t(u).$$

For a single softmax step this equals the pull-back of the head-space Fisher:
$$F^{(t)}_j = J_{t,j}^\top\,\mathrm{Cov}_{p_t}(w)\,J_{t,j},\qquad J_{t,j} = \partial z_t/\partial h_j,$$
where $z_t$ is the final decoder hidden state and $w_u$ are the rows of the output head.

**Computation.** Truncate $p_t$ to the top-$K$ units ($K = 128$; record the dropped mass $\varepsilon$). Each row $\sqrt{p_u}(w_u - \bar w)$ is pulled back with one vector–Jacobian product through the decoder, and **one VJP gives the pull-back to all encoder positions at once**. So the cost per output step is $K$ VJPs, independent of $L_{\text{src}}$.

**Word-level Fisher.** At word boundaries, enumerate the top-$K_w$ words ($K_w = 64$) by beam search over subwords. A word's score is the sum of its subword scores, $s_{\text{word}} = \sum_k \nabla_{h_j}\log p(u_k \mid u_{<k})$, computed by teacher forcing each candidate.

**Accumulation over an output sequence.** By the chain rule for Fisher information,
$$F_j^{(\le T)} = \sum_{t\le T} \mathbb{E}\big[F^{(t)}_j\big]$$
is the information the whole output carries about $h_j$. Under teacher forcing, the expectation over earlier steps is replaced by the observed prefix; this is reported as such.

### 2.3 Visible and invisible subspaces (local)

For a given $F$ (one step, one word, or accumulated):
- **visible** $U$: top eigenvectors carrying 95% of $\mathrm{tr}F$ (sweep 90/95/99%);
- **invisible** $U^\perp$: the complement;
- **effective rank**: participation ratio $(\mathrm{tr}F)^2/\mathrm{tr}F^2$.

**Lessons carried over from BERT M1:**
- Subspaces are always **local** (per position, or per pair of positions). There is no union over a token type, because a type-level union subspace is large by construction and makes the variation test nearly tautological.
- Target words are **visible** in the input (never masked) when testing how a word's own representation varies.
- Statistics that use the same positions to define the subspace and the variation are computed **split-half**.
- Subspace dimension is controlled by **enrichment scores** (observed visible fraction / random-subspace fraction of the same dimension).

### 2.4 Pairing structures

- **Legendre pair at the readout.** For one softmax step, $\eta_t = W_U^\top p_t = \nabla A(z_t)$ is the mean parameter dual to $z_t$. In FLAN-T5 the input embedding $E$ and the output head $W_U$ are separate matrices (verify `tie_word_embeddings = false` at load time), so input and output spaces can be compared without being identified by construction.
- **Attention bilinear forms.** For each head, $B = W_Q^\top W_K$ on the model space, split into $B = S + \Omega$ with $\Omega = \tfrac12(B - B^\top)$. The real Schur form of $\Omega$ gives Darboux pairs $(u_k, v_k)$ with strengths $\omega_k$: learned candidate conjugate pairs. Computed for encoder self-attention, decoder self-attention and cross-attention.

T5 uses an additive relative-position bias in the attention logits; it is not part of $B$ and does not affect this decomposition.

---

## 3. Models

| Model | Size | Role |
|---|---|---|
| `google/flan-t5-base` | 250M | main object (subwords; words by aggregation) |
| `google/flan-t5-large` | 780M | confirmation at scale |
| `google/t5-v1_1-base` | 250M | same architecture without instruction tuning; native span-corruption format |
| `google/byt5-base` | 580M | byte codebook; compared with `t5-v1_1-base` (both pretrained only) |

**Control model.** A randomly initialized model is kept only as a weak sanity check: its predictions are near-uniform, so top-$K$ covers little mass (the issue observed in M1). The informative contrasts are FLAN vs. v1.1 (instruction tuning) and ByT5 vs. v1.1 (codebook).

Multilingual models (mT0, NLLB) are out of scope for v0.1 (appendix A).

---

## 4. Tasks and data

| Purpose | Data | Decoding task |
|---|---|---|
| General English contexts | FineWeb-Edu sample, 5k sentences | paraphrase (FLAN); span corruption (v1.1, ByT5) |
| Polysemy | WiC train/dev, target word visible | paraphrase; span corruption with a span after the target word |
| Paraphrase pairs | PAWS, STS-B | paraphrase |
| Noisy channel | synthetic typos and synonym substitutions on the 5k sentences | "Correct the sentence:" (FLAN); span corruption |

Decoding is greedy (teacher forcing on the greedy output) for Fisher computations, and sampled ($N = 16$, $T = 1$) for collapse experiments.

---

## 5. Experiments

### S1. Readout duality with untied embeddings

1. **Input–output correspondence.** Fit $E \approx W_U M$ (orthogonal Procrustes and unconstrained least squares). Report the fit and the spectrum of $M$, and the symmetric and antisymmetric parts of $M$. $M$ is the model's learned identification of the input space with the dual of the output space.
2. **Soft-input test.** Feed the decoder, at step $t$, a soft input instead of the sampled token:
   - (a) $E^\top p_t$: mixture in input space;
   - (b) $M^{-1}$-mapped mean parameter $W_U^\top p_t$;
   - (c) the raw final hidden state $z_t$ (Coconut-style).

   Measure the KL divergence of the next-step prediction from the hard-token reference and from the expected-over-tokens reference.

**Question:** do input and output units live in dual spaces, and is the mean parameter (a) the in-distribution soft input while the latent state (c) is out of distribution?

### S2. What the output reads from the encoder

For each source position, the accumulated Fisher $F_j^{(\le T)}$ under paraphrase decoding:
- effective rank and the fraction of encoder dimensions that are visible at all;
- dependence on part of speech, frequency and position;
- per encoder layer (pull-back to intermediate encoder layers through the remaining encoder layers).

**Question:** how much of an encoder state does the output ever use, and is the unused part structured?

### S3. Where sense and context variation go (BERT H3/H4 redone)

- **WiC, target word visible.** For each pair, $\Delta h$ at the target word, decomposed against the local visible subspaces $U(h_1) + U(h_2)$ under the paraphrase task. Same-sense vs. different-sense, enrichment-corrected.
- **Within-type contextual variation.** Pairs of occurrences of the same word, local decomposition, split-half.
- **Task dependence.** Repeat both under paraphrase, correction, and span corruption. Compare visible subspaces across tasks by principal angles.

**Question:** is sense variation in the encoder visible or invisible to the decoder, and does the answer depend on the task, that is, on how the decoder measures?

### S4. Codebook granularity

1. **Words vs. subwords on the same encoder (FLAN-T5).** At word boundaries, compare the word-level Fisher with the subword-level Fisher, both per first step and accumulated over the subwords that spell the word.
2. **Bytes vs. subwords across models (ByT5 vs. T5 v1.1).** Encoder spaces differ, so compare intrinsic quantities:
   - per-unit effective rank;
   - accumulated Fisher over the units that spell one word, normalized by its own trace;
   - WiC enrichment at word completion;
   - number of steps until the accumulated Fisher saturates.

**Question:** is the information a word carries about the source conserved under re-quantization (similar accumulated Fisher at word completion), with only its distribution over steps depending on unit size?

### S5. Learned pairings in attention

1. Ratio $\|\Omega\|_F / \|S\|_F$ per head, per layer, for encoder self-, decoder self- and cross-attention.
2. Darboux pairs and their strengths. Consistency of the pairs across heads of a layer (principal angles between top-pair subspaces).
3. **Straddle test.** For the top Darboux pairs of encoder self-attention and cross-attention, compute the fraction where one direction lies mainly in the visible subspace (S2) and the other in the invisible one, compared with random pairs of the same spectrum.

**Question:** has the model learned conjugate pairs that link what the output sees to what it does not?

### S6. Collapse and back-action during decoding

1. **Information curve.** $I_t = \mathrm{tr}F_j^{(\le t)} / \mathrm{tr}F_j^{(\le T)}$ per source position: how fast the output "measures" each source position.
2. **Commitment effect.** Sample $N = 16$ outputs. At the first step where samples diverge, compare the Fisher of later steps about the same source positions across branches. The question is whether committing to one alternative changes what later steps read from the encoder.
3. **Noisy channel.** On corrupted inputs, check whether the decoder's posterior over the corrected unit concentrates in the visible subspace of the corrupted position.

---

## 6. Hypotheses

All hypotheses are **exploratory on `flan-t5-base`** and **confirmatory on `flan-t5-large`** (S1–S3, S5, S6) and on a second ByT5/T5 pair if available (S4). Confirmatory versions, including their direction, are frozen before the large-model run.

| # | Hypothesis | Experiment | Falsified if |
|---|---|---|---|
| H1 | Input and output units live in dual spaces: the mean parameter is an in-distribution soft input, the raw latent is not | S1 | (c) is no worse than (a), or $M$ is near the identity up to scale |
| H2 | The output uses a low-rank part of each encoder state; the unused part is structured | S2 | the accumulated Fisher has effective rank comparable to $d$, or its spectrum matches a random-init control |
| H3 | Sense variation in the encoder is mainly invisible to the decoder (the direction BERT M1 pointed to) | S3 | different-sense $\Delta h$ is enriched in the visible subspace |
| H4 | The visible subspace depends on the decoding task | S3 | principal angles between task subspaces are near zero |
| H5 | Word information is conserved under re-quantization | S4 | accumulated Fisher at word completion differs systematically between codebooks after normalization |
| H6 | Attention has learned conjugate pairs that straddle the visible/invisible split | S5 | the straddle fraction is not above the random-pair baseline |
| H7 | Committing to a unit changes what later steps read from the source | S6 | Fisher of later steps is the same across branches |

Negative results are reported as findings.

---

## 7. Controls and statistics

- **FLAN vs. v1.1** (instruction tuning) and **ByT5 vs. v1.1** (codebook) as the main contrasts.
- **Random-subspace and PCA baselines** of matching dimension; **enrichment scores** for every subspace statistic.
- **Split-half** wherever the same positions define the subspace and the variation.
- **Shuffled-context** inputs for S3.
- **Sensitivity sweeps:** $K \in \{64, 128, 256\}$, $K_w \in \{32, 64\}$, threshold 90/95/99%.
- **Uncertainty:** bootstrap 95% CIs over sentences and pairs; Holm correction within the confirmatory set.
- Fixed seeds for sampling, subsampling, probes.

---

## 8. Implementation

**Stack:** Python 3.11, PyTorch (`torch.func.vmap` for batched VJPs), `transformers`, `datasets`, `nltk`, scikit-learn, scipy (real Schur form).

**Layout:**
```
codebook_geometry/
  models.py        # loaders, untied-embedding check, fp32, hooks
  fisher.py        # top-K head Fisher, batched VJP pull-back to all encoder positions,
                   #   score-function Fisher for words, accumulation over steps
  subspace.py      # local U/U⊥, enrichment, split-half, principal angles
  pairing.py       # Procrustes / least-squares E≈W_U M; S/Ω split; Darboux pairs
  tasks.py         # paraphrase, correction, span-corruption formatting; WiC, PAWS, noise
  experiments/
    s1_duality.py
    s2_readout_rank.py
    s3_sense.py
    s4_granularity.py
    s5_pairings.py
    s6_collapse.py
  stats.py
tests/
  test_fisher.py     # pulled-back Fisher vs. dense autograd Jacobian on a tiny config
  test_word_score.py # word score = sum of subword scores; beam enumeration correctness
  test_chain_rule.py # accumulated Fisher equals the sequence-level Fisher on a toy model
  test_pairing.py    # Schur reconstruction of Ω; Procrustes on synthetic data
  test_subspace.py   # projector properties, enrichment of random subspace ≈ 1
```

**Budget:**

| Item | Estimate |
|---|---|
| Fisher pull-back, base model, $K = 128$, ~2k sentences × ~20 steps | ~1–2 h |
| Word-level Fisher (beam + teacher forcing) | ~1 h |
| Large model (confirmatory subset) | ~3–4 h |
| ByT5 (longer sequences: ~4× steps per sentence) | ~2–3 h |
| S5 (weights only) | minutes |
| Model downloads (flan-t5-base 1 GB, -large 3 GB, t5-v1_1-base 1 GB, byt5-base 2.3 GB) | ~7.5 GB |
| Cached states and Fisher factors (fp16 on disk) | ~3–5 GB |
| Total disk | ~12 GB, 20 GB with headroom |

---

## 9. Milestones

| Milestone | Scope | Done when |
|---|---|---|
| M0 | `fisher.py`, `pairing.py`, tests | tests pass on flan-t5-base |
| M1 | S1, S5 (cheap; weights and single steps) | H1, H6 exploratory results |
| M2 | S2, S3 on flan-t5-base | H2–H4 exploratory; confirmatory versions frozen |
| M3 | S4 (FLAN words; ByT5 vs. v1.1) | H5 |
| M4 | S6 | H7 |
| M5 | confirmatory run on flan-t5-large | report |

---

## 10. Risks

1. **fp16 overflow in T5.** All runs in fp32.
2. **MPS gaps** (some linear algebra falls back to CPU). Schur and SVD on CPU.
3. **Teacher forcing** replaces the expectation over prefixes in the chain rule. Reported explicitly; S6 uses sampled branches to probe the difference.
4. **Top-$K$ truncation** of the head Fisher. $K$ sweep; report $\varepsilon$.
5. **Task confounds.** FLAN instructions live in the encoder input, so encoder states differ across tasks. S3's task comparison is between subspaces at the same source words, not identical states.
6. **Cross-model comparisons (S4.2)** cannot align spaces directly; only intrinsic, normalized quantities are compared.
7. **Paraphrase decoding** may copy the source verbatim. Filter outputs with high lexical overlap, or use a paraphrase prompt with an explicit rewording constraint.

---

## 11. References

- Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5, 2020); T5 v1.1 release notes
- Chung et al., *Scaling Instruction-Finetuned Language Models* (FLAN-T5, 2022)
- Xue et al., *ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models* (2022)
- Amari, information geometry: exponential families, Legendre duality, Fisher metric; Cramér–Rao bound
- Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021): QK and OV circuits
- nostalgebraist, *logit lens* (2020); Belrose et al., *Tuned Lens* (2023)
- Pilehvar & Camacho-Collados, *WiC* (2019); Zhang et al., *PAWS* (2019)
- Hao et al., *Coconut* (2024); Zhang et al., *Soft Thinking* (2025)
- Readout Geometry Study (BERT), M1 results: design lessons in §2.3

---

## Appendix A. Multilingual extension (out of scope for v0.1)

The same toolkit on mT0-base or NLLB-200-distilled-600M: language as codebook selection over a shared encoder space; lexical gaps as source positions whose accumulated Fisher saturates slowly or stays high-rank in the target language.
