# Readout Geometry Study: Is the Projection to Tokens a Reduction?

An inference-only study of pretrained masked language models. No training.

Version: 0.1 · Platform: MacBook Air M4 (PyTorch, MPS/CPU), fp32 for all geometry computations

---

## 1. Motivation and questions

A model maps a hidden state $h$ to a token in two steps:
$$h \;\xrightarrow{\ \text{readout}\ }\; p = \mathrm{softmax}(\text{logits}) \;\xrightarrow{\ \text{argmax / sample}\ }\; v \in V.$$

The first step is close to lossless, because the readout has full rank $d$ and softmax removes only a constant shift. The second step partitions the hidden space into cells and collapses each cell to a symbol. Each language is then a codebook over a shared meaning space: inexact translation equivalents are different partitions of the same space, and lexical gaps are regions with no nearby code.

The readout induces a Fisher metric on hidden space. Its large-eigenvalue directions are where top-k alternatives compete (visible to the token); its near-null directions are invisible to the token. A sampled token is a measurement of $h$ with information $F(h)$, so by Cramér–Rao the uncertainty about $h$ after collapse is at least $F^{-1}$ on the visible subspace and unbounded on the invisible one.

**Questions:**

| # | Question |
|---|---|
| Q1 | How much information is lost at each step: readout to the distribution, and collapse to one token? |
| Q2 | Where does contextual variation of a token go: into directions the readout sees, or into invisible ones? |
| Q3 | Are there global distinguished directions along which top-k alternatives vary (frequency, morphology, language, …)? |
| Q4 | Across languages: is language identity carried by visible directions and shared meaning by invisible ones? What happens at lexical gaps? |
| Q5 (optional) | What does a hard vs. soft (partial) collapse of one token do to the rest of the sentence? |

---

## 2. Definitions

### 2.1 Readout

For BERT-style MLM heads the readout is nonlinear:
$$g(h) = \mathrm{LN}\big(\mathrm{GELU}(W_t h + b_t)\big),\qquad \text{logits} = W g(h) + b,\qquad p = \mathrm{softmax}(\text{logits}),$$
where $W \in \mathbb{R}^{|V|\times d}$ is the (tied) output embedding with rows $w_v$.

### 2.2 Fisher metric

In head space ($g$):
$$F_g = W^\top\big(\mathrm{diag}(p) - pp^\top\big)W = \sum_v p_v\,(w_v - \bar w)(w_v - \bar w)^\top,\qquad \bar w = W^\top p.$$
So $F_g$ is exactly the probability-weighted covariance of output embeddings under $p$: the local spread of the top-k codebook.

Pulled back to hidden space: $F_h = J^\top F_g J$, with $J = \partial g/\partial h$.

**Computation without forming $d\times d$ matrices.** Truncate $p$ to the top-$K$ tokens (default $K = 256$; record the dropped mass $\varepsilon$) and form
$$\tilde A = \mathrm{diag}(\sqrt{p_{\text{top}}})\,(W_{\text{top}} - \mathbf{1}\bar w^\top) \in \mathbb{R}^{K\times d},\qquad F_g = \tilde A^\top\tilde A,\qquad F_h = (\tilde A J)^\top(\tilde A J).$$
$\tilde A J$ is computed as $K$ batched vector–Jacobian products (`torch.func.vmap`). The eigenpairs come from the SVD of a $K \times d$ matrix.

### 2.3 Visible and invisible subspaces

Let $\lambda_1 \ge \lambda_2 \ge \dots$ be the eigenvalues of $F$ (either $F_g$ or $F_h$; both are reported).
- **Visible subspace** $U(h)$: span of the top $r(h)$ eigenvectors, where $r(h)$ is the smallest $r$ with $\sum_{i\le r}\lambda_i \ge 0.95\,\mathrm{tr}F$. Projector $P_U$.
- **Invisible subspace** $U^\perp(h)$: its orthogonal complement.
- **Effective rank:** participation ratio $\mathrm{PR} = (\mathrm{tr}F)^2/\mathrm{tr}(F^2)$, and spectral-entropy rank $\exp H(\lambda/\textstyle\sum\lambda)$.

### 2.4 Aggregates over contexts

For a set of positions $S$ (all occurrences of a token type, all positions with a given output token, …):
- mean Fisher $\bar F_S = \frac1{|S|}\sum_{i\in S}F(h_i)$, with visible subspace $\bar U_S$ defined as in §2.3;
- contextual covariance $\mathrm{Cov}_S = \mathrm{Cov}_{i\in S}(h_i)$;
- **visible fraction of variation**
$$\rho_S = \frac{\mathrm{tr}(P_{\bar U_S}\,\mathrm{Cov}_S)}{\mathrm{tr}\,\mathrm{Cov}_S},$$
- **Fisher-weighted variation** (expected KL change of the prediction under contextual variation): $\kappa_S = \tfrac12\,\mathrm{tr}(\bar F_S\,\mathrm{Cov}_S)$.

---

## 3. Models

| Model | Role | Vocabulary | Notes |
|---|---|---|---|
| `bert-base-uncased` | main English model | 30,522 | MLM head with transform layer (§2.1) |
| `roberta-base` | robustness check | 50,265 | different tokenizer and training data |
| `xlm-roberta-base` | multilingual (Q4) | 250,002 | top-$K$ truncation is essential |
| random-init `bert-base` (same config) | control | 30,522 | separates architecture geometry from learned geometry |

Optional: `answerdotai/ModernBERT-base` as a recent English MLM.

Hidden states are taken from the last layer (the layer the head was trained on). Intermediate layers with the same head are a secondary, clearly labelled analysis (§10, risk 1).

---

## 4. Data

| Purpose | Dataset | Size used |
|---|---|---|
| General English contexts | FineWeb-Edu sample, sentence-split | 50k sentences (~1M positions; subsample for Fisher) |
| Polysemy with labels | WiC (Pilehvar & Camacho-Collados, 2019) | train + dev |
| Sense annotations | SemCor (WordNet senses) | full |
| Frequencies | token counts from the English sample | — |
| Parallel text | FLORES-200 dev/devtest | 2,009 sentences × {en, es, de, ru, zh, ar} |
| Word alignment | awesome-align (default) and SimAlign | on FLORES pairs |

Word-level analyses use the first subword of each word; a sensitivity check uses the subword mean.

---

## 5. Experiments

### E0. Projection vs. reduction (Q1)

Per position, compare how well $h$ can be recovered from:
1. the full distribution: ridge regression $h \leftarrow \log p$ (top-$K$ logits plus a residual bucket);
2. the top-$k$ distribution, $k \in \{1, 5, 20, 100\}$;
3. the collapsed token only: $h \leftarrow E[\arg\max p]$ (one-hot regression).

**Metric:** held-out $R^2$, overall and split by $P_U$ / $P_{U^\perp}$ components of $h$.

**Expected:** near-complete recovery from the full distribution, a sharp drop at $k = 1$, with the drop concentrated in $U^\perp$.

### E1. Fisher spectrum (Q1, Q3)

Per position: eigenvalue decay, $r(h)$, PR, spectral-entropy rank; their relation to $H(p)$, log token frequency, subword position (word-initial vs. continuation), and part of speech. Compare $F_g$ and $F_h$.

**Expected:** effective rank tracks $\exp H(p)$ and is far below $d$.

### E2. Where contextual variation goes (Q2)

For every input token type with ≥ 200 occurrences: $\rho_S$ and $\kappa_S$ (§2.4), conditioning on the **input** token.

**Baselines:**
- a random subspace of the same dimension $r$ (expected $\rho = r/d$);
- the top-$r$ principal components of all hidden states (the anisotropy baseline).

**Polysemy:**
- correlate $\rho_S$ with the WordNet sense count;
- on WiC pairs, compute the visible fraction of the difference vector $\Delta h$, same-sense vs. different-sense.

**Expected:** $\rho_S$ well below the PCA baseline (most contextual variation is invisible to the readout), and the different-sense differences more visible than same-sense ones (a sense change changes the substitutes).

### E3. Global distinguished directions (Q3)

Eigendecompose the corpus-mean Fisher $\bar F$ (over all positions) and the mean of top-k codebook covariances. Interpret the leading directions with linear probes and correlations:
- log frequency, casing, subword continuation;
- part of speech and morphology (number, tense);
- known outlier ("rogue") dimensions and the mean anisotropy direction.

For XLM-R: the language of the sentence.

**Expected:** a few global axes (frequency/norm, morphology, language) plus context-local semantic directions.

### E4. What a collapsed token measures (Q1, Q2)

Condition on the **output** token: positions grouped by $\arg\max p = v$, with masked input (true MLM prediction) and with visible input (self-prediction). Decompose $\mathrm{Cov}(h \mid v)$ into $\bar U$ and $\bar U^\perp$ components and compare the $\bar U$ part with $\bar F^{-1}$ restricted to $\bar U$ (the Cramér–Rao reference).

**Expected:** given the token, $h$ is tightly constrained in $\bar U$ (close to the Cramér–Rao scale) and broad in $\bar U^\perp$.

### E5. Cross-lingual (Q4)

XLM-R on FLORES with word alignments, for the pairs en–{es, de, ru, zh, ar}:
1. **Decomposition.** For aligned words, split $\Delta h = h_{\text{en}} - h_{\text{xx}}$ into the visible subspace $U(h_{\text{en}}) + U(h_{\text{xx}})$ and its complement.
2. **Retrieval test.** Cross-lingual sentence retrieval (mean-pooled $h$, cosine) using the full $h$, only $P_U h$, and only $P_{U^\perp} h$.
3. **Lexical gaps.** Compare $H(p)$ and PR at words with 1-to-many alignments (proxy for lexical gaps) against 1-to-1 aligned words.

**Expected:** language identity sits mainly in the visible part, so $U^\perp$-only retrieval matches or beats full $h$; gaps show higher entropy and effective rank.

### E6 (optional). Hard vs. soft collapse (Q5)

At a position $i$ with visible input, replace the input embedding by:
- the hard argmax token;
- the soft mixture $\sum_v p_v^{1/T}E_v / Z$ for $T \in \{0.5, 1, 2\}$, from the model's own self-prediction.

Measure the effect on all other positions $j$: the change in their predictive distribution, $\mathrm{KL}(p_j \| p'_j)$, and the visible and invisible components of $\Delta h_j$. Compare sequential collapse with Gibbs/MH sampling on coherence (PLL under the same model).

---

## 6. Hypotheses

| # | Hypothesis | Experiment | Falsified if |
|---|---|---|---|
| H1 | The readout to the distribution is nearly lossless; collapse loses most information, mainly in $U^\perp$ | E0 | recovery from argmax alone is close to recovery from the full $p$, or the loss is not concentrated in $U^\perp$ |
| H2 | The effective rank of $F$ is small and tracks $\exp H(p)$ | E1 | PR is comparable to $d$, or uncorrelated with entropy |
| H3 | Most contextual variation of a token is invisible to the readout | E2 | $\rho_S$ is not below the PCA baseline |
| H4 | Sense changes are more visible than same-sense variation | E2 (WiC) | no difference in visible fraction between same- and different-sense pairs |
| H5 | There are few global distinguished directions with interpretable content | E3 | the spectrum of $\bar F$ is flat, or probes find no structure |
| H6 | After collapse, $h$ is Cramér–Rao-constrained in $\bar U$ and free in $\bar U^\perp$ | E4 | the conditional spread is isotropic |
| H7 | Language is visible, shared meaning is invisible | E5 | $U^\perp$-only retrieval is clearly worse than full $h$ |
| H8 | Lexical gaps have higher entropy and effective rank | E5 | no difference from 1-to-1 words |
| H9 | Effects are learned, not architectural | all, random-init control | the random-init model shows the same patterns |

---

## 7. Controls and statistics

- **Random-init model** with the same architecture for every experiment (H9).
- **Random-subspace and PCA baselines** of matching dimension for every subspace statistic.
- **Shuffled-context baseline** for E2: tokens placed in randomly sampled sentences.
- **Truncation sensitivity:** $K \in \{64, 256, 1024\}$; report the dropped mass $\varepsilon$.
- **Threshold sensitivity:** visible-subspace threshold at 0.9 / 0.95 / 0.99 of $\mathrm{tr}F$.
- **Uncertainty:** bootstrap 95% CIs over sentences (E0, E1, E5) and over token types (E2–E4). Holm correction across the hypothesis table.
- **Seeds** fixed for sampling, subsampling and probes.

---

## 8. Implementation

**Stack:** Python 3.11, PyTorch (MPS where supported, CPU fallback for SVD), `transformers`, `datasets`, `nltk` (WordNet, SemCor), awesome-align, scikit-learn (ridge, probes).

**Layout:**
```
readout_geometry/
  models.py       # loading, head as g(h), hooks for hidden states
  fisher.py       # top-K truncation, A~ and A~J (vmap VJPs), SVD, U/U⊥, PR
  data.py         # corpora, sentence split, WiC, SemCor, FLORES, alignment
  cache.py        # hidden states and top-K (fp16 on disk, fp32 in compute)
  experiments/
    e0_reduction.py
    e1_spectrum.py
    e2_context.py
    e3_directions.py
    e4_collapse.py
    e5_crosslingual.py
    e6_soft_collapse.py
  stats.py        # bootstrap, Holm, baselines
tests/
  test_fisher.py  # F_g = A~ᵀA~ vs. dense formula on a small vocab; PSD; tr F = Σ p‖w − w̄‖²
  test_pullback.py# A~J vs. autograd Jacobian on a few positions
  test_subspace.py# projector properties, threshold monotonicity
```

**Budget:**

| Item | Estimate |
|---|---|
| Forward passes, 50k sentences × 3 models | minutes per model |
| Fisher per position ($K \times d$ SVD + $K$ VJPs), 200k sampled positions | ~0.5–1 h (CPU SVD) |
| E5 alignment + XLM-R | < 1 h |
| Total compute | a few hours |
| Disk: models (BERT 0.44 GB, RoBERTa 0.5 GB, XLM-R 1.1 GB) | ~2 GB |
| Disk: cached states (fp16, 1M positions × 768) and top-K | ~2–3 GB |
| Total disk | ~5 GB, 10 GB with headroom |

---

## 9. Milestones

| Milestone | Scope | Done when |
|---|---|---|
| M0 | `fisher.py` and tests | tests pass on BERT-base |
| M1 | E0, E1 on BERT-base + random-init control | H1, H2 decided |
| M2 | E2, E3, E4 on BERT-base, replicated on RoBERTa | H3–H6, H9 decided |
| M3 | E5 on XLM-R | H7, H8 decided |
| M4 (opt.) | E6 | report on soft vs. hard collapse |

---

## 10. Risks

1. **Intermediate layers.** The MLM head is trained on the last layer, so applying it to earlier layers (logit lens) is unreliable for BERT. Main results use the last layer only; a tuned-lens style per-layer affine probe is an optional extension.
2. **Top-$K$ truncation** biases $F$ toward the head of the distribution. Mitigated by the $K$ sweep and reporting $\varepsilon$.
3. **Nonlinear head.** $F_h$ depends on the LayerNorm Jacobian, which removes the norm direction; report $F_g$ and $F_h$ side by side.
4. **Alignment circularity.** Embedding-based aligners use similar models. Mitigated by comparing two aligners and restricting to high-confidence alignments.
5. **Subword effects.** Words split into several tokens behave differently. Mitigated by the first-subword vs. mean check and by reporting word-initial and continuation tokens separately.
6. **Anisotropy.** Hidden states share dominant directions that inflate any subspace statistic. Mitigated by the PCA baseline and by repeating E2 after removing the mean direction.

---

## 11. Relation to the Phase-Space Encoder

The Phase-Space Encoder fixed a global form/meaning split and a hand-built uncertainty relation. This study tests whether pretrained models already realize that split locally, through the Fisher geometry of their readout.
- If H1–H6 hold, the architectural constraint is largely a reparametrization of what training already finds, and the PSE direction is closed.
- If they fail, or the visible/invisible split is weak or unstable across contexts, there is a concrete reason to impose it architecturally, with a context-dependent $U(h)$ instead of a fixed one.

---

## 12. References

- Amari, information geometry; Cramér–Rao bound
- nostalgebraist, *interpreting GPT: the logit lens* (2020); Belrose et al., *Tuned Lens* (2023)
- Wendler et al., *Do Llamas Work in English? On the Latent Language of Multilingual Transformers* (2024)
- Ethayarajh, *How Contextual are Contextualized Word Representations?* (2019)
- Timkey & van Schijndel, *All Bark and No Bite: Rogue Dimensions in Transformer Language Models* (2021)
- Elhage et al., *Toy Models of Superposition* (2022)
- Huh et al., *The Platonic Representation Hypothesis* (2024)
- Pilehvar & Camacho-Collados, *WiC: the Word-in-Context Dataset* (2019); Miller et al., SemCor
- NLLB Team, FLORES-200 (2022); Dou & Neubig, *awesome-align* (2021); Jalili Sabet et al., *SimAlign* (2020)
- Goyal et al., *Exposing the Implicit Energy Networks behind Masked Language Models via Metropolis–Hastings* (2021); Wang & Cho (2019)
- Dai & Du, *An Energy-Based Perspective on Machine Learning*, arXiv:2611.14383 (2026)
