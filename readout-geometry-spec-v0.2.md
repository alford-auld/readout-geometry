# Readout Geometry Study: What Does a Token Measure?

An inference-only study of pretrained masked language models. No training.

Version: 0.2 · Platform: MacBook Air M4 (PyTorch, MPS/CPU), fp32 for all geometry computations

Supersedes `readout-geometry-spec.md` (v0.1). Section 12 lists what changed and why.

---

## 1. Motivation and questions

A model maps a hidden state $h$ to a token in three steps:
$$h \;\xrightarrow{\ \text{head transform}\ }\; g \;\xrightarrow{\ \text{linear + softmax}\ }\; p \;\xrightarrow{\ \text{argmax / sample}\ }\; v \in V.$$

- **$h \to g$** is a learned nonlinear map. It can lose information (GELU, LayerNorm).
- **$g \to p$** loses nothing: $W$ has full column rank $d < |V|$, so $g$ is recovered exactly from the logits. This is linear algebra, not a finding, and it is a unit test in this study (§8), not a hypothesis.
- **$p \to v$** partitions the space into cells and collapses each cell to a symbol.

The readout induces a Fisher metric on hidden space. Its large-eigenvalue directions are where the plausible alternatives at this position differ ("visible" to the token). Its near-null directions do not change the prediction ("invisible").

Much of what one can say about this metric holds for any softmax model with $|V| \gg d$, trained or not. The study is therefore built around controls: every claim is a contrast between the trained model and a control in which the same statistic is computed on something that cannot carry learned structure.

**Questions:**

| # | Question |
|---|---|
| Q1 | How much of $h$ survives each step, and in which directions is the loss at the collapse step? |
| Q2 | Is the contextual variation of a token enriched or depleted in the directions the readout sees? |
| Q3 | Are there global directions along which alternatives vary (frequency, morphology, language)? |
| Q4 | Across languages: is language identity carried by visible directions? What happens at lexical gaps? |
| Q5 (optional) | What does a hard or soft collapse of one token do to the rest of the sentence? |

---

## 2. Definitions

### 2.1 Readout

For BERT-style MLM heads:
$$u = W_t h + b_t,\qquad g(h) = \mathrm{LN}\big(\mathrm{GELU}(u)\big),\qquad \text{logits} = W g(h) + b,\qquad p = \mathrm{softmax}(\text{logits}),$$
where $W \in \mathbb{R}^{|V|\times d}$ is the tied output embedding with rows $w_v$.

### 2.2 Fisher metric

In head space:
$$F_g = W^\top\big(\mathrm{diag}(p) - pp^\top\big)W = \sum_v p_v\,(w_v - \bar w)(w_v - \bar w)^\top,\qquad \bar w = W^\top p.$$
$F_g$ is the covariance of output embeddings under $p$.

Pulled back to hidden space: $F_h = J^\top F_g J$, with $J = \partial g/\partial h$.

**Computation.** Truncate $p$ to the top $K$ tokens (default $K = 256$; record the dropped mass $\varepsilon$) and form
$$\tilde A = \mathrm{diag}(\sqrt{p_{\text{top}}})\,(W_{\text{top}} - \mathbf{1}\bar w^\top) \in \mathbb{R}^{K\times d},\qquad F_g = \tilde A^\top\tilde A,\qquad F_h = (\tilde A J)^\top(\tilde A J).$$

$J$ has a closed form, so $\tilde A J$ needs no automatic differentiation. With $x = \mathrm{GELU}(u)$, $\hat x = (x - \mathrm{mean}(x))/\sigma_x$ and LayerNorm gain $\gamma$:
$$J = \mathrm{diag}(\gamma)\,\frac{1}{\sigma_x}\Big(I - \tfrac1d\mathbf 1\mathbf 1^\top - \tfrac1d\hat x\hat x^\top\Big)\,\mathrm{diag}\big(\mathrm{GELU}'(u)\big)\,W_t.$$
The eigenpairs come from the SVD of the $K \times d$ matrix $\tilde A J$. The closed form is checked against autograd in the tests.

### 2.3 Visible and invisible subspaces

Let $\lambda_1 \ge \lambda_2 \ge \dots$ be the eigenvalues of $F$ ($F_g$ or $F_h$; both are reported).

- **Visible subspace** $U(h)$: span of the top $r(h)$ eigenvectors, with $r(h)$ the smallest $r$ such that $\sum_{i\le r}\lambda_i \ge 0.95\,\mathrm{tr}F$. Projector $P_U$.
- **Invisible subspace** $U^\perp(h)$: the orthogonal complement.
- **Effective rank:** participation ratio $\mathrm{PR} = (\mathrm{tr}F)^2/\mathrm{tr}(F^2)$ and spectral-entropy rank $\exp H(\lambda/\sum\lambda)$.

The 0.95 threshold is relative, so it defines $U(h)$ even when $\mathrm{tr}F$ is tiny. Every per-position result is therefore reported with $\mathrm{tr}F$ and $H(p)$, and split by condition (§2.5).

### 2.4 Subspace statistics

For a subspace $U$ of dimension $r$ and a positive semidefinite matrix $C$:

- **captured fraction** $\rho(U; C) = \mathrm{tr}(P_U C)/\mathrm{tr}\,C$;
- **enrichment** $\eta(U; C) = \rho(U; C)\,/\,(r/d)$, which is 1 for a random subspace.

For a set of positions $S$:

- mean Fisher $\bar F_S = \frac1{|S|}\sum_{i\in S}F(h_i)$, with visible subspace $\bar U_S$ as in §2.3;
- contextual covariance $\mathrm{Cov}_S = \mathrm{Cov}_{i\in S}(h_i)$;
- **Fisher-weighted variation** $\kappa_S = \tfrac12\,\mathrm{tr}(\bar F_S\,\mathrm{Cov}_S)$, the expected KL change of the prediction under contextual variation. It needs no threshold and is near zero where the prediction is insensitive.

### 2.5 Conditions

| Condition | Input at the position | Role |
|---|---|---|
| **Masked** | `[MASK]` | primary: this is the prediction the head was trained for, and $p$ has real spread |
| **Visible** | the original token | secondary: $p$ is close to one-hot, $\mathrm{tr}F$ is small, and $U(h)$ is set by low-probability alternatives |

Under the masked condition, positions are grouped by the original (hidden) token.

### 2.6 Controls

Every subspace statistic is reported next to these:

| Control | Construction | What it removes |
|---|---|---|
| **Random subspace** | random $r$-dimensional subspace | everything; gives $\eta = 1$ |
| **Mismatched subspace** | $U$ from a randomly chosen other position (or other token type) with the same $r$ | specificity to this position |
| **Permuted codebook** | same $p$, but the top-$K$ probabilities are assigned to $K$ random tokens | the geometric clustering of the alternatives |
| **Random-init model** | same architecture, untrained | everything learned |
| **Shuffled context** (E2) | tokens placed in randomly sampled sentences | the meaning of the context |
| **PCA subspace** | top $r$ principal components of all hidden states | nothing; this is the **ceiling** for captured global variance, reported for scale and never used as a pass/fail baseline |

---

## 3. Models

| Model | Role | Vocabulary | Notes |
|---|---|---|---|
| `bert-base-uncased` | main English model | 30,522 | head as in §2.1 |
| `roberta-base` | replication | 50,265 | different tokenizer and training data |
| `xlm-roberta-base` | multilingual (Q4) | 250,002 | top-$K$ truncation is essential |
| random-init `bert-base` | control | 30,522 | §2.6 |

Optional: `answerdotai/ModernBERT-base`.

Hidden states are taken from the last layer. Intermediate layers with the same head are out of scope for v0.2.

---

## 4. Data

| Purpose | Dataset | Size used |
|---|---|---|
| General English contexts | FineWeb-Edu sample, sentence-split | 50k sentences (about 1M positions; 200k sampled for Fisher) |
| Polysemy with labels | WiC (Pilehvar & Camacho-Collados, 2019) | train + dev |
| Sense counts | WordNet; SemCor for sense-annotated contexts | full |
| Frequencies | token counts from the English sample | n/a |
| Parallel text | FLORES-200 dev/devtest | 2,009 sentences × {en, es, de, ru, zh, ar} |
| Word alignment | awesome-align and SimAlign | on FLORES pairs |

Word-level analyses use the first subword of each word; a sensitivity check uses the subword mean. Masked-condition passes mask one sampled position per sentence copy (15% of positions per sentence over several copies), never several adjacent subwords of one word.

---

## 5. Experiments

### E0. Loss at each step (Q1), descriptive

Per position, held-out $R^2$ for recovering $h$ from:

1. $g$ (ridge, and a one-hidden-layer MLP): the loss in the head transform;
2. the top-$k$ distribution, $k \in \{1, 5, 20, 100\}$ (ridge on top-$k$ log-probabilities and token identities);
3. the token alone: the held-out mean of $h$ over positions with the same token, for both $v = \arg\max p$ and $v \sim p$.

Reported overall and for the components of $h$ in $U$ and $U^\perp$, under both conditions.

E0 produces numbers, not a pass/fail result. The directional claim is tested in E4.

### E1. Fisher spectrum (Q1, Q3)

Per position: eigenvalue decay, $r(h)$, PR, spectral-entropy rank, $\mathrm{tr}F$, and the ratio $\mathrm{PR}/\exp H(p)$. Relation to log token frequency, subword position and part of speech. $F_g$ against $F_h$.

$\mathrm{PR} \lesssim \exp H(p)$ is expected of any softmax model and is reported as a check. The test is the **permuted-codebook contrast**: with the same $p$ on random tokens, PR measures only the entropy; the trained model's PR is lower to the extent that the alternatives it considers lie close together in embedding space.

### E2. Where contextual variation goes (Q2)

For every token type with at least 200 occurrences, under both conditions:

- $\eta(\bar U_S; \mathrm{Cov}_S)$: enrichment of within-type (contextual) variation in the visible subspace;
- $\eta(\bar U_S; \mathrm{Cov}_{\text{all}})$: enrichment of overall hidden-state variation in the same subspace;
- their ratio, the **contextual visibility ratio**
$$\phi_S = \frac{\rho(\bar U_S; \mathrm{Cov}_S)}{\rho(\bar U_S; \mathrm{Cov}_{\text{all}})};$$
- $\kappa_S$.

$\phi_S < 1$ means that context moves a token's state mostly in directions the readout sees less than it sees variation in general; $\phi_S > 1$ means the opposite. Both outcomes are possible, and the controls of §2.6 give the reference values.

**Polysemy (WiC).** For each pair of contexts of the same word, with $\Delta h = h_1 - h_2$:

- visible fraction $\|P\,\Delta h\|^2/\|\Delta h\|^2$ with $P$ the projector on $U(h_1) + U(h_2)$, and its enrichment;
- Fisher-normalized difference $\Delta h^\top \bar F\,\Delta h\,/\,\|\Delta h\|^2$ with $\bar F = \tfrac12(F(h_1) + F(h_2))$;
- symmetric KL between the two predictive distributions (needs no subspace).

Each is scored as a classifier of same-sense against different-sense pairs (AUC), next to the cosine of $h_1, h_2$ as the standard baseline. Also: the correlation of $\phi_S$ with the WordNet sense count, controlling for log frequency.

### E3. Global directions (Q3), exploratory

Eigendecompose the corpus-mean Fisher $\bar F$ over masked positions. Compare its spectrum with the permuted-codebook and random-init versions. Probe the leading directions for log frequency, subword continuation, part of speech, number and tense, and compare probe accuracy with the same number of top PCA directions and of random directions. Report overlap with known outlier dimensions and the mean direction. For XLM-R: the language of the sentence.

E3 is exploratory: it yields a description and no entry in the confirmatory table.

### E4. What a collapsed token measures (Q1, Q2)

Group positions by the output token $v$ (argmax, and separately a sample from $p$), under both conditions. For each group, the **variance reduction** in a subspace $U$:
$$\mathrm{VR}(U) = 1 - \frac{\mathrm{tr}\big(P_U\,\mathrm{Cov}(h \mid v)\big)}{\mathrm{tr}\big(P_U\,\mathrm{Cov}(h)\big)}.$$

Compare $\mathrm{VR}(\bar U_v)$ with $\mathrm{VR}(\bar U_v^\perp)$ and with VR in the control subspaces of §2.6 (random, mismatched, PCA).

$\bar F_v^{-1}$ restricted to $\bar U_v$ is reported next to $\mathrm{Cov}(h \mid v)$ as a reference scale only. It is not a bound on this quantity: the Cramér–Rao inequality concerns estimators from samples, while $\mathrm{Cov}(h \mid v)$ is a posterior spread that also depends on the distribution of $h$ and can be tighter than $F^{-1}$.

### E5. Cross-lingual (Q4)

XLM-R on FLORES with word alignments, pairs en–{es, de, ru, zh, ar}, reported per pair. Pairs with different scripts have nearly disjoint vocabularies, so language is visible there almost by construction; en–es and en–de are the informative pairs.

1. **Language probe.** Linear language-identification accuracy from $P_{\bar U}h$, with $\bar U$ the top-$r'$ subspace of the corpus-mean Fisher, $r' \in \{8, 32, 128\}$, against a random and a PCA subspace of the same dimension.
2. **Retrieval.** Cross-lingual sentence retrieval (mean-pooled $h$, cosine) with: full $h$; the global visible subspace removed; only the global visible subspace; the per-position $U(h)$ removed. Controls of the same dimension: random directions removed, top PCA directions removed, and the language-mean difference removed (the standard centering baseline).
3. **Aligned-word decomposition.** For aligned words, the enrichment of $\Delta h = h_{\text{en}} - h_{\text{xx}}$ in $U(h_{\text{en}}) + U(h_{\text{xx}})$ against the same statistic for random non-aligned word pairs.
4. **Lexical gaps.** $H(p)$ and PR at words with 1-to-many alignments against 1-to-1 words, in a regression with log frequency, subword count and part of speech as covariates.

### E6 (optional). Hard and soft collapse (Q5)

At a position $i$ with visible input, replace the input embedding by the hard argmax token, or by the soft mixture $\sum_v p_v^{1/T}E_v / Z$ for $T \in \{0.5, 1, 2\}$ from the model's own masked prediction. Measure at every other position $j$: $\mathrm{KL}(p_j \| p'_j)$, and the enrichment of $\Delta h_j$ in $U(h_j)$. Compare sequential collapse with Gibbs/MH sampling on pseudo-log-likelihood under the same model.

---

## 6. Hypotheses

**Confirmatory.** Each is a contrast against a control, decided on the masked condition with `bert-base-uncased` and replicated on `roberta-base`.

| # | Hypothesis | Experiment | Falsified if |
|---|---|---|---|
| H2 | The alternatives a trained model considers are clustered: PR is lower than under the permuted codebook | E1 | the 95% CI of the median log ratio PR / PR(permuted) includes 0 |
| H3 | Contextual variation is depleted in the visible subspace relative to variation overall: $\phi_S < 1$ | E2 | the 95% CI of the median $\phi_S$ over token types includes or exceeds 1 |
| H4 | Sense changes are more visible than same-sense variation | E2 (WiC) | the AUC of the visible fraction has a 95% CI including 0.5 |
| H4b | Visibility adds to the standard measure | E2 (WiC) | a logistic model with cosine + visible fraction is no better than cosine alone (held-out AUC, paired bootstrap) |
| H6 | A token constrains $h$ more in its visible subspace: $\mathrm{VR}(\bar U_v) > \mathrm{VR}$ in the mismatched and random subspaces | E4 | the 95% CI of the median difference includes 0 for either control |
| H7 | Language identity is concentrated in the global visible subspace | E5.1, E5.2 | language-probe accuracy from $P_{\bar U}h$ does not exceed the PCA subspace of the same dimension on en–es and en–de, or removing $\bar U$ helps retrieval no more than removing the same number of PCA directions |
| H8 | Lexical gaps have higher entropy and effective rank | E5.4 | the 1-to-many coefficient has a 95% CI including 0 after covariates |
| H9 | The effects are learned | all | the random-init model shows an effect of the same sign and at least half the size for the hypothesis in question |

H9 is evaluated per hypothesis: a result in H2–H8 counts only if it passes its own H9 check.

**Descriptive (no pass/fail).**

| # | Quantity | Experiment |
|---|---|---|
| D1 | $R^2$ of $h$ from $g$, from top-$k$, and from the token, by subspace | E0 |
| D2 | $\mathrm{PR}/\exp H(p)$ and its relation to frequency and part of speech | E1 |
| D3 | Leading directions of $\bar F$ and what they encode | E3 |
| D4 | $\mathrm{Cov}(h \mid v)$ against the $\bar F_v^{-1}$ reference scale | E4 |

---

## 7. Statistics

- **Uncertainty:** bootstrap 95% CIs over sentences (E0, E1, E5) and over token types (E2–E4).
- **Multiplicity:** Holm correction across the confirmatory table (H2, H3, H4, H4b, H6, H7, H8).
- **Truncation sensitivity:** $K \in \{64, 256, 1024\}$, with the dropped mass $\varepsilon$.
- **Threshold sensitivity:** visible-subspace threshold at 0.9 / 0.95 / 0.99 of $\mathrm{tr}F$.
- **Anisotropy:** E2 and E4 are repeated after removing the mean hidden state and the top 3 principal directions.
- **Seeds** fixed for sampling, subsampling, masking and probes.

A confirmatory result is reported as holding only if it survives the $K$ and threshold sweeps with the same sign.

---

## 8. Implementation

**Stack:** PyTorch (MPS where supported, CPU for SVD), `transformers`, `datasets`, `nltk` (WordNet, SemCor), awesome-align, scikit-learn. Installed as a separate dependency group in the existing `uv` project so the MLX code is unaffected.

**Layout:**
```
readout_geometry/
  models.py       # loading, head split into h -> u -> g -> logits, random-init control
  fisher.py       # top-K truncation, A~, closed-form A~J, SVD, U/U⊥, PR, permuted codebook
  subspace.py     # rho, eta, phi, VR; random / mismatched / PCA controls
  data.py         # corpora, sentence split, masking, WiC, SemCor, FLORES, alignment
  cache.py        # hidden states and top-K (fp16 on disk, fp32 in compute)
  experiments/
    e0_loss.py
    e1_spectrum.py
    e2_context.py
    e3_directions.py
    e4_collapse.py
    e5_crosslingual.py
    e6_soft_collapse.py
  stats.py        # bootstrap, Holm
tests/
  test_fisher.py    # F_g = A~ᵀA~ vs. dense formula on a small vocab; PSD; tr F = Σ p‖w − w̄‖²
  test_pullback.py  # closed-form J vs. autograd Jacobian
  test_head.py      # g recovered exactly from logits (least squares on W); split head == HF head
  test_subspace.py  # projector properties, eta = 1 for random subspaces in expectation,
                    # threshold monotonicity, PR(permuted) vs. entropy on synthetic p
```

**Storage rule.** Per-position eigenvectors are not stored: at 200k positions × 32 vectors × 768 in fp16 they would take about 10 GB. Spectra and scalars are stored for all positions; subspace statistics are accumulated in the pass that computes the SVD; eigenvectors are kept only for the WiC pairs and the E5 aligned words.

**Budget:**

| Item | Estimate |
|---|---|
| Forward passes, 50k sentences, both conditions | minutes per model |
| Fisher per position ($K \times d$ SVD), 200k positions | 0.5–1 h per model (CPU SVD) |
| E5 alignment + XLM-R | under 1 h |
| Total compute | a few hours |
| Disk: models | about 2 GB |
| Disk: cached states (fp16, 1M positions × 768 × 2 conditions) and top-K | about 4 GB |
| Total disk | about 6 GB; the machine has 21 GB free |

These are estimates; nothing has been timed yet.

---

## 9. Milestones

| Milestone | Scope | Done when |
|---|---|---|
| **M0** | `models.py`, `fisher.py`, `subspace.py`, tests | tests pass on `bert-base-uncased` |
| **M1 (first slice)** | E1, E2 with WiC, on `bert-base-uncased` + random-init + permuted codebook | H2, H3, H4, H4b and their H9 checks decided |
| **Gate** | see below | go / stop |
| M2 | E0, E3, E4; replication of M1 and E4 on `roberta-base` | H6 decided; D1–D4 reported |
| M3 | E5 on XLM-R | H7, H8 decided |
| M4 (opt.) | E6 | report on soft against hard collapse |

**Gate after M1.** Continue to M2–M3 if at least one of H2, H3, H4 holds and passes its H9 check. If none does, the Fisher split carries no learned structure that the controls cannot explain; the study stops there and is written up as a negative result.

M0 and M1 are about half a day of implementation and about one hour of compute.

---

## 10. Risks

1. **Near-degenerate Fisher at visible positions.** With the input visible, $p$ is close to one-hot and $U(h)$ is set by tail probabilities. Mitigated by making the masked condition primary and reporting $\mathrm{tr}F$ and $\kappa$.
2. **Top-$K$ truncation** biases $F$ toward the head of the distribution and caps the rank at $K - 1$. Mitigated by the $K$ sweep and by reporting $\varepsilon$.
3. **Nonlinear head.** $F_h$ depends on the LayerNorm Jacobian, which removes the norm direction. $F_g$ and $F_h$ are reported side by side.
4. **Small visible dimension.** $r \ll d$, so absolute captured fractions are small whatever the model does. Mitigated by using enrichment and control contrasts everywhere, never raw fractions.
5. **Alignment circularity.** Embedding-based aligners use similar models. Mitigated by two aligners and high-confidence alignments only.
6. **Script confound in E5.** Different scripts make language visible by vocabulary alone. Mitigated by deciding H7 on en–es and en–de.
7. **Subword effects.** Mitigated by the first-subword against mean check and by reporting word-initial and continuation tokens separately.
8. **Anisotropy.** Mitigated by the PCA ceiling and the mean-and-top-3 removal rerun (§7).
9. **WiC surface forms.** The two contexts can contain different inflections of the target word, which changes the prediction regardless of sense. Mitigated by reporting pairs with identical surface form separately.

---

## 11. Relation to the Phase-Space Encoder

This study is a standalone question about pretrained models. It does not decide the Phase-Space Encoder (PSE) direction, for two reasons:

- The visible/invisible split is a decomposition into subspaces. The PSE postulates conjugate pairs with a per-mode uncertainty relation, which is a different structure; nothing measured here tests conjugacy.
- The evidence on the PSE is its own results: at 100M tokens the PSE with phase rotation reaches mask NLL 6.08 against 4.78 for BERT-small on the same data.

What the study can contribute to that line of work:

- If H3 and H6 hold with a clear margin over the controls, a "form-like" and a "meaning-like" part of the state exist in ordinary models as a local, context-dependent split. That argues against fixing the split globally in an architecture, as the PSE does.
- E6 asks the PSE's sampling question (hard against soft collapse) of a model that predicts well, which gives a reference point for the PSE's own sampler evaluation.

---

## 12. Changes from v0.1

| v0.1 | v0.2 | Reason |
|---|---|---|
| H1: readout to the distribution is nearly lossless | removed as a hypothesis; exact recovery of $g$ from logits is a unit test; E0 is descriptive and now measures $h \to g$ separately | $g$ is recoverable from logits by linear algebra, so the claim could not fail |
| H2: effective rank is small and tracks $\exp H(p)$ | H2: PR is lower than under a permuted codebook | $\mathrm{rank}\,F_g$ is capped by the support of $p$ for any softmax model |
| H3: $\rho_S$ below the PCA baseline | H3: contextual visibility ratio $\phi_S < 1$, with enrichment against random and mismatched subspaces; PCA kept as a ceiling | top-$r$ PCA maximizes captured variance, so the v0.1 criterion was nearly guaranteed |
| H4: different-sense pairs more visible | kept; scored by AUC, with H4b for value beyond cosine | makes the test quantitative and comparable to standard WiC baselines |
| H5: few global interpretable directions | moved to exploratory (D3) | "flat spectrum" and "no structure" were not operational criteria |
| H6: $h$ is Cramér–Rao-constrained in $\bar U$ | H6: variance reduction is larger in $\bar U_v$ than in control subspaces; $F^{-1}$ is a reference scale only | Cramér–Rao does not bound a posterior covariance; "not isotropic" is always true of hidden states |
| H7: $U^\perp$-only retrieval matches full $h$ | H7: language probe and retrieval against controls of the same dimension, with a global visible subspace; decided on same-script pairs | removing a few dozen of 768 directions barely changes a pooled vector, so the v0.1 test passed almost automatically |
| H8: lexical gaps | kept; regression with frequency, subword count and part of speech | 1-to-many alignment is confounded with these |
| Self-prediction positions as the default | masked condition primary, visible secondary | $F \approx 0$ at visible positions |
| $\tilde A J$ by `vmap` VJPs | closed-form Jacobian, tested against autograd | faster, and avoids `torch.func` on MPS |
| per-position eigenvectors cached | accumulated on the fly; kept only for WiC and E5 | about 10 GB otherwise |
| new controls | permuted codebook, mismatched subspace | separate learned structure from softmax geometry |
| §11: "if H1–H6 hold, the PSE direction is closed" | rewritten | H1–H3 of v0.1 hold for almost any softmax model; the split tested here is not the PSE's structure |
| milestones | gate after a first slice (M0–M1) | the first slice decides whether the remainder is worth building |

---

## 13. References

- Amari, information geometry; Cramér–Rao bound; van Trees inequality (Bayesian version)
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

Added in v0.2 from memory; titles and years to be verified before the report cites them:

- Yang et al., *Breaking the Softmax Bottleneck: A High-Rank RNN Language Model* (2018): the rank argument behind H2
- Park, Choe & Veitch, *The Linear Representation Hypothesis and the Geometry of Large Language Models* (2023): an inner product built from the covariance of unembeddings, close to $F_g$
- Libovický et al., *On the Language Neutrality of Pre-trained Multilingual Representations* (2020): the centering baseline in E5
- Yang et al., *A Simple and Effective Method To Eliminate the Self Language Bias in Multilingual Representations* (2021): removal of language-identity directions, the closest prior result to H7
