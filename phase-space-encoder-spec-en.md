# Phase-Space Encoder: Prototype Specification

A bidirectional encoder in which every token is a Gaussian state in the phase space $U \oplus U^\perp$ (form ⊕ meaning) with an irreducible uncertainty scale $\hbar$. Context acts as a measurement of meaning with minimal back-action on form.

Version: 0.2.1 · Target platform: MacBook Air M4, MLX, fp32

### Changelog

**0.2.1** (energy-based view, after Dai & Du 2026)
- Corruption rate is sampled per span, $p \sim \mathcal{U}(p_{\min}, p_{\max})$, with $1/p$ weighting of the mask component of the token loss, instead of a fixed $p = 0.15$ (§7, §8). Motivation: pseudolikelihood is not a likelihood bound, while averaging over masking ratios (masked discrete diffusion) is.
- Block B is motivated as one leapfrog step of a learned Hamiltonian, in the HMC sense (§5.2).
- Sentence embedding (§6.2) and the "meaning first" collapse order (§1) are stated as energy compositions.
- H4 gets a principled sampler: Metropolis-corrected collapse (§10).
- New ablation: fixed vs. sampled corruption rate.

**0.2**
- Block B: the per-mode scalar kick/drift shears are replaced by **wide gradient modules** (G-SympNet style, hidden width $m = 4n$) with low-rank FiLM context modulation. The model now learns cross-mode nonlinear features, the analog of a transformer MLP (§5.2).
- Covariance propagation through the wide modules uses the exact Jacobian diagonal plus a Hutchinson estimate of the off-diagonal leakage, floored so the constraint holds for any probe noise (§5.3).
- New ablations: v0.1 per-mode shears, hidden width, ancilla modes (§5.4, §10).
- Hyperparameters, tests, budget and risks updated.

**0.1**: initial specification.

---

## 1. Model postulates

1. **No symbol is unambiguous.** Meanings live in a latent space. Reducing a meaning to a symbol always leaves uncertainty about the meaning.
2. **The vocabulary fixes coordinates only in $U$** (form). Coordinates in $U^\perp$ (meaning) are undetermined for an isolated token.
3. **$U^\perp$ is conjugate to $U$**, not merely orthogonal: $\dim U = \dim U^\perp = n$, and $U \oplus U^\perp$ carries the symplectic form $\omega = \sum_j da_j \wedge db_j$. This yields an uncertainty relation for every mode pair.
4. **Context is a measurement of meaning.** More context makes meaning sharper and form broader: typos, synonyms, near-homophones.
5. **Sentence meaning is stored in the relations between tokens** (total correlation). Collapsing tokens independently destroys it. The safe collapse order is meaning $z$ first, then the tokens. In energy terms, this is the conditional-independence composition $E(x \mid z) = \sum_i E_i(x_i \mid z)$: once $z$ is fixed, the joint energy decomposes into per-token terms, so independent collapse is exact.
6. **Weights are a point estimate (MLE).** Uncertainty is modeled only in the states.

---

## 2. Notation

| Symbol | Meaning |
|---|---|
| $n$ | number of modes; state width $2n$ |
| $a \in \mathbb{R}^n$ | form coordinates ($U$) |
| $b \in \mathbb{R}^n$ | meaning coordinates ($U^\perp$) |
| $s^a_j, c_j, s^b_j$ | covariance of mode $j$: $\Sigma_j = \begin{pmatrix} s^a & c\\ c & s^b\end{pmatrix}$ |
| $\hbar$ | scale of irreducible ambiguity (learnable scalar, parametrized as $\log\hbar$) |
| $L$ | sequence length |
| $V$ | vocabulary, $\lvert V\rvert = 16\text{k}$ |

---

## 3. Token state

Position $i$ stores:
- the mean $\mu_i = (a_i, b_i) \in \mathbb{R}^{2n}$;
- a block-diagonal covariance with 3 numbers per mode, $(s^a, c, s^b)$.

That is $5n$ numbers per position.

**Robertson–Schrödinger constraint (per mode):**
$$D_j := s^a_j s^b_j - c_j^2 \;\ge\; \hbar^2/4,\qquad s^a_j, s^b_j > 0.$$

**Cross-mode correlations** are discarded after every operation by projecting onto the block diagonal. This is valid because the marginal of a valid Gaussian state is itself valid (mean field over modes).

---

## 4. Embedding (vocabulary)

For a token $x$:
$$a = E_U[x],\quad b = 0,\quad s^a_j = \tfrac{\hbar}{2}e^{-2\rho_j(x)},\quad s^b_j = \tfrac{\hbar}{2}e^{2\rho_j(x)},\quad c_j = 0,$$
where $\rho(x) = \rho_{\min} + \mathrm{softplus}(P[x])$ is how strongly the symbol is bound to its form.

Vocabulary parameters: $E_U \in \mathbb{R}^{|V|\times n}$ and $P \in \mathbb{R}^{|V|\times n}$. Meaning is not stored.

**Mask:** a thermal state with $a = a_{\text{mask}}$, $b = 0$, $s^a = s^b = \nu_{\text{mask}} \gg \hbar/2$, $c = 0$.

**Position:** only through RoPE on the attention $q, k$; it does not enter the state.

---

## 5. Layer block

```
state ──► [A] context measurement ──► [B] symplectic MLP ──► state'
```

6 blocks. There is no LayerNorm on the state, because it is not symplectic. Scale is controlled by the squeezing in B and by the constraint.

### 5.1 [A] Context as a measurement of meaning

**Projections.** $q_i = W_q\mu_i$, $k_i = W_k\mu_i$ (per head, $H = 4$, head size $n_h = 32$). Projection variances use squared weights (no cross-mode terms):
$$\sigma^q_i = W_q^{\odot 2}\,\mathrm{diag}(\Sigma_i),\qquad \sigma^k_i = W_k^{\odot 2}\,\mathrm{diag}(\Sigma_i).$$

**Score as Gaussian overlap.** Three variants by cost:

| Variant | Formula | Cost |
|---|---|---|
| v0 (baseline) | $\ell_{ik} = q_i^\top k_k/\sqrt{n_h}$ | matmul |
| v1 (default) | $\ell_{ik} = -\tfrac12\sum_h \frac{(q_{ih}-k_{kh})^2}{\sigma^k_{kh}} - \tfrac12\sum_h\log\sigma^k_{kh}$ | separable → 3 matmuls |
| v2 | $\ell_{ik} = -\tfrac12\sum_h \frac{(q_{ih}-k_{kh})^2}{\sigma^q_{ih}+\sigma^k_{kh}} - \tfrac12\sum_h\log(\sigma^q_{ih}+\sigma^k_{kh})$ | $O(L^2 n_h)$ elementwise |

$\alpha_{ik} = \mathrm{softmax}_k(\ell_{ik})$. RoPE is applied to $q, k$ before the score is computed.

**Meaning message (product of Gaussians).** Head $h$ owns its own block of modes $\mathcal{M}_h$ ($n/H$ modes).
- Each token's own certainty about meaning: $\Lambda_k = g \odot (1/s^b_k)$, where $g = \mathrm{softplus}(\cdot)$ is a learnable gain.
- Measurement precision: $\lambda_i = \sum_k \alpha_{ik}\Lambda_k$.
- Observed meaning: $\beta_i = \lambda_i^{-1}\sum_k \alpha_{ik}\,\Lambda_k\odot(W_v\mu_k)$, with $W_v: \mathbb{R}^{2n}\to\mathbb{R}^n$.

**Measuring $b$ (per-mode Kalman update)** with minimal back-action:
$$\kappa = \frac{\lambda}{1 + \lambda s^b},\qquad r = \beta - \mu_b,$$
$$\mu_a \leftarrow \mu_a + \kappa\,c\,r,\qquad \mu_b \leftarrow \mu_b + \kappa\,s^b\,r,$$
$$s^a \leftarrow s^a - \kappa c^2 + \tfrac{\hbar^2}{4}\lambda,\qquad c \leftarrow \frac{c}{1+\lambda s^b},\qquad s^b \leftarrow \frac{s^b}{1+\lambda s^b}.$$

**Lemma (constraint preservation).** Let $\delta = 1/(1+\lambda s^b)$. After the Kalman step, $D' = \delta D$. After adding $\tfrac{\hbar^2\lambda}{4}$ to $s^a$:
$$D'' = \delta\big(D + \tfrac{\hbar^2}{4}\lambda s^b\big) \ge \delta\cdot\tfrac{\hbar^2}{4}(1+\lambda s^b) = \tfrac{\hbar^2}{4}.$$
The constraint is preserved exactly, for any $c$.

Consequences:
- more context (larger $\lambda$) gives sharper meaning and broader form;
- the shift of $\mu_a$ through $c$ produces typo correction whenever form and meaning are correlated.

**Context output for block B:** $\mathrm{ctx}_i = [\beta_i,\ \log\lambda_i]$, held fixed during block B (Hartree approximation).

### 5.2 [B] Symplectic MLP

A composition of exactly symplectic maps, in the spirit of SympNets.

**Energy-based reading.** The kick → mix → drift sequence has the structure of one leapfrog step of Hamiltonian Monte Carlo, where the Hamiltonian is $H(x, v) = E(x) + \tfrac12\|v\|^2$ and the integrator is reversible and volume-preserving. Here form $a$ plays the role of position, meaning $b$ the role of momentum, and the learned potentials $\Phi, \Psi$ (modulated by context) replace the fixed energy and kinetic terms. A stack of blocks B is therefore a learned, context-dependent HMC trajectory in phase space, and block A is the observation step that HMC lacks. This is the main justification for keeping B exactly symplectic: it inherits reversibility and volume preservation, which is what makes the covariance propagation and the uncertainty constraint consistent.

Means go through the exact map; covariances go through its Jacobian, per mode, at $O(1)$ per mode. The Jacobian of a symplectic map is symplectic, so the constraint is preserved.

1. **Passive mixing** with $Q \in O(n)$ (Cayley: $Q = (I-A)(I+A)^{-1}$ with skew-symmetric $A$, computed once per step): $a\leftarrow Qa$, $b \leftarrow Qb$. Covariances: $s'_j = \sum_k Q_{jk}^2 s_k$, separately for the channels $s^a, c, s^b$ (a matmul with $Q^{\odot2}$).

2. **Context-dependent squeezing** with $r = r_{\max}\tanh(W_r\,\mathrm{ctx}_i)$:
$$a \leftarrow e^{r}a,\ \ b\leftarrow e^{-r}b,\qquad s^a\leftarrow e^{2r}s^a,\ \ s^b\leftarrow e^{-2r}s^b,\ \ c \text{ unchanged}.$$

3. **Wide kick (shift meaning by form).** Gradient of a scalar potential with hidden width $m$:
$$\Phi(a) = \sum_{l=1}^{m}\gamma_l\,\mathrm{softplus}(K_l^\top a + \beta_l),\qquad K \in \mathbb{R}^{m\times n},$$
$$b \leftarrow b + \nabla\Phi(a) = b + K^\top\big(\gamma\odot\sigma(Ka+\beta)\big),\qquad \sigma = \mathrm{sigmoid}.$$
Structurally this is an MLP of width $m$ with tied input/output weights ($K$, $K^\top$). It is exactly symplectic because it is the gradient of a scalar potential, and its Hessian
$$A = \nabla^2\Phi(a) = K^\top \mathrm{diag}(d)\,K,\qquad d = \gamma\odot\sigma\odot(1-\sigma),$$
is dense across modes, so the module learns cross-mode features. $\gamma$ is sign-unrestricted.

   **Context modulation (low-rank FiLM):** $[\gamma, \beta] = [\gamma_0, \beta_0] + U\,\mathrm{GELU}(W\,\mathrm{ctx}_i)$, with $W: \mathbb{R}^{2n}\to\mathbb{R}^{r_F}$, $U: \mathbb{R}^{r_F}\to\mathbb{R}^{2m}$, $r_F = 32$. $\gamma$ is clipped to $[-\gamma_{\max}, \gamma_{\max}]$.

4. **Passive mixing** with $Q'$.

5. **Wide drift (shift form by meaning):** analogous, with its own $K'$, $\gamma'$, $\beta'$:
$$a \leftarrow a + \nabla\Psi(b) = a + K'^\top\big(\gamma'\odot\sigma(K'b+\beta')\big),\qquad B = \nabla^2\Psi(b).$$

Block B is invertible (each shear is inverted by subtracting the same gradient), so its activations can be recomputed during backprop. Only the outputs of block A need to be stored.

### 5.3 Covariance propagation through the wide modules

The kick has Jacobian $\begin{pmatrix} I & 0\\ A & I\end{pmatrix}$. With a block-diagonal input covariance ($\Sigma_{aa} = \mathrm{diag}(s^a)$, $\Sigma_{ab} = \mathrm{diag}(c)$, $\Sigma_{bb} = \mathrm{diag}(s^b)$), the exact per-mode blocks of $J\Sigma J^\top$ are:
$$s^a_j \leftarrow s^a_j,\qquad c_j \leftarrow c_j + A_{jj}\,s^a_j,\qquad s^b_j \leftarrow s^b_j + 2A_{jj}\,c_j + u_j,\qquad u_j = \sum_k A_{jk}^2\, s^a_k,$$
with the original $c_j$ in the $s^b$ update.

**Cost-efficient evaluation** (never materialize $A$, which would cost $O(n^2 m)$ per token):
- **Diagonal (exact):** $\mathrm{diag}(A) = (K^{\odot 2})^\top d$, at $O(nm)$.
- **Leakage $u$ (Hutchinson):** with Rademacher probes $z^{(p)} \in \{\pm1\}^n$, $w^{(p)} = A\big(\sqrt{s^a}\odot z^{(p)}\big) = K^\top\big(d\odot K(\sqrt{s^a}\odot z^{(p)})\big)$, at $O(nm)$ per probe. Then $\hat u_j = \frac1P\sum_p \big(w^{(p)}_j\big)^2$ is unbiased: $\mathbb{E}[\hat u_j] = u_j$.
- **Floor:** $u_j \leftarrow \max\big(\hat u_j,\ A_{jj}^2\,s^a_j\big)$.

**Lemma (validity under any probe noise).** The floored update dominates the update of the per-mode shear with $h_j = A_{jj}$, which is an exact symplectic map of mode $j$ and therefore preserves $D_j \ge \hbar^2/4$. Since $D_j = s^a_j s^b_j - c_j^2$ is increasing in $s^b_j$, any $u_j \ge A_{jj}^2 s^a_j$ also preserves the constraint.

The drift is symmetric: $B$ in place of $A$, the roles of $(s^a, s^b)$ swapped, and $u'_j = \sum_k B_{jk}^2 s^b_k$.

**Modes** (`cov_mode` config):

| Mode | Leakage term | Use |
|---|---|---|
| `exact` | $u_j$ from materialized $A$ | tests, small $n$, evaluation |
| `hutchinson` (default) | $\max(\hat u_j, A_{jj}^2 s^a_j)$, $P = 2$ (training), $P = 8$ (late training) | training |
| `diag` | $A_{jj}^2 s^a_j$ (mean field) | ablation; cheapest, underestimates leakage |

### 5.4 Ablation: ancilla modes

An alternative source of hidden features in a quantum-inspired form. Append $m_a$ ancilla modes in the vacuum state ($\mu = 0$, $s^a = s^b = \hbar/2$, $c = 0$), mix the $n + m_a$ modes with a shared $Q \in O(n + m_a)$, apply per-mode (v0.1) shears in the wide space, mix back, then discard the ancillas (partial trace). Discarding is a valid channel: it lowers purity and provides the dissipation that purely symplectic layers lack. It is more expensive than §5.2 because covariances are tracked on $n + m_a$ modes, so it is kept as an ablation only.

---

## 6. Outputs

### 6.1 Token decoding (Gaussian POVM over $U$)

$$\log p(v\mid i) = -\tfrac12\sum_j \frac{(\mu_{a,j} - E_{U,vj})^2}{s^a_j + \sigma_m^2} - \log Z_i.$$
This expands into two matmuls: one with $E_U$ (linear term) and one with $E_U^{\odot2}$ (quadratic term). $\sigma_m$ is a learnable measurement resolution. The table $E_U$ is shared with the input.

### 6.2 Sentence embedding

$$\Sigma_K = \tau\Big(\sum_i \Lambda_i\Big)^{-1},\qquad \mu_K = \Big(\sum_i\Lambda_i\Big)^{-1}\sum_i\Lambda_i\odot b_i.$$
$\tau$ is a learnable temperature. It compensates for the tokens not being independent; without it $\Sigma_K$ is overconfident.

**Energy-based reading.** This is an AND composition: the sentence energy is the sum of per-token quadratic energies $E_i(z) = \tfrac12 (z - b_i)^\top\Lambda_i(z - b_i)$. Weights on composed energies act as inverse temperatures, and separately produced energies need not share a scale, so $\tau$ (a global inverse temperature on the composed energy) is required, not cosmetic.

---

## 7. Data and noise

**Corpus:** ~100M tokens from a few FineWeb-Edu (sample) shards, English. Spans of ≤ 128 tokens, cut at sentence boundaries.

**Tokenizer:** BPE 16k (HF `tokenizers`), trained on a 10M-token subset. Option: 8k, to save on logits.

**Token-level noise** (generated on the fly; alignment is preserved). The fraction of corrupted positions is **sampled per span**: $p \sim \mathcal{U}(p_{\min}, p_{\max})$ with $p_{\min} = 0.05$, $p_{\max} = 0.8$. A fixed $p = 0.15$ (v0.2) gives a pseudolikelihood-type objective, which is not a likelihood bound; averaging over corruption rates, as in masked discrete diffusion, is (for the mask component; see §8). The type mix below is applied within the sampled $p$:

| Type | Share | How |
|---|---|---|
| typo-like | 30% | replace with a vocabulary token at small edit distance (precomputed neighbor table, top-8) |
| synonym | 25% | single-token WordNet synonyms (precomputed table) |
| random replacement | 15% | uniform over the vocabulary |
| mask | 30% | thermal state |

All corrupted positions plus 10% of clean positions contribute to the token loss.

Out of scope for v0.1: word-level noise with retokenization (needs alignment, e.g. via CTC).

---

## 8. Training

**Loss:**
$$\mathcal{L} = \mathcal{L}_{\text{tok}} + \alpha\,\mathcal{L}_{\text{sent}} + \gamma\,\mathcal{L}_{\text{rec}}.$$

- $\mathcal{L}_{\text{tok}}$: NLL of the original token through the POVM decoder. Mask-corrupted positions are weighted by $w(p) = \min(1/p,\ w_{\max})$, $w_{\max} = 10$, which is the masked-diffusion ELBO weighting averaged over the sampled rate $p$. Substitution-corrupted positions (typo, synonym, random) and clean positions keep weight 1: for them the bound argument does not apply, and they remain a denoising (pseudolikelihood-type) term.
- $\mathcal{L}_{\text{sent}}$: InfoNCE between two independently corrupted views of the same span (as in SimCSE). Similarity is the expected likelihood kernel: $\log\mathcal{N}(\mu_{K}^{(1)};\ \mu_K^{(2)},\ \Sigma_K^{(1)}+\Sigma_K^{(2)})$.
- $\mathcal{L}_{\text{rec}}$: factorized reconstruction $\prod_i p(\tilde x_i\mid \mu_K, \mathrm{pos}_i)$ with a small MLP. This forces $z$ to absorb the total correlation.

$\alpha = 0.1$, $\gamma = 0.1$ (tuned on the 10M run).

**Hyperparameters:**

| Parameter | Value |
|---|---|
| $n$ (modes) | 128 |
| Blocks | 6 |
| Heads | 4 ($n_h = 32$) |
| Hidden width of gradient modules $m$ | $4n = 512$ ($8n$ for the parameter-matched run) |
| FiLM rank $r_F$ | 32 |
| $\gamma_{\max}$ | 1.0 |
| Hutchinson probes $P$ | 2 (training), 8 (last 10% of steps), `exact` at evaluation |
| Non-embedding parameters | ≈ 2.2M at $m = 4n$; ≈ 3.4M at $m = 8n$ (BERT-small at $d = 256$, 6 layers: ≈ 4.7M) |
| Sequence length | 128 |
| Batch | 64 spans |
| Steps for 100M tokens | ≈ 12.2k |
| Optimizer | AdamW, lr 1e-3, 1k warmup, cosine, wd 0.01 |
| Precision | fp32 (covariances near $\hbar^2/4$ are precision-sensitive) |
| $r_{\max}$ | 2 |
| $\rho_{\min}$ | 0.1 |
| Initialization | B blocks ≈ identity (skew $A = 0$ in Cayley, $\gamma_0 = 0$, $U = 0$), $K \sim \mathcal{N}(0, 1/n)$, $\log\hbar = 0$ |

Numerical safeguard: variances are stored directly. After every block, check $D_j \ge \hbar^2/4 - \varepsilon$ (an assert in debug mode, a violation counter during training).

---

## 9. Implementation

**Stack:** Python 3.11+, MLX (`mx.compile` to fuse elementwise chains), `tokenizers`, `datasets`, `nltk` (WordNet). Baselines may use PyTorch MPS.

**Project layout:**
```
phase_encoder/
  ops.py        # Gaussian ops: kalman_measure, squeeze, mix,
                #   wide_kick, wide_drift, hessian_diag, hutchinson_leakage,
                #   mode_kick/mode_drift (v0.1 ablation), ancilla_block (ablation)
  model.py      # Embedding, BlockA, BlockB, Encoder, POVMDecoder, SentenceHead
  noise.py      # neighbor and synonym tables, corruptor
  data.py       # shards → tokens → spans (uint16 memmap)
  train.py
  eval/
    hypotheses.py
    sts.py
tests/
  test_constraint.py
  test_symplectic.py
  test_invertibility.py
  test_kalman.py
  test_readout.py
  test_hutchinson.py
```

**Required tests:**
1. **Constraint:** for random valid states, every operation (Kalman, mix, squeeze, kick, drift, projection) preserves $D_j \ge \hbar^2/4$.
2. **Symplecticity of block B:** for small $n$, the numerical Jacobian of the means satisfies $J^\top\Omega J = \Omega$.
3. **Covariance consistency:** the covariance propagated through B matches $J\Sigma J^\top$ (projected onto blocks).
4. **Invertibility of B:** $B^{-1}(B(x)) = x$ to fp32 precision.
5. **Kalman:** matches the closed form and the lemma in §5.1.
6. **Readout:** $\sum_v p(v\mid i) = 1$; as $s^a\to 0$ and $\sigma_m \to 0$ the decoder degenerates to nearest neighbor.
7. **Wide modules:** the means map of a wide kick/drift is symplectic ($J^\top\Omega J = \Omega$ numerically, small $n$); `hessian_diag` matches $\mathrm{diag}(A)$ from the materialized Hessian.
8. **Hutchinson:** the mean of $\hat u$ over many probes converges to the exact $u$ (relative error < 1% at $P = 4096$); with the floor, the constraint holds for every individual probe draw, including adversarially small $\hat u$.
9. **Mode equivalence:** `exact` and `hutchinson` with large $P$ produce matching covariances; `diag` is never above `exact` in $s^b$.

---

## 10. Hypotheses and experiments

| # | Hypothesis | Measurement | Falsified if |
|---|---|---|---|
| H1 | Ambiguity is irreducible | learned $\hbar$; ablation with $\hbar \to 0$ fixed | $\hbar \to 0$ with no quality loss |
| H2 | More context → broader form | $\mathbb{E}\,H(p(\cdot\mid i))$ on clean input with context truncated to a window $k$; compared with BERT-small (self-prediction without mask) | entropy does not grow with $k$ |
| H3 | Typo correction goes through the correlation $c$ | accuracy of recovering typo/synonym corruptions; ablation $c \equiv 0$ | the ablation does not hurt |
| H4 | $z$ absorbs the total correlation | $\mathcal{L}_{\text{rec}}$ NLL; coherence of samples under three collapse schemes: independent, "$z$ first, then tokens", and Metropolis-corrected (proposals from independent collapse, accepted with the MH ratio under the model's pseudo-energy, which cancels the partition function); coherence measured by PLL under a reference MLM | "$z$ first" is no better than independent collapse, and no closer to the MH-corrected scheme |
| H5 | Sentence embedding quality | STS-B (Spearman) vs. TSDAE and SimCSE-small at the same budget | clearly worse than baselines |
| H6 | Uncertainty is calibrated | ECE of the token posterior; correlation of $\mathrm{tr}\,\Sigma_K$ with paraphrase embedding spread | calibration no better than baseline |
| H7 (opt.) | Poetry is squeezed in form, technical prose in meaning | distribution of $r$ and $s^a/s^b$ on poetry vs. technical corpora | no difference |

**Baselines:** BERT-small of the same width ($d = 256$, 6 layers) with the same noise; TSDAE; SimCSE-small.

**Architecture ablations (0.2):**

| Ablation | Question |
|---|---|
| v0.1 per-mode shears vs. wide modules ($m = 4n$) | do cross-mode nonlinear features matter for H2–H5? |
| $m \in \{4n, 8n\}$ | width scaling; $8n$ is the parameter-matched comparison with BERT-small |
| `cov_mode` ∈ {`diag`, `hutchinson`, `exact`} | does off-diagonal leakage in the covariance affect calibration (H6) and $\hbar$ (H1)? |
| ancilla modes (§5.4) vs. wide modules | do dissipation and partial trace help compared with purely symplectic features? |
| fixed $p = 0.15$ vs. sampled $p$ with $1/p$ weighting (0.2.1) | does the bound-like objective improve token NLL, calibration (H6) and the learned $\hbar$ (H1)? |

---

## 11. Budget

**Compute for 100M tokens:**

| Component | FLOP |
|---|---|
| Blocks (v0.1 part, including covariance overhead) | ~4.5e15 |
| Wide gradient modules, $m = 4n$, $P = 2$ (means, diag, Hutchinson) | ~3.3e15 |
| Attention | ~2.4e14 |
| POVM logits (16k) | ~2.5e15 |
| Total | ~1.05e16 (≈ 1.5× v0.1) |

On an M4 Air at an effective 0.5–1 TFLOPS: **3–9 hours per run**, with the fanless chassis throttling under sustained load, so expect the upper end. The $m = 8n$ run adds roughly another 3e15 FLOP. Run on power with `caffeinate -i`. Debug runs on 10M tokens: 15–40 minutes. Baselines: 1–3 hours each.

**Memory:** a few GB at batch 64×128.

**Disk:**

| Item | Size |
|---|---|
| Source shards | 0.3–0.5 GB (remove from the HF cache after tokenization) |
| Tokenized corpus | ~0.2 GB |
| Checkpoints (5–10) | < 1 GB |
| Baselines | < 1 GB |
| Environment | ~0.5 GB (+1 GB with PyTorch) |
| **Total** | ~3 GB; 5–10 GB with headroom |

---

## 12. Milestones

| Milestone | Scope | Done when |
|---|---|---|
| M0 | `ops.py`, model, tests from §9 | all tests pass |
| M1 | data, noise, 10M-token run | loss decreases, zero constraint violations, $\hbar$ does not collapse |
| M2 | 100M-token run, baselines | checkpoints and logs |
| M3 | H1–H6 (H7 optional) | report with tables and ablations |

---

## 13. Risks

1. **Block-diagonal covariance over modes** loses cross-mode form–meaning correlations. Mitigation: a rank-$k$ correction to $\Sigma$.
2. **Linearization in block B** is exact only for quadratic potentials. Mitigation: per-mode unscented transform (3 sigma points).
3. **Gaussianity** cannot distinguish a coherent superposition of readings from a mixture (interference needs complex amplitudes). Out of scope for v0.1.
4. **Collapse $\hbar \to 0$**: the model ignores the constraint. This is not a bug but a negative result for H1.
5. **Overconfident $\Sigma_K$** because tokens are dependent. Mitigation: temperature $\tau$, attention pooling.
6. **No LayerNorm**, so scale may be unstable. Mitigation: bound $r_{\max}$, clip $\gamma$, initialize near identity.
7. **Hutchinson noise** makes covariances stochastic and adds gradient variance. Mitigation: more probes late in training, `exact` at evaluation, the floor keeps every draw valid.
8. **Tied weights** ($K$, $K^\top$) give the wide modules half the parameters of an untied MLP of the same width. This is the price of exact symplecticity. Mitigation: the $m = 8n$ parameter-matched run.

---

## 14. References

- Robertson–Schrödinger relation, Williamson normal form; de Gosson, *The symplectic camel and the uncertainty principle* (2009)
- Maassen & Uffink, entropic uncertainty relations (1988)
- Jin et al., *SympNets* (2020), including gradient (G-) modules; Greydanus et al., *Hamiltonian Neural Networks* (2019); Galimberti et al., Hamiltonian DNNs
- Hutchinson, stochastic trace/diagonal estimation (1989); Perez et al., *FiLM* (2018)
- Dai & Du, *An Energy-Based Perspective on Machine Learning*, arXiv:2611.14383 (2026): unified contrastive view of learning methods, energy composition (AND / OR / NOT, conditional independence, energies as inverse temperatures), HMC with leapfrog, pseudolikelihood vs. masked discrete diffusion
- Sahoo et al., *Simple and Effective Masked Diffusion Language Models* (MDLM, 2024): ELBO weighting over masking rates
- Ramsauer et al., *Hopfield Networks is All You Need* (2020); Rende, Gerace, Laio, Goldt, attention ↔ Potts model (2024)
- Geshkovski, Letrouit, Polyanskiy, Rigollet, transformers as interacting particle systems (2023)
- Vilnis & McCallum, Gaussian word embeddings (2015); Athiwaratkun & Wilson, multimodal word distributions (2017)
- Voita, Sennrich, Titov, bottom-up evolution of representations (2019); Ethayarajh, contextuality of representations (2019)
- Wang & Cho (2019); Goyal et al. (2021), sampling from MLMs
- Gu et al., non-autoregressive NMT (2018); Ghazvininejad et al., Mask-Predict (2019)
- Clark et al., ELECTRA / Electric (2020); Wang, Reimers, Gurevych, TSDAE (2021); Gao et al., SimCSE (2021); Bowman et al., text VAE (2016)
