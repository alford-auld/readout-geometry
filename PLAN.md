# Phase-Space Encoder v0.2.1: implementation and experiment plan

Source: [phase-space-encoder-spec-en.md](phase-space-encoder-spec-en.md). Section numbers (§) refer to it.

Machine: MacBook Air M4, 10 cores, 16 GB RAM, 27 GB free disk. System Python is 3.14, so the project uses a `uv`-managed Python 3.12 venv.

## 1. How the work is split

The orchestrating session (Fable) owns the interface contract, reviews, test runs, training launches and the final report. All coding goes to subagents on **Opus 5.5**. Agents in the same wave touch disjoint files.

| Wave | Agent | Files | Depends on | Done when |
|---|---|---|---|---|
| 0 | orchestrator | `pyproject.toml`, `git init`, `phase_encoder/config.py`, `phase_encoder/state.py` (state container + signatures of every op) | none | venv builds, MLX imports |
| 1 | A: Gaussian ops | `ops.py`, `tests/test_{constraint,symplectic,invertibility,kalman,hutchinson}.py` | wave 0 | spec tests 1–5, 7–9 pass |
| 1 | B: data and noise | `data.py`, `noise.py`, `tests/test_{data,noise}.py` | wave 0 | 10M and 100M token memmaps, BPE 16k, typo and synonym tables on disk |
| 2 | C: model | `model.py`, `tests/test_readout.py`, `tests/test_model.py` | A | spec test 6 passes; forward pass on a batch gives zero constraint violations |
| 2 | D: baselines | `baselines/{bert.py,simcse.py,tsdae.py}` in MLX | B | each baseline overfits a 1k-span subset |
| 3 | E: training | `train.py`, `losses.py`, `configs/*.yaml` | C, B | 200-step smoke run: loss falls, resume works, step time measured |
| 4 | F: evaluation | `eval/hypotheses.py`, `eval/sts.py`, `eval/sampling.py`, `eval/report.py` | C, D | every H1–H6 metric runs end to end on a smoke checkpoint |

Waves 1 and 2 each run two agents in parallel. Wave 4 is written while the first long training run occupies the GPU.

Checks that do not rely on the agents' own reports:
- After wave 1, a separate reviewer agent gets only the spec and `ops.py` (not agent A's summary) and re-derives the covariance updates of §5.1 and §5.3.
- The orchestrator runs the full test suite itself after every wave.

## 2. Decisions the spec leaves open

| Topic | Decision |
|---|---|
| Baselines | Implemented in MLX, sharing `data.py`, `noise.py` and the training loop with the main model, so noise and budget are identical. PyTorch is installed only for the reference MLM in H4. |
| $\mathcal{L}_{\text{rec}}$ targets | The original (clean) tokens, predicted from a sample $z \sim \mathcal{N}(\mu_K, \Sigma_K)$ plus a learned position embedding, through a 2-layer MLP and the shared $E_U$ readout. |
| Reversible backprop for block B (§5.2) | Not implemented at first. Standard autograd fits in a few GB at batch 64×128. Revisit only if memory forces it. |
| `exact` covariance mode | Used in tests and at evaluation. As a training ablation it costs $O(n^2 m)$ per token, so it runs at 5M tokens only. |
| H1 ablation "$\hbar \to 0$" | $\hbar$ frozen at $10^{-3}$ (exact zero makes the embedding covariance singular). |
| H3 ablation "$c \equiv 0$" | Two versions: $c$ zeroed at inference on the trained main model (free), and a model trained with $c \equiv 0$. |
| H2 context window $k$ | Attention mask $|i - j| \le k$, $k \in \{0, 1, 2, 4, 8, 16, 32, 128\}$, on clean held-out spans. |
| H4 protocol | Mask 50% of a held-out span, fill it with each of the three collapse schemes, score with PLL under pretrained `distilroberta-base`. 500 spans, 4 samples each. MH: 200 single-site steps per sample. |
| H6 paraphrase spread | Spread of $\mu_K$ over 8 corrupted views of the same span, plus STS-B pairs with score ≥ 4 as natural paraphrases. |
| H7 | Deferred until H1–H6 are reported. |

## 3. A measurement caveat for H1

The raw learned $\hbar$ is not interpretable on its own: rescaling $E_U$ and $\sigma_m$ can absorb most of a change in $\hbar$. H1 is therefore judged by:
- the frozen-$\hbar$ ablation (quality gap against the control), and
- dimensionless ratios logged during training: $\hbar / \sigma_m^2$, $\hbar$ over the median squared nearest-neighbor distance in $E_U$, and the fraction of modes within 5% of the bound $D_j = \hbar^2/4$ at the output.

## 4. Run matrix

One training run at a time (single GPU, fanless chassis). All runs on power with `caffeinate -i`, checkpoint every 500 steps, resumable.

**Gate after wave 3:** measure the step time. If the projected 100M-token run exceeds 9 hours, stop and choose between the 8k vocabulary and a smaller token budget before anything long is launched.

| Tier | Run | Tokens | Purpose | Est. hours |
|---|---|---|---|---|
| M1 | PSE default | 10M | spec M1 criteria; tune $\alpha$, $\gamma$ (3 short variants) | 1–3 total |
| 1 | PSE $m = 4n$ | 100M | main model | 3–9 |
| 1 | PSE $m = 8n$ | 100M | parameter-matched to BERT-small | 4–11 |
| 1 | BERT-small, same noise | 100M | baseline for H2, H3, H6 | 1–3 |
| 1 | SimCSE-small | 100M | baseline for H5 | 1–3 |
| 1 | TSDAE | 100M | baseline for H5 | 1–3 |
| 2 | PSE control, 3 seeds | 20M each | noise band for ablation deltas | 2–5 |
| 2 | $\hbar$ frozen at $10^{-3}$ | 20M | H1 | 0.6–1.8 |
| 2 | $c \equiv 0$ in training | 20M | H3 | 0.6–1.8 |
| 2 | v0.1 per-mode shears | 20M | wide modules | 0.6–1.8 |
| 2 | `cov_mode = diag` | 20M | leakage vs. H6, H1 | 0.6–1.8 |
| 2 | ancilla modes (§5.4) | 20M | dissipation | 1–3 |
| 2 | fixed $p = 0.15$ | 20M | 0.2.1 objective | 0.6–1.8 |
| 2 | `cov_mode = exact` | 5M | leakage, upper reference | 1–2 |

Total: roughly 20–45 hours of laptop compute. Tier 2 ablations run at 20M tokens instead of 100M; running all of them at 100M would take 60–120 hours. An ablation delta counts as real only if it falls outside the range of the three control seeds.

Order: M1 → tier-1 PSE $m = 4n$ → tier-1 baselines → tier 2 → PSE $m = 8n$. The main model and baselines come first so H2–H6 can be evaluated before the ablations finish.

## 5. Evaluation

Held-out set: 1M tokens from a shard not used for training. Evaluation uses `cov_mode = exact`.

| Hypothesis | Output |
|---|---|
| H1 | learned $\hbar$ trajectory, the ratios from section 3, quality gap of the frozen-$\hbar$ run |
| H2 | curve of mean predictive entropy against window $k$, PSE vs. BERT-small |
| H3 | recovery accuracy by corruption type (typo, synonym, random, mask) for PSE, PSE with $c$ zeroed at inference, PSE trained with $c \equiv 0$, BERT-small |
| H4 | $\mathcal{L}_{\text{rec}}$ NLL; reference PLL for the three collapse schemes |
| H5 | STS-B Spearman (test split) for PSE (both widths), SimCSE-small, TSDAE; cosine and expected-likelihood kernel |
| H6 | token ECE (15 bins) and reliability diagrams, PSE vs. BERT-small; Spearman of $\mathrm{tr}\,\Sigma_K$ against paraphrase spread |
| Ablations | one table: held-out token NLL, typo recovery, STS-B, ECE, $\hbar$ ratios, constraint violations, against the control band |

Final deliverable (spec M3): `report/REPORT.md` with tables and figures generated by `eval/report.py` from the logged JSON, so every number is traceable to a checkpoint.

## 6. Downloads this plan needs

- PyPI: `mlx`, `tokenizers`, `datasets`, `nltk`, `numpy`, `pytest`, `scipy`, `matplotlib`; later `torch` and `transformers` (H4 only).
- Data: 2–3 FineWeb-Edu `sample-10BT` shards (about 0.5 GB, deleted from the HF cache after tokenization), WordNet via `nltk`, STS-B, `distilroberta-base` (about 330 MB).

## 7. Milestones

| Milestone | Waves | Exit check |
|---|---|---|
| M0 | 0–2 | all nine required tests pass; reviewer agent signs off on `ops.py` |
| M1 | 3 + 10M run | loss decreases, zero constraint violations, $\hbar$ ratios stable |
| M2 | tier 1 | checkpoints and logs for 5 runs |
| M3 | wave 4 + tier 2 | `report/REPORT.md` |
