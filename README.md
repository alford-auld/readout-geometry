# readout-geometry

What does the projection from a hidden state to a token distribution see, and what does it ignore?

This repository measures the geometry of the readout of pretrained language models. For a hidden
state `h` with predictive distribution `p(· | h)`, the Fisher information `F_h` of `p` with respect
to `h` says which directions of `h` change the prediction. Its top eigenvectors span the *visible*
subspace; the rest of the space is invisible to the readout at that point. The experiments ask how
large the visible subspace is, how the alternatives of a prediction are arranged in it, and whether
the variation of a token's state across contexts falls inside or outside it.

Everything is inference-only and runs on a laptop (Apple M4, 16 GB, PyTorch on MPS, fp32).

## Studies

| Study | Models | Code | Spec | Reports |
|---|---|---|---|---|
| Readout geometry | `bert-base-uncased`; the four Ettin 17M models | `readout_geometry/` | `readout-geometry-spec-v0.2.md` | `report/rg/` |
| Codebook geometry | `google/flan-t5-base` | `codebook_geometry/` | `flan-t5-codebook-geometry-spec.md` | `report/cg/` |
| Phase-Space Encoder (earlier prototype) | a small encoder trained from scratch | `phase_encoder/`, `baselines/`, `configs/` | `phase-space-encoder-spec-en.md` | `report/STATUS-2026-12-05.md` |

The Phase-Space Encoder was the starting point: a model with an explicit split between a "form" and
a "meaning" part of each token state. Its diagnosis led to measuring the same split in ordinary
pretrained models, which is the main work here. The prototype is kept as it was (tag `pse-v0.2.1`).

## Readout geometry on Ettin 17M

[Ettin](https://huggingface.co/jhu-clsp) provides encoder/decoder pairs trained on the same data
with the same architecture, plus each model fine-tuned on the opposite objective. That gives four
models of one size:

| Model | Attention | Final objective | Pretrained as | The prediction of token `x_i` is read at |
|---|---|---|---|---|
| `ettin-encoder-17m` | bidirectional | MLM | encoder | position `i` (masked) |
| `ettin-enc-from-dec-17m` | bidirectional | MNTP | decoder | position `i − 1` (`x_i` masked) |
| `ettin-dec-from-enc-17m` | causal | CLM | encoder | position `i − 1` |
| `ettin-decoder-17m` | causal | CLM | decoder | position `i − 1` |

All four share one tokenizer, so they are run on identical positions: 50,000 positions for the
Fisher spectrum (E1) and 651 token types with 158,403 positions for contextual variation (E2). At
`d = 256` the Fisher is computed exactly over the full 50k vocabulary, with no top-K truncation.

Main results (full tables, controls and confidence intervals in
[`report/rg/ettin-17m-results.md`](report/rg/ettin-17m-results.md)):

| Quantity (primary condition) | encoder | enc-from-dec | dec-from-enc | decoder |
|---|---|---|---|---|
| Top-1 accuracy at the read position | 0.533 | 0.516 | 0.266 | 0.276 |
| Median participation ratio of `F_h` | 5.38 | 5.90 | 18.04 | 18.64 |
| Median rank holding 95% of the trace (of 256) | 55 | 58 | 121 | 118 |
| `φ_S`, contextual visibility ratio | 1.101 | 1.120 | 1.008 | 1.061 |
| Local paired `φ` (pairs of contexts of one type) | 1.70 | 1.65 | 1.10 | 1.12 |

- **Contextual variation is readout-visible, not hidden.** `φ_S > 1` in every trained model and
  `≈ 1` in the random-init controls. The same sign was found for BERT (1.141). The hypothesis that
  context moves states mostly in invisible directions is not supported.
- **The geometry follows the final model, not the original pretraining.** The encoder fine-tuned
  from a decoder looks like the encoder; the decoder fine-tuned from an encoder looks like the
  decoder. Attention type and objective change together across these four models, so their separate
  effects cannot be told apart here.
- **Much of the encoder/decoder gap is prediction entropy.** At matched entropy the participation
  ratio is nearly the same in all four models (17.9–19.4 in the 4–5 nat bin), and the gap in local
  `φ` shrinks several-fold but does not vanish.
- **Alternatives are clustered by trace, not by participation ratio.** The trace of `F_h` is 30–40%
  below a frequency-matched random-token control in every model, while the participation ratio is
  13–18% above it.
- **Top-K truncation biases spectra where entropy is high.** With K = 256 the causal models lose
  about 12% of the probability mass (median); participation ratio drops by about a quarter and the
  95% rank from about 120 to 74. `φ_S` moves by 0.01 or less in the primary
  conditions.

These are single runs on one seed of positions; the intervals in the report are bootstrap intervals
over token types and sentences.

## Running

```bash
uv sync
uv run pytest -q
```

Readout geometry (each stage is resumable; `--smoke` runs a small subset):

```bash
uv run python -m readout_geometry.run_m1 --stage all                 # BERT: E1, E2, WiC
uv run python -m readout_geometry.run_ettin --size 17m --stage all   # Ettin: E1, E2 on four models
uv run python -m readout_geometry.run_followup --stage e2_pairs      # also: m1_recheck, shuffle_diag, e2_topk, tables, report
```

The full Ettin 17M run takes about 6.5 hours and 1.2 GB of cache on an M4; models and the
FineWeb-Edu sentence sample are downloaded from the Hugging Face Hub on first use.

Codebook geometry: each experiment is a module under `codebook_geometry/experiments/`
(`s1_duality`, `s2_readout_rank`, `s3_sense`, `s5_pairings`); the commands are given in the module
docstrings and at the top of the reports in `report/cg/`.

## Layout

```
readout_geometry/     head split, Fisher (top-K and exact), subspaces, E1/E2/WiC, report generators
codebook_geometry/    FLAN-T5 experiments S1, S2, S3, S5
phase_encoder/        Phase-Space Encoder prototype: model, training, evaluation
baselines/            MLX baselines for the prototype (BERT-small, SimCSE, TSDAE)
configs/              training configs of the prototype
report/               result reports (generated tables plus written interpretation)
runs/rg/              summary JSON and logs of the readout-geometry runs
tests/                test_rg_* (readout), test_cg_* (codebook), the rest (prototype)
```

Caches, per-position outputs and checkpoints under `runs/` and `data/` are not tracked. The summary
JSON files hold every number quoted in the readout-geometry reports; the entropy-binned tables are
built from per-position files that are not in the repository.

## Tags

- `geometry-ettin17m`: readout geometry (BERT, Ettin 17M with follow-ups) and codebook geometry.
- `pse-v0.2.1`: the Phase-Space Encoder prototype before the geometry studies.

## License

MIT, see [LICENSE](LICENSE).
