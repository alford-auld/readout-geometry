# M2: confirmatory versions of H2–H4 for flan-t5-large

Status: **proposed, not yet frozen** — the primary statistic for H3 needs a decision (see below).
Written 2026-12-07 after the exploratory run on `google/flan-t5-base`. Exploratory numbers and the
full reasoning are in [S2-results.md](S2-results.md) and [S3-results.md](S3-results.md); this file
only fixes what will be tested, on what data, and what counts as falsification.

Common settings: `google/flan-t5-large`, fp32, Fisher about the final normed encoder output,
accumulated over greedy teacher-forced steps, K = 128, visible-subspace threshold 95%, task
`paraphrase_reword` unless stated. Two-sided 95% cluster-bootstrap CIs (sentences for H2, lemma
blocks for H3/H4). Holm correction over the three primaries. No sentence or lemma from the
exploratory run is reused.

| | Primary statistic | Data | Supported if | Falsified if | Base value |
|---|---|---|---|---|---|
| H2 | ρ = Σ PR_obs / Σ PR_iso at sentence positions (PR_iso: analytic isotropic null with the same factor row norms) | 120 sentences, `load_sentences(420, seed=0)[300:420]` | CI upper bound < 0.5 | CI upper bound ≥ 0.8, or PR/d ≥ 0.25 | 0.233 [0.217, 0.247] |
| H3 (recommended) | paired (different − same) mean of log(cross / mis) enrichment of Δh at the target | WiC lemma blocks 101–200 (200 pairs) | CI includes 0 or lies below | CI lies above 0 | −0.002 [−0.060, 0.056] |
| H4 | paired difference of mean cos² at the target: (reword vs `translate_de`) − (reword vs `paraphrase_alt`) | 30 of those blocks, all three prompts | CI below 0 and template-floor enrichment over random > 2 | CI includes 0 or lies above | −0.28 [−0.37, −0.18]; floor 7.2 |

## Decision needed: H3 primary

The spec's literal criterion ("different-sense Δh is enriched in the visible subspace") is already
met on base (1.73 [1.67, 1.80]) but so is it for same-sense pairs (1.65), another lemma's subspace
(1.51) and an equal-rank PCA subspace (2.81). Options:

1. **log(cross / mis), different − same (recommended).** Asks whether sense differences are
   preferentially aligned with the word's own visible subspace, beyond generic alignment and
   beyond context variation.
2. Literal criterion, cross-fitted enrichment > 1. Will almost certainly falsify H3 again without
   saying anything about sense.
3. Different − same of log cross enrichment (+0.050 on base). Confounded with the size of Δh.
4. Absolute fraction of ‖Δh‖² inside the visible subspace < 0.5 (0.36 on base). Tests "mainly
   invisible" directly but has no baseline.

## Known gaps

- **H2, "the unused part is structured":** not tested on base and has no confirmatory test. A
  probe on the invisible projection (token identity or part of speech, against the complement of
  a random subspace of equal dimension) would have to be piloted on base first.
- **H2, random-init control:** uninformative as specified (the untrained model emits about 1.4
  effective tokens per step, so its Fisher is low-rank for a trivial reason). Replacement: random
  init with the output head rescaled to match the trained model's per-step entropy. Secondary only.
- **K truncation:** r95 is not converged at K = 128 (×1.16, ×1.11 per doubling). r95 is reported
  with an ε→0 correction from a 10-sentence K sweep; r99 and r99.9 are lower bounds. ρ is stable
  in K (PR ×1.04, ×1.03), which is why it is the primary.
- **H4:** the template floor on base rests on 8 lemma blocks; the confirmatory run uses 30.

## Before the run

- `fisher_for_text` needs a `chunk` argument: the MPS "replicate" pull-back at chunk 128 exhausted
  16 GB on base at layer 0, and flan-t5-large has twice the decoder depth.
- Estimated compute (not measured on large): H2 about 6 h + 1.6 h K sweep + 1.2 h control; H3/H4
  about 400 + 90 extractions. Disk about 2 GB for H2 and about 5 GB for H3/H4, plus 3.1 GB of
  weights — more than is currently free alongside the base caches.
