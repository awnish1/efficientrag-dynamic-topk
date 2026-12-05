# Original Experiment Recovery and Verification

## Overview

The original November 11, 2026 Dynamic Top-K experiment
artifacts were recovered and audited on December 5, 2026.

The custom DeBERTa-v3-small Labeler checkpoint-8000,
Filter checkpoint-500, model configurations, 991-passage
corpus, 100-question evaluation dataset, retrieval
implementation and Dynamic Top-K controller were
authenticated against historical SHA-256 hashes.

No model retraining was performed.

## Verified retrieval results

| Method | Entries/query | Raw recall | Final recall | Rounds |
|---|---:|---:|---:|---:|
| Fixed K=5 | 18.75 | 92% | 86.5% | 3.75 |
| Fixed K=10 | 39.40 | 98.5% | 93% | 3.94 |
| Fixed K=15 | 59.55 | 99% | 93.5% | 3.97 |
| Query-only | 38.20 | 98% | 93% | 3.94 |
| Evidence-only | 32.70 | 98.5% | 92.5% | 3.81 |
| Dynamic Top-K | 32.65 | 97.5% | 93.5% | 3.83 |

Retrieval metrics were independently recalculated from
recovered records during the recovery audit.

Final contexts matched the recovered context-selection
procedure for all 100 questions in each of the six methods.

The selector excludes TERMINATE passages, deduplicates by
passage ID, preserves first-occurrence order and retains
at most ten documents.

## Efficiency verification

Dynamic Top-K reduced retrieved entries by 17.13%
relative to fixed K=10.

Three historical retrieval timing trials per method:

- Fixed K=10: 164.32 +/- 1.78 seconds.
- Dynamic Top-K: 138.70 +/- 0.48 seconds.
- Mean retrieval runtime reduction: 15.59%.

Deviations are sample standard deviations.

These measurements apply to the original 100-question
retrieval experiment. They are not end-to-end latency
measurements or universal performance guarantees.

## Manifest authentication

Eleven full retrieval runs and one five-question smoke
run matched their historical output hashes.

The full runs recorded identical corpus, evaluation,
index, metadata and checkpoint hashes and identical
question ordering.

The exact baseline input referenced by the ablation
comparison files was not recovered. The archived baseline
contexts and reported metrics agree with the primary
comparison.

## FAISS reconstruction

The original FAISS vector index was unavailable.

A replacement 768-dimensional Flat inner-product index
was reconstructed from the verified 991-passage corpus
using the historical Contriever implementation.

Model: facebook/contriever-msmarco

Revision: abe8c1493371369031bcb1e02acb754cf4e162fa

Hardware: Tesla T4

Embedding precision: FP16

Reconstruction batch size: 32

The passage-ID metadata is byte-identical to the original.
The vector index itself has a different SHA-256 hash.

Replay of 383 historical Dynamic Top-K retrieval rounds:

- Exact ordered matches: 379/383 (98.96%).
- Exact passage-set matches: 380/383 (99.22%).
- Mean passage overlap: 99.9043%.

The replacement index is behaviorally near-equivalent
on the evaluated historical queries, not byte-identical.

This replay does not constitute an end-to-end rerun
of the original retrieval pipeline.

## Historical answer metrics

| Method | EM | F1 |
|---|---:|---:|
| Fixed K=10 | 57% | 67.85% |
| Dynamic Top-K | 59% | 68.77% |

The individual predictions underlying these historical
Table I values were not recovered. These figures remain
historically reported and not independently verified.

Earlier EfficientRAG versus normal RAG answer files
belong to a separate experiment.

No additional answer-generation experiment was performed
during this recovery.

## Follow-up experiment

The separately documented experiment using public Necent
checkpoints remains distinct from the original custom
checkpoint experiment.

Its methodology and results are preserved in
`experiments/followup/`.

The two experimental settings must not be treated as
directly interchangeable.

## Artifact preservation

A private backup containing 320 recovered files was
integrity-checked and preserved in Google Drive.

The verified inference checkpoints, evaluation dataset, retrieval traces and reconstructed index are provided through the separate research artifact repository.

[Research artifacts on Google Drive](https://drive.google.com/drive/folders/1afxAHw_tQGKtV3PGRldQ6zt8YhRAVCV1?usp=sharing)

The complete private backup, training states and sensitive source configurations remain restricted. Historical Table I answer predictions were not recovered.

## Verification records

- [Retrieval results](results/verified_original_retrieval.csv)
- [Timing records](results/verified_original_timing.csv)
- [Artifact metadata](results/original_artifact_verification.json)

These public records document the recovery audit and its
limitations. Access to private artifacts remains necessary
for complete independent reproduction.
