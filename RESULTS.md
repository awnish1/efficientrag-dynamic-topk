# Research Evaluation Results

## Experimental Setup

- Dataset: 100 HotpotQA questions
- Corpus: 991 passages
- Retriever: Contriever + FAISS
- Generator: Llama 3 8B
- Dynamic retrieval depths: 5, 10, 15
- Maximum retrieval rounds: 4
- Final context: deduplicated, maximum 10 passages

## Retrieval and Answer Comparison

| Method | Raw Recall | Context Recall | Entries/Query | EM | Token F1 |
|---|---:|---:|---:|---:|---:|
| Fixed K=5 | 92.0% | 86.5% | 18.75 | Unverified | Unverified |
| Fixed K=10 | 98.5% | 93.0% | 39.40 | 57.00% | 67.85% |
| Fixed K=15 | 99.0% | 93.5% | 59.55 | Unverified | Unverified |
| Query-only | 98.0% | 93.0% | 38.20 | N/A | N/A |
| Evidence-only | 98.5% | 92.5% | 32.70 | N/A | N/A |
| Full dynamic | 97.5% | 93.5% | 32.65 | 59.00% | 68.77% |

## Repeated Retrieval Timing

Mean and sample standard deviation over three additional
retrieval runs per main method.

| Method | Mean Time | Sample SD |
|---|---:|---:|
| Fixed K=10 | 164.32 s | 1.78 s |
| Full dynamic | 138.70 s | 0.48 s |

Mean retrieval execution time reduction: 15.6%.

## Efficiency Improvements

- Retrieved passage entries: 17.1% reduction.
- Generator prompt tokens: 4.18% reduction.
- Exact match: +2 percentage points.
- Token F1: +0.92 percentage points.
- Final-context recall: +0.5 percentage points.
- Raw gold recall: -1 percentage point.

## Ablation Findings

Evidence-aware adaptation accounts for most retrieval-volume
savings. Query-only initialization reduces entries by
approximately 3%, while evidence-only adaptation reduces
entries by approximately 17%.

## Limitations

- Small local evaluation subset.
- No statistical significance testing.
- No cross-dataset evaluation.
- No matched maximum passage budget.
- Fixed K=5 and K=15 controls have single retrieval runs.
- K=5 and K=15 answer scores lack source traces and are unverified.
- Retrieval timing excludes answer generation.
- Query-only and evidence-only answer metrics are unavailable.
- Primary answer metrics and repeated timings are transcribed from
  the research manuscript and are not independently reproduced here.

Final-context recall uses the first-occurrence passage-ID deduplication variant capped at ten documents. Historical equivalence is not assumed. The unverified K=5 and K=15 answer figures are retained separately in [results/unverified_answer_metrics.csv](results/unverified_answer_metrics.csv) for audit and should not be cited as confirmed measurements.
