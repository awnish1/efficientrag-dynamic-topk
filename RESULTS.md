# Evaluation results

## Experimental setup

Evaluation used a local 100-question HotpotQA subset, 200 gold-document occurrences, and a 991-passage corpus. Each method in the aggregate table has one retrieval run. Recall values in the CSV are fractions; values below are percentages. Answer EM and token F1 are scaled to percentages.

## Aggregate results

| Method | Raw gold recall (%) | Final-context gold recall (%) | Entries/question | Both gold documents retained | Answer EM / token F1 (%) |
|---|---:|---:|---:|---:|---:|
| Fixed K=5 | 92.0 | 86.5 | 18.75 | 76/100 | Not evaluated |
| Fixed K=10 | 98.5 | 93.0 | 39.40 | 88/100 | 57.0 / 67.85 |
| Fixed K=15 | 99.0 | 93.5 | 59.55 | 89/100 | Not evaluated |
| Query-only ablation | 98.0 | 93.0 | 38.20 | 87/100 | Not evaluated |
| Evidence-only ablation | 98.5 | 92.5 | 32.70 | 87/100 | Not evaluated |
| Dynamic Top-K | 97.5 | 93.5 | 32.65 | 88/100 | 59.0 / 68.77 |

The primary fixed K=10 versus Dynamic Top-K comparison is visualized in [figures/dynamic_topk_comparison.pdf](figures/dynamic_topk_comparison.pdf) and [figures/dynamic_topk_comparison.png](figures/dynamic_topk_comparison.png). The figure is regenerated from results/aggregate_results.csv by scripts/plot_aggregate_results.py.

## Metric definitions

- **Raw gold recall:** retrieved gold-document occurrences divided by 200.
- **Final-context gold recall:** gold-document occurrences retained after the final-context selector, divided by 200.
- **Both gold documents retained:** questions for which both supporting documents remain in the final context.
- **Entries/question:** total retrieval entries divided by 100 questions.
- **Answer EM and token F1:** answer metrics reported only for fixed K=10 and Dynamic Top-K.

The final-context selector is a newly identified first-occurrence passage-ID deduplication variant capped at ten documents. Its equivalence to a historical selector has not been validated.

## Interpretation and limitations

Dynamic Top-K reduced mean retrieval entries by 17.1% relative to fixed K=10 while increasing final-context gold recall by 0.5 percentage points. Answer EM increased by 2.0 points and token F1 by 0.92 points in this run. These differences are descriptive; no inferential test or confidence interval is available.

The K=5 and K=15 controls each have one run and no completed answer-generation evaluation. Their latency is therefore excluded from comparisons with the repeated timing summary for fixed K=10 and Dynamic Top-K. The evaluation subset's independence from model and policy development has not been established, and the passage budget is not matched across methods because Dynamic Top-K can select K=15.

These results describe a local subset evaluation, not the full HotpotQA benchmark.
