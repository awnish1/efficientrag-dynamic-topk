# Aggregate evaluation results

The CSV contains aggregate metrics for 100 questions, 200 gold-document occurrences, and a 991-passage corpus. Recall is reported as a fraction in the CSV. The final-context selector is the same explicitly new first-occurrence ID-deduplicated max-10 variant for all methods.

| Method | Raw gold recall | Final-context gold recall | Entries/question | Both gold docs retained | Answer EM / token F1 | Retrieval runs |
|---|---:|---:|---:|---:|---:|---:|
| Fixed K=5 | 92.0% | 86.5% | 18.75 | 76/100 | Not evaluated | 1 |
| Fixed K=10 | 98.5% | 93.0% | 39.40 | 88/100 | 57.0 / 67.85 | 1 |
| Fixed K=15 | 99.0% | 93.5% | 59.55 | 89/100 | Not evaluated | 1 |
| Query-only | 98.0% | 93.0% | 38.20 | 87/100 | Not evaluated | 1 |
| Evidence-only | 98.5% | 92.5% | 32.70 | 87/100 | Not evaluated | 1 |
| Full dynamic | 97.5% | 93.5% | 32.65 | 88/100 | 59.0 / 68.77 | 1 |

Timing was omitted from this table because the K=5 and K=15 controls each have one run, while the primary K=10/dynamic timing summary uses three repeats. Answer generation for K=5 and K=15 was incomplete; no answer scores are inferred.

These are local subset results, not full HotpotQA benchmark results. Statistical significance and independence of the subset from prior development were not established.
