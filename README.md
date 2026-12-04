# Query-Adaptive EfficientRAG: Dynamic Top-K Retrieval

## Research summary

This project evaluates a query-adaptive retrieval-depth controller for multi-hop question answering. The controller selects an initial retrieval depth from query features and updates the depth between retrieval hops using evidence from the existing CONTINUE decisions.

On a local 100-question HotpotQA subset, Dynamic Top-K reduced mean retrieval entries from 39.40 to 32.65 per question versus fixed K=10 (−17.1%). Final-context gold recall was 93.5% versus 93.0%; answer exact match was 59.0% versus 57.0%, and token F1 was 68.77 versus 67.85. These are preliminary single-run results; statistical significance and independence of the subset from development are unestablished.

![Fixed K=10 and Dynamic Top-K comparison](figures/dynamic_topk_comparison.png)

**Figure 1.** Retrieval volume and quality on the 100-question subset. Final-context recall uses the first-occurrence passage-ID deduplication selector capped at ten documents. Each method has one retrieval run.

## Method

The query analyzer maps question features to K ∈ {5, 10, 15}. The evidence controller updates K for the next hop from distinct continuing passage IDs, newly useful evidence, and extracted lexical evidence. The existing Filter stopping decision and four-hop ceiling are preserved. Policy thresholds are configurable in policy.json and are heuristic rather than calibrated confidence estimates.

## Primary comparison

| System | Mean entries/question ↓ | Raw gold recall (%) | Final-context gold recall (%) | Answer EM (%) | Token F1 (%) |
|---|---:|---:|---:|---:|---:|
| EfficientRAG, fixed K=10 | 39.40 | 98.5 | 93.0 | 57.0 | 67.85 |
| Dynamic Top-K | 32.65 | 97.5 | 93.5 | 59.0 | 68.77 |

Across three repeated retrieval runs, mean retrieval time was 164.32 ± 1.78 s for fixed K=10 and 138.70 ± 0.48 s for Dynamic Top-K (15.6% lower). Manuscript-reported generator prompt tokens were 128,537 and 123,163, respectively (4.18% lower); generation-time speedup is not claimed.

Additional fixed-depth and ablation results, metric definitions, and evaluation limitations are reported in [RESULTS.md](RESULTS.md).

## Contributions

- Query-feature analyzer for initial retrieval-depth selection.
- Evidence-driven controller for per-hop retrieval-depth updates.
- Isolated integration and provenance-aware evaluation tools for an existing EfficientRAG checkout.
- Fixed-depth and component ablations on a 100-question evaluation subset.

## Repository contents

- src/efficient_rag/dynamic_topk.py — query analyzer and evidence controller.
- prepare_copy.py and run_retrieval.py — guarded integration and retrieval evaluation.
- compare_results.py and context_variants.py — aggregate metrics and the explicitly identified final-context selector.
- scripts/plot_aggregate_results.py — reproducible generation of the PNG and PDF comparison figure.
- results/aggregate_results.csv — aggregate metrics only; no question-level traces or passages.

## Reproducibility

This repository contains the extension and evaluation utilities. It does not include the upstream EfficientRAG source, datasets, indexes, checkpoints, or private experiment outputs. A compatible upstream checkout and its required resources must be obtained separately. The Colab integration assumptions and evaluation controls are summarized in [COLAB_SETUP.md](COLAB_SETUP.md).

The unit tests use a synthetic source fixture and validate policy and integration behavior; they do not reproduce benchmark metrics or validate a full upstream checkout. Run them with python3 -m unittest discover -s tests -v.

## Limitations

The evaluation uses a local 100-question subset and does not establish statistical significance or generalization. The subset's independence from development is unknown. Fixed K=5 and K=15 are single-run controls; their answer-score values are unverified and excluded from aggregate results because source traces are unavailable. Dynamic Top-K can retrieve up to 15 passages per hop, so its passage budget is not matched to fixed K=10. The final-context selector is a newly identified variant; equivalence to a historical selector has not been validated.

## License

No license is assigned in this snapshot pending authorship and provenance review. See [LICENSING.md](LICENSING.md).
