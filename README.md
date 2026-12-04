# EfficientRAG Dynamic Top-K

A query-adaptive retrieval-depth extension for an existing EfficientRAG pipeline. It selects an initial K from question features and updates K between retrieval hops using the pipeline’s existing CONTINUE labels and extracted evidence. The current policy levels are 5, 10, and 15.

## Scope

This repository contains the extension and integration tools, not the upstream EfficientRAG project, model weights, datasets, embeddings, FAISS indexes, or private experiment outputs. It expects a separately obtained compatible EfficientRAG checkout and its required resources. Cite and follow the upstream project’s license and instructions when using that code.

The included aggregate results cover a local 100-question HotpotQA subset over 991 passages. Fixed K=5 and K=15 each have one retrieval run. Answer EM/F1 were evaluated only for fixed K=10 and full dynamic retrieval. The original subset’s independence from earlier model development is not established. The final context comparison uses an explicitly new first-occurrence passage-ID deduplication variant capped at ten; equivalence to any lost historical selector is not claimed. See `RESULTS.md`.

## Contents

- `src/efficient_rag/dynamic_topk.py`: deterministic query analyzer and evidence controller.
- `prepare_copy.py`: guarded isolated integration into a compatible source checkout.
- `run_retrieval.py`: retrieval runner with provenance manifests and validation.
- `compare_results.py`: raw retrieval and final-context metrics.
- `context_variants.py`: explicitly named first-occurrence ID deduplication/max-10 selector.
- `scripts/run_fixed_depth_controls_colab.py`: additional fixed-depth controls for an existing validated Colab session.
- `tests/` and `synthetic_smoke.py`: synthetic logic checks; these are not benchmark evidence.
- `results/aggregate_results.csv`: aggregate-only measurements; no question-level traces or passages.

## Policy summary

The query analyzer scores question length, capitalized-span count, comparison markers, bridge markers, and multi-fact markers. It maps the resulting score to K=5, 10, or 15. At each hop, the controller examines distinct continuing passage IDs, newly useful IDs, and distinct extracted words. Strong new evidence lowers the next K; moderate new evidence keeps it; weak continuing evidence raises it. The original Filter stopping rule and four-hop ceiling remain in place. All thresholds are configurable in `policy.json`. They are engineering heuristics, not calibrated confidence estimates.

## Use in Colab

1. Place this package in a Colab session with the required compatible EfficientRAG checkout, corpus, index, evaluation data, checkpoints, and dependencies already available.
2. Read `COLAB_SETUP.md` and confirm all input paths and hashes before running.
3. Run `prepare_copy.py` to integrate into a new isolated source directory. Do not point it at the only copy of a working checkout.
4. Run a small smoke comparison, inspect its manifest and outputs, then run the full evaluation into a fresh output directory.
5. Compare against a fixed-K run using the same inputs, checkpoints, source, packages, and GPU.

The control script expects the existing notebook variables `RUNS`, `COMMON`, `PACKAGE`, and `ISOLATED`. It uses new timestamped output paths. It does not contain Drive account paths.

## Limitations

The K=5 and K=15 controls are single runs, so do not compare their latency to the three-repeat timing summary for K=10/dynamic. No answer-generation results are reported for K=5/K=15. The evaluation is small and does not establish statistical significance or generalization. Dynamic K can request more total passages than fixed K=10 because its maximum is 15 at each hop; the maximum passage budget is not matched.

## License and upstream attribution

The extension package’s prior archive contains a license notice whose copyright attribution does not identify this project’s author. This GitHub snapshot therefore does not assign a new license. Review the upstream EfficientRAG license and choose an appropriate license for original extension code before making the repository public. See `LICENSING.md`.
