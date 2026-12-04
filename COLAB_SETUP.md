# Colab integration protocol

## Required resources

The runtime must provide a compatible EfficientRAG checkout, corpus, FAISS index and metadata, evaluation questions, Labeler and Filter checkpoints, and the dependencies used by that checkout. These resources are not distributed here.

## Integration

1. Record and compare hashes for the source, corpus, index, questions, checkpoints, and package versions.
2. Use prepare_copy.py to integrate into a new isolated source directory. Integration is rejected when the expected source anchors do not match.
3. Run a small smoke subset and inspect its manifest and output before starting the 100-question evaluation.
4. Write each run to a new output directory. Preserve saved baselines and checkpoints.

The fixed-depth control helper expects the notebook variables RUNS, COMMON, PACKAGE, and ISOLATED. It validates run manifests and writes timestamped outputs under RUNS.

## Comparison requirements

Use identical questions and question order, source, corpus, index, checkpoints, dependencies, and hardware for all compared methods. Report retrieval depth, run count, stopping rule, final-context selector, and answer-generation settings with results.

Do not publish model weights, private paths, credentials, raw answer traces, or question-level experiment outputs.
