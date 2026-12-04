# Colab setup checklist

This code assumes a working Colab environment containing a compatible EfficientRAG checkout, the corpus, FAISS index and metadata, evaluation set, Labeler and Filter checkpoints, and their dependencies. Those resources are intentionally not included in this repository.

Before running, define notebook variables for the workspace paths and construct the runner command from the actual environment. Use `prepare_copy.py` with the actual checkout and a new destination directory. The script validates known source anchors and refuses an unrecognized/already-modified integration rather than guessing.

For every comparison, require matching corpus/evaluation/checkpoint/source/package hashes and question order. Start with a small smoke subset and a new output directory. Only proceed to 100 questions after the checks pass. Never overwrite a saved baseline or checkpoint.

The included fixed-depth helper is intended to run after the existing Colab notebook has defined `RUNS`, `COMMON`, `PACKAGE`, and `ISOLATED`. It verifies manifests and writes to a fresh timestamped directory under `RUNS`.

Do not publish model weights, private Drive paths, raw answer traces, or credentials.
