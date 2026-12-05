# Query-Adaptive EfficientRAG: Dynamic Top-K Retrieval

A deterministic extension of [EfficientRAG](https://github.com/NIL-zhuang/EfficientRAG-official) for multi-hop question answering. It adapts the number of retrieved passages to the question and the evidence collected during iterative retrieval, without retraining the retrieval pipeline or introducing an additional LLM call at each hop.

## Research summary

This repository accompanies the research paper **Query-Adaptive EfficientRAG: Dynamic Top-K Retrieval for Multi-Hop Question Answering** by Awnish Kumar.

The paper reports two separate experiments:

- **Original study (Table I, Table III and Figures 2–4):** on a local 100-question HotpotQA subset with 991 passages, the full dynamic policy reduced retrieved entries by **17.1%** and mean repeated retrieval time by **15.6%** relative to fixed K=10. Raw supporting-document recall decreased from 98.5% to 97.5%, while final-context recall increased from 93.0% to 93.5%. The reported answer EM and F1 increased slightly in this setting.
- **Follow-up study (Table II):** a separate matched four-method evaluation with public replacement checkpoints and a specified 100-question validation subset. Fixed K=15 achieved the highest answer EM (56%) and token F1 (65.23%); Dynamic Top-K tied fixed K=10 on EM (53%) but had lower token F1 (62.29% versus 63.00%).

The findings support an efficiency benefit in the original setting, not a universal accuracy improvement or a state-of-the-art claim. The original and follow-up measurements must not be pooled or treated as an identical experimental setup.

![Fixed K=10 and Dynamic Top-K comparison](figures/dynamic_topk_comparison.png)

**Figure 1 (repository figure).** Original-study comparison. Recall after context selection uses exact passage-ID deduplication with a maximum of ten passages. Answer metrics use one generation per question per main method; the separately reported timing statistics use three additional retrieval runs per method.

## Method

The controller uses two stages to select K from {5, 10, 15}:

1. **Query initialization:** add six binary indicators: question length at least 16 tokens, length at least 25 tokens, two or more capitalized spans after the first word, comparison terms, bridge terms and multiple-fact terms. Scores below 2 select K=5, scores from 2 to 3 select K=10, and scores of at least 4 select K=15.
2. **Evidence adaptation:** count distinct CONTINUE passage IDs, newly useful IDs (not previously labeled CONTINUE), and distinct normalized extracted words. With no continuing passages, retain the current depth and defer to existing stopping logic. With at least two newly useful IDs and six words, decrease one level. Otherwise, keep the depth when there is at least one new ID, two continuing IDs and three words; increase one level for other nonempty continuing evidence. Clamp updates to the allowed levels.

The selected depth is used in the next actual retriever search. Neither controller stage uses reference answers or gold supporting-document IDs. The original Filter stopping logic and four-round limit remain in place. Thresholds in [`policy.json`](policy.json) are configurable heuristics, not calibrated confidence scores.

The shared final-context selector, `first_occurrence_max10`, processes rounds in order, stops at the first missing round, excludes TERMINATE passages, deduplicates by exact passage ID and retains at most ten passages. Its equivalence to a lost historical selector has not been established.

## Primary comparison — original study

The restored pipeline used Contriever-MS MARCO, a FAISS index, a DeBERTa-v3-small Labeler (`checkpoint-8000`) and a separate Filter (`checkpoint-500`), with Llama 3 8B for answer generation. The experiment was run on 100 local HotpotQA questions and 991 passages; it is not a reproduction of the full published EfficientRAG benchmark.

| Metric | Fixed K=10 | Dynamic Top-K |
|---|---:|---:|
| Retrieved entries per question | 39.40 | 32.65 |
| Raw gold-document recall (%) | 98.50 | 97.50 |
| Final-context recall (%) | 93.00 | 93.50 |
| Questions retaining both gold documents (%) | 88.00 | 88.00 |
| Strict answer EM (%) | 57.00 | 59.00 |
| Answer token F1 (%) | 67.85 | 68.77 |
| Retrieval rounds per question | 3.94 | 3.83 |
| Final-context passages per question | 7.76 | 7.24 |
| Retrieval time, seconds per 100 questions (mean ± sample SD) | 164.32 ± 1.78 | 138.70 ± 0.48 |
| Generator prompt tokens (total) | 128,537 | 123,163 |
| Generated tokens (total) | 1,122 | 1,116 |

The timing measurement covers retrieval execution and incremental output, not model initialization or answer generation. Prompt-token totals decreased by 4.18%; no generation-time speedup is claimed. The original-study numbers are recorded aggregate measurements, not newly independently reproduced results.

### Fixed-depth controls and ablations — original study

| Method | Entries/query | Raw recall (%) | Final-context recall (%) | Rounds/query |
|---|---:|---:|---:|---:|
| Fixed K=5 | 18.75 | 92.0 | 86.5 | — |
| Fixed K=10 | 39.40 | 98.5 | 93.0 | 3.94 |
| Fixed K=15 | 59.55 | 99.0 | 93.5 | — |
| Query-only | 38.20 | 98.0 | 93.0 | 3.94 |
| Evidence-only | 32.70 | 98.5 | 92.5 | 3.81 |
| Full dynamic | 32.65 | 97.5 | 93.5 | 3.83 |

Evidence feedback accounts for most of the observed retrieval-volume savings. The original K=5 and K=15 answer metrics remain unverified; answer metrics for the component ablations are unavailable. See [`RESULTS.md`](RESULTS.md) and [`results/`](results/) for original-study metrics, definitions, timing, limitations and the separately retained unverified figures. A dash indicates a value not reported in this table.

## Follow-up experiment — matched four-method answer evaluation

This separate experiment uses the first 100 HotpotQA distractor validation questions in dataset file order, pooled into a corpus of 991 distinct passages. All four methods share the data, checkpoints, retrieval backend, stopping logic, context selector and answer-generation settings.

| Method | Exact matches | Strict EM (%) | Token F1 (%) |
|---|---:|---:|---:|
| Fixed K=5 | 45/100 | 45.00 | 54.91 |
| Fixed K=10 | 53/100 | 53.00 | 63.00 |
| Fixed K=15 | 56/100 | 56.00 | 65.23 |
| Dynamic Top-K | 53/100 | 53.00 | 62.29 |

Source: [`experiments/followup/scores.csv`](experiments/followup/scores.csv). These four rows match Table II of the paper. Scores were recomputed offline from the saved local prediction database; the underlying question-level records are not included in the public repository. Unusable answers count as misses. The recovery script supports recording a specifically documented unusable K=5 response as a zero-score record when absent rather than regenerating it. The resulting 400 scored records should not be described as 400 usable model responses.

Fixed K=15 leads on both answer metrics. Dynamic Top-K ties fixed K=10 on exact match and trails it by 0.71 percentage points on token F1. Retrieval efficiency and timing values from the original study are not attributed to this follow-up experiment.

### Follow-up configuration and provenance

| Component | Recorded configuration |
|---|---|
| Dataset | `hotpotqa/hotpot_qa`, distractor validation |
| Retriever | `facebook/contriever-msmarco` |
| Search | FAISS exact inner-product search (`IndexFlatIP`) |
| Labeler | `Necent/efficientrag-labeler-mdeberta-v3-base` |
| Filter | `Necent/efficientrag-filter-mdeberta-v3-base` |
| Tokenizer | `microsoft/mdeberta-v3-base` |
| Depths | Fixed K=5, K=10, K=15; Dynamic K in {5, 10, 15} |
| Retrieval environment | Tesla T4, Python 3.11, PyTorch 2.6.0+cu124, Transformers 4.44.2 |
| Final context | `first_occurrence_max10` |
| Generator | Ollama `llama3:8b`, temperature 0, seed 42, context 8192, max prediction 96 |

Exact model and dataset revisions, environment packages, source commits, corpus and question hashes are recorded in [`manifest.json`](experiments/followup/manifest.json) and [`revisions.json`](experiments/followup/revisions.json). The generator configuration, model digest and input hashes are recorded in [`generation.json`](experiments/followup/generation.json); the recovery policy and scorer hashes are recorded in [`scorer_repair.json`](experiments/followup/scorer_repair.json).

## Contributions

- Lexical query analyzer for selecting the initial retrieval depth.
- Evidence-driven, bounded depth adjustment at subsequent hops.
- Guarded integration and provenance-aware evaluation utilities for an existing EfficientRAG checkout.
- Fixed-depth controls and component ablations in the original study, plus a separate four-method answer evaluation using public replacement checkpoints.
- Distinction between raw retrieved evidence, selected final context and answer quality.

## Repository contents

| Path | Purpose |
|---|---|
| [`src/efficient_rag/dynamic_topk.py`](src/efficient_rag/dynamic_topk.py) | Query analyzer and evidence controller |
| [`policy.json`](policy.json) | Controller thresholds |
| [`prepare_copy.py`](prepare_copy.py), [`run_retrieval.py`](run_retrieval.py) | Guarded integration and original retrieval evaluation |
| [`compare_results.py`](compare_results.py), [`context_variants.py`](context_variants.py) | Metrics and context selection |
| [`tests/`](tests/), [`synthetic_smoke.py`](synthetic_smoke.py) | Synthetic policy and integration checks |
| [`scripts/plot_aggregate_results.py`](scripts/plot_aggregate_results.py) | Recreate the original comparison figure (PNG/PDF) |
| [`scripts/run_fixed_depth_controls_colab.py`](scripts/run_fixed_depth_controls_colab.py) | Original fixed-depth control runner |
| [`results/`](results/) | Original aggregate results and timing data |
| [`figures/`](figures/) | Original comparison figures |
| [`experiments/followup/retrieve.py`](experiments/followup/retrieve.py) | Follow-up retrieval runner |
| [`experiments/followup/score.py`](experiments/followup/score.py) | Original follow-up generation and evaluation script |
| [`experiments/followup/resume_efficientrag.py`](experiments/followup/resume_efficientrag.py) | Recovery and offline rescoring of an existing run |
| [`experiments/followup/`](experiments/followup/) | Follow-up aggregate scores and provenance files |

## Reproducibility

### Policy and integration checks

From the repository root:

```bash
python3 -m unittest discover -s tests -v
```

The tests use synthetic fixtures; passing them is not equivalent to reproducing benchmark metrics or validating a full upstream checkout.

### Original study

See [`COLAB_SETUP.md`](COLAB_SETUP.md) for the original integration assumptions and experimental controls. A compatible upstream checkout, the original dataset subset, index, embeddings and restored checkpoints are required for an exact repeat. The public repository does not contain those private inputs or question-level outputs. Original aggregate results are retained for reporting, and full original-study reproducibility is not established from this repository alone.

### Follow-up study: rerun retrieval

The following commands reconstruct the documented setup on a CUDA-enabled Linux/Colab GPU environment (originally a T4), using a Python 3.11 environment and `uv`. Run them in a shell from the root of a current checkout of this repository. Use a fresh workspace; do not point a new experiment at the historical output directory.

```bash
REPO="$(pwd)"
WORK="$(mktemp -d)"
cd "$WORK"

git clone https://github.com/awnish1/efficientrag-dynamic-topk.git extension
git -C extension checkout --detach 19043d0b66b7aaf6d85721ab5e286fb4064c0316
git clone https://github.com/NIL-zhuang/EfficientRAG-official.git upstream
git -C upstream checkout --detach 47c38cf88a35a18aa3f1864836acd5cffb314992

uv python install 3.11
uv venv --seed --python 3.11 env
uv pip install --python env/bin/python torch==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
uv pip install --python env/bin/python \
  transformers==4.44.2 huggingface-hub==0.34.4 numpy==1.26.4 \
  faiss-cpu==1.9.0.post1 pyarrow==18.1.0 sentencepiece==0.2.0 \
  protobuf==5.29.5 rich==13.9.4 spacy==3.7.5 click==8.1.8 \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl

env/bin/python -m unittest discover -s extension/tests -v
mkdir -p run
cp "$REPO/experiments/followup/revisions.json" run/
cp "$REPO/experiments/followup/retrieve.py" .
env/bin/python retrieve.py --out "$WORK/run" --questions 100
```

The recorded revisions must be copied before retrieval so model and dataset versions do not silently float. The exact original package list is available in the published manifest; the commands above pin the principal dependencies rather than guarantee identical transitive dependencies or GPU behavior. They are a reconstruction of the notebook setup, not a newly validated end-to-end execution. Compare newly generated manifests against the recorded values and preserve deviations.

For a disconnect-resumable Colab run, use a persistent Google Drive output directory in place of the temporary `run` directory and preserve the matching environment and revision file. The runner checks provenance before resuming.

Transfer the completed `run/` directory to the machine running Ollama. The expected inputs are `manifest.json`, `revisions.json`, `questions.json`, `corpus.json` and 100 retrieval JSON files in each of `fixed_k5/`, `fixed_k10/`, `fixed_k15/` and `dynamic/`.

### Follow-up study: new answer generation

From the public repository root on the Ollama machine, with a **new** completed retrieval directory at `$HOME/efficientrag-fresh-new`:

```bash
open -a Ollama  # macOS; otherwise start your local Ollama server
ollama pull llama3:8b
curl -fsS http://127.0.0.1:11434/api/tags
python3 experiments/followup/score.py --root "$HOME/efficientrag-fresh-new"
```

Check the installed model digest and Ollama version against the recorded generation manifest before attempting an exact repeat. The original scorer writes successful responses to SQLite and resumes saved responses, but stops on unusable answers. Preserve such failures and report the scoring rule; do not silently substitute new answers for the original reported miss. A new generation is a new experimental run and may yield different answers.

### Follow-up study: rescore the archived run (no GPU or Ollama required)

The historical run must already contain the complete retrieval inputs, the byte-identical original `score.py`, and `answers/predictions.sqlite` plus `answers/generation.json`. The recovery scorer is intentionally not a clean-start generator. Keep the archive intact and rescore an extracted working copy, such as `$HOME/efficientrag-fresh`:

```bash
python3 experiments/followup/resume_efficientrag.py \
  --root "$HOME/efficientrag-fresh" --score-only

diff -u experiments/followup/scores.csv \
  "$HOME/efficientrag-fresh/answers/scores.csv"
```

The recovery script verifies input hashes, manifest and original scorer provenance and recomputes EM/F1, writing `answers/scores.csv`, four per-method JSONL files and `answers/scorer_repair.json`. The `--record-reported-miss` flag is solely for the documented interrupted historical run, not a general fresh-run failure policy. Offline rescoring requires the privately retained artifacts; it cannot be performed using only this public checkout.

### Metric definitions

Raw recall measures gold-document IDs found in any retrieved round; final-context recall measures gold IDs retained after selection. Both original-study recall values are micro-averaged over 200 gold-document occurrences. Retrieved entries count repeats; final-context size counts selected unique passage IDs. Strict EM compares normalized answer strings, while token F1 measures normalized token overlap with special handling of yes/no/noanswer mismatches. These are answer metrics, not HotpotQA joint answer/supporting-fact scores.

## Limitations

- Both studies use small HotpotQA samples; statistical significance and generalization across datasets are unestablished. The original subset's independence from development is unknown.
- The original study's K=5 and K=15 answer results lack the source outputs needed for verification. This does not apply to the separately rescored follow-up scores; however, follow-up question-level artifacts are retained privately, so third-party offline rescoring is not possible from GitHub alone.
- Fixed-depth controls and component ablations in the original study have single retrieval runs. Only the main original comparison has three additional timing repetitions, excluding model loading and answer generation.
- The four-round limit is shared, but maximum retrieval budgets differ (40 entries for fixed K=10 versus up to 60 for the full dynamic policy). Budget-matched comparisons are not included.
- The controller's lexical heuristics and evidence proxies are not calibrated measures of difficulty or confidence. Incorrect labels or extracted words may lead to premature narrowing.
- The shared final-context selector is a newly specified variant; equivalence to the historical selector has not been validated.
- The follow-up uses replacement checkpoints and a specified sampling procedure. Its scores must not be combined with original-study retrieval metrics as if measured in the same experiment.

## License and attribution

No project license has been assigned pending authorship and provenance review. See [`LICENSING.md`](LICENSING.md) for the existing policy. The upstream code, model weights, datasets, original indexes and private experimental outputs are not bundled here. Respect the applicable terms of each external resource, including [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) (CC BY-SA 4.0, as recorded in the follow-up notebook).

## Citation and references

See [`CITATION.cff`](CITATION.cff) for repository citation metadata.

- Zhuang et al., [EfficientRAG: Efficient Retriever for Multi-Hop Question Answering](https://doi.org/10.18653/v1/2024.emnlp-main.199), EMNLP 2024.
- Yang et al., [HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering](https://doi.org/10.18653/v1/D18-1259), EMNLP 2018.
- Izacard et al., [Unsupervised Dense Information Retrieval with Contrastive Learning](https://arxiv.org/abs/2112.09118).
- Jeong et al., [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity](https://doi.org/10.18653/v1/2024.naacl-long.389), NAACL 2024.

## Original Experiment Recovery

The original custom-checkpoint experiment was recovered
and audited on December 5, 2026.

- Original model checkpoints and datasets authenticated.
- Historical retrieval results and ablations verified.
- 17.13% reduction in retrieved entries.
- 15.59% reduction in mean retrieval runtime.
- Reconstructed FAISS index achieved 99.9043% mean
  passage overlap across 383 historical retrieval rounds.
- Historical Table I answer predictions remain unavailable.

See [Original Experiment Recovery](ORIGINAL_RECOVERY.md)
for detailed evidence, artifact hashes and limitations.

## Research Artifact Availability

[Access the research artifacts on Google Drive](https://drive.google.com/drive/folders/1afxAHw_tQGKtV3PGRldQ6zt8YhRAVCV1?usp=sharing)

The accompanying artifact repository contains 43 verified
payload files, including:

- Original DeBERTa-v3-small Labeler checkpoint-8000.
- Original Filter checkpoint-500.
- Model configurations and tokenizers.
- Original 991-passage corpus and 100-question dataset.
- Fixed K=5, K=10, K=15 and Dynamic Top-K retrieval outputs.
- Query-only and evidence-only ablation outputs.
- All six original retrieval timing trials.
- Final selected contexts.
- Reconstructed FAISS index and replay verification.
- Experiment provenance and SHA-256 checksums.

The reconstructed index achieved 99.9043% mean passage
overlap across 383 historical retrieval rounds.
It is not byte-identical to the original vector index.

The original Table I answer predictions remain unavailable.

Third-party materials remain subject to their applicable
licenses and redistribution conditions.

## Research Paper

**Query-Adaptive EfficientRAG: Dynamic Top-K Retrieval for Multi-Hop Question Answering**

[Read the Research Paper (PDF)](paper/Query_Adaptive_EfficientRAG.pdf)

The paper presents the methodology, retrieval experiments,
ablation studies, fixed-depth comparisons, follow-up
evaluation and research artifact availability.
