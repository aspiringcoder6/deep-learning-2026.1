# FOLIO — Automated Essay Scoring

A Python project for scoring English essays on the **eight original ASAP-AES prompts**, using `domain1_score`. It includes frozen splits, Ridge/HAN baselines, semantic experiments and local web interfaces.

- **Selected application:** 16 validation-selected Ridge/HAN checkpoints served independently by `essay_scoring.demo`.
- **FOLIO research interface:** Residual HAN reviews, traits, passage-removal sensitivity, reading matches, browser-local history and draft comparison. Contextual AES, the ensemble and Source Ranking remain experimental and are not enabled in the selected application.

## Setup

Use Python **3.11+**; the local verification environment uses Python 3.12. Run commands from the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
# Additional dependencies for contextual training and NLI experiments:
python -m pip install -r requirements-contextual.txt
```

On Windows, activate `.venv\Scripts\Activate.ps1`. Core dependencies are NumPy, scikit-learn and PyTorch; contextual extras include Transformers, SentencePiece, Protobuf and Safetensors. PDF extraction requires `pypdf`; GPU training needs a compatible [PyTorch build](https://pytorch.org/get-started/locally/).

`requirements-verified.txt` and `requirements-demo.txt` record historical environments. Match run metadata when loading serialized Ridge models: scikit-learn version differences can cause warnings or incompatibility.

## Data and preparation

Raw datasets and most experimental artifacts are excluded from Git. Obtain the official releases under their access terms and use these local paths:

| Resource | Purpose and expected location |
|---|---|
| [ASAP-AES — Kaggle](https://www.kaggle.com/competitions/asap-aes/data) | Original labeled `training_set_rel3.tsv` → `data/raw/` |
| [ASAP++ — author release](https://lwsam.github.io/ASAP%2B%2B/lrec2018.html) | Trait CSVs → `data/external/asap-plus-plus/Prompt-1.csv` through `Prompt-6.csv`; native traits for prompts 7–8 come from the original TSV |
| [ASAP 2.0 — author repository](https://github.com/scrosseye/ASAP_2.0) | External training CSV → `data/external/ASAP_2_Final_github_train.csv` |
| [PERSUADE 2.0 — author repository](https://github.com/scrosseye/persuade_corpus_2.0) | External training CSV → `data/external/persuade_corpus_2.0_train.csv`; discourse roles/effectiveness supervision |
| [Stanford GloVe](https://nlp.stanford.edu/projects/glove/) | Extract `glove.6B.100d.txt` → `data/external/` for H06 training; unnecessary for inference with saved HAN weights |

Expected TSV SHA-256: `cf04127eaff3224ce4aab64654e62e5738d3d672c61bb998546dd1674c60d312`. Manifests in `data/splits/` freeze seed 42 and cleaned 80/10/10 partitions: **10,384 train / 1,294 validation / 1,294 historical test** essays. The loader removes blank/duplicate essays and checks identities.

```sh
# Audit/reproduce one existing split; incompatible manifests are rejected.
python -m essay_scoring prepare --essay-set 1 --seed 42
# Requires both external training CSVs, traits, normalized contexts and length pairs.
python scripts/prepare_contextual_data.py --out data/processed/contextual-reproduction --report reports/reproduction/contextual-preparation.json
```

Contextual preparation also needs audited reading/guideline text **and provenance** in `data/external/asap-plus-plus/context/normalized/`. `scripts/prepare_asap_source_context.py` extracts PDFs but does not generate that normalized bundle. Preparation checks release hashes, deduplicates external essays and aligns passage labels. See the [preparation audit](reports/contextual-preparation-v1/summary.json) and [guide](docs/contextual-training-guide.md); historical readiness statements do not establish current local availability.

## Architecture and layout

**TSV → frozen IDs → train-only features/vocabulary → prompt-specific model → rubric-clipped score → CLI/HTTP.** QWK uses half-up rounding; MSE uses continuous predictions. NMSE divides MSE by squared rubric width; macro results weight prompts equally.

| Component | Implementation |
|---|---|
| Ridge | Word unigram/bigram TF-IDF and Ridge regression; selected variants include different regularization and optional standardized length features |
| HAN / H06 | Word and sentence/chunk BiGRUs with attention; selected H06 uses trainable GloVe100, hidden size 32 per direction, and at most 48 × 64 tokens |
| Robustness | H11 repetition loss, H12a/H12b token dropout, H13 human length-ranking loss; controlled repetition, off-topic and gibberish probes |
| Residual HAN | Frozen selected HAN features/logits plus a trained residual adapter, masked trait targets and relevance/adequacy heads; a length-controlled variant masks direct count features |
| Contextual AES | Prompt/rubric-conditioned essay windows, retrieved reading context for prompts 3–6, contextual backbone and document Transformer; holistic, ordinal, trait and discourse objectives; external pretraining followed by original-prompt fine-tuning |
| Ensemble / Source Ranking | Fixed 50/50 residual–contextual score; bounded calibration/evidence/ranking corrections for prompts 3–6, with unchanged blend scores elsewhere |

```text
src/essay_scoring/   Data, metrics, CLI, models/, contextual/, experimental/
demo/               Baseline UI and FOLIO HTML/CSS/JavaScript
configs/            Baseline, selection, contextual and challenge configurations
data/splits/        Frozen per-prompt essay IDs and dataset hashes
outputs/application/selected-v1/  Selected models, run metadata and selection locks
scripts/            Preparation, experiment runners and comparison tools
reports/            Saved metrics, diagnostics and provenance
tests/              Unit and HTTP/artifact integration tests
```

## Training and evaluation

Use fresh output directories. These baseline commands report validation metrics without opening test; the original HAN is **not H06**:

```sh
python -m essay_scoring train --essay-set 1 --model ridge --seed 42 --run-dir outputs/reproduction/set-1/ridge
python -m essay_scoring train --essay-set 1 --model han --seed 42 --epochs 5 --batch-size 16 --device cpu --run-dir outputs/reproduction/set-1/han
python -m essay_scoring predict --essay-set 1 --run-dir outputs/application/selected-v1/set-1/han-h06-seed-43 --essay-file demo/examples/all-sets/set-1.txt
```

H06 needs the TSV, GloVe100 and frozen manifests; build controls and matching batch orders first:

```sh
python scripts/optimize_han.py init --out reports/reproduction/han
python scripts/optimize_han.py train --out reports/reproduction/han --experiments H00 --seeds 42 43 44
python scripts/prepare_han_glove.py --out reports/reproduction/han --seeds 42 43 44
python scripts/optimize_han.py train --out reports/reproduction/han --experiments H06 --seeds 42 43 44
```

For a GloVe file with the documented extra final `<unk>` row, add `--allow-extra-unk`. See [experiment definitions](configs/experiments.json) and [selected configurations](configs/application-selected-v1.json).

Additional validation experiments, **after restoring their required inputs**:

```sh
python scripts/run_han_robustness.py init --out reports/reproduction/robustness
python scripts/run_han_robustness.py train --out reports/reproduction/robustness --experiments H11 H12a H12b H13
python scripts/train_residual_traits.py --out outputs/reproduction/residual --epochs 20 --batch-size 96 --seed 42
# Add --debiased for the length-controlled residual experiment.
python scripts/train_contextual_aes.py --preset nli-frozen --prepared data/processed/contextual-reproduction --validate-only
python scripts/train_contextual_aes.py --preset nli-frozen --prepared data/processed/contextual-reproduction --device auto --out outputs/reproduction/contextual
```

Robustness requires controls/checkpoints at the fixed `reports/han-optimization-v1/` location, regardless of `--out`. Residual training needs the selected HAN bundle and trait CSVs. The contextual preset specifies 3 pretraining + 6 fine-tuning epochs; `--dry-run` checks forward execution and `--resume` requires matching settings. Missing run metadata limits verification of historical settings.

After restoring the original prepared bundle, checkpoints and saved comparison inputs:

```sh
python scripts/compare_contextual_validation.py --out reports/reproduction/contextual-comparison.json
python scripts/evaluate_source_evidence.py --device cpu --out reports/reproduction/source-evidence.json
python scripts/evaluate_source_ranker.py --device cpu --out reports/reproduction/source-ranker.json
```

`evaluate_source_ranker.py` **fits three heads before validation**. It also needs the pinned NLI snapshot specified in `src/essay_scoring/contextual/source_evidence.py`. These scripts use validation/authored probes, not original test essays.

Test evaluation requires both baseline runs to be selected on validation and locked first:

```sh
python -m essay_scoring finalize --run-dir outputs/reproduction/set-1/ridge --note "Selected using validation only."
python -m essay_scoring finalize --run-dir outputs/reproduction/set-1/han --note "Selected using validation only."
python -m essay_scoring evaluate --final-model --run-dir outputs/reproduction/set-1/ridge --device cpu --output reports/reproduction/ridge-test.json
```

Repeat evaluation with the HAN run and a distinct output if needed. Never tune on historical test results. `scripts/train_all_sets.py` also opens test; it is not validation-only.

## Artifacts and launching FOLIO

The selected bundle contains **8 HAN + 8 Ridge models**, metadata, checksums and selection locks; its [catalog](outputs/application/selected-v1/application-models.json) identifies each run. Inference needs neither the dataset nor raw GloVe:

```sh
python -m essay_scoring.demo --runs-root outputs/application/selected-v1 --port 8002
```

FOLIO uses a separate research server. First restore **all eight** residual `set-N/adapter.pt` and `set-N/run.json` files and matching selected HAN parents:

```sh
python -m essay_scoring.experimental.semantic_review --runs-root outputs/semantic-experiments/residual-seed42-v1 --port 8001
# Optional research endpoint; also requires contextual and NLI artifacts:
python -m essay_scoring.experimental.semantic_review --port 8003 --experimental-source-ranker reports/source-ranker-v1/evaluation.json
```

Open the printed address for FOLIO; `/semantic-review.html` exposes the optional Source Ranking control. Readings are `Prompt-3.txt` through `Prompt-6.txt` in `data/external/asap-plus-plus/context/normalized/sources/`, overridable with `--source-dir`.

**Artifact status:** selected baseline weights are present. Residual/shared weights, contextual `best.pt`/completion metadata, prepared contextual data and encoder/NLI snapshots are missing. Contextual `finetune/last.pt` is only an LFS pointer. Source Ranker coefficients survive in its JSON but need the missing base artifacts. FOLIO live inference requires restoration; sample content is illustrative.

## Results and limitations

Saved **validation** results on the same 1,294 original essays, macro over eight prompts ([source JSON](reports/contextual-evaluation-v1/post-training-comparison.json)):

| Model | QWK ↑ | NMSE ↓ |
|---|---:|---:|
| Selected Ridge | 0.6922 | 0.018279 |
| Selected HAN H06 | 0.7447 | 0.016208 |
| Residual HAN | 0.7741 | 0.015710 |
| Length-controlled residual | 0.7632 | 0.016023 |
| Contextual AES | 0.7625 | 0.017159 |
| Fixed residual + contextual blend | 0.7797 | 0.014551 |

Robustness screening [shortlisted no H11–H13 variant](reports/han-robustness-v1/selection.json) under its predeclared gates; the application retains H06.

On **source prompts 3–6 only** (708 validation essays), the evidence-ranking head records QWK **0.7822**, NMSE **0.022600**, versus the blend's **0.7634 / 0.022959**. Authored short-correct ordering improves from 2/16 to 11/16, while human-scored length-conflicting pair accuracy barely changes (69.95% → 70.07%). Calibration alone recovers nearly the same QWK; see the [Source Ranker assessment](reports/source-ranker-v1/assessment.md).

Results are validation-selected, not multi-seed averages or independent test estimates. The blend's QWK improvement interval versus residual includes zero. Authored probes lack teacher grades; target-passage feedback is unvalidated, and removal sensitivity is not a causal/additive explanation. Length dependence and retrieval errors remain. Historical HAN/Ridge test evidence concerns separate experiments; **no verified test results are provided for Contextual, the ensemble or Source Ranker**.

## Tests and further reading

```sh
python -m unittest discover -s tests -v
```

Tests cover data/metrics, checkpoint integrity, model objectives, contextual toy-encoder/resume contracts, reading offsets and HTTP integration. Bundle tests need selected artifacts; HTTP tests need loopback permission. On macOS, prefix the command with `TMPDIR=/private/tmp` to avoid downloader-fixture path aliasing. Browser acceptance and real-backbone quality require separate verification.

Detailed evidence: [original report](report.md), [semantic experiments](docs/semantic-scoring-roadmap.md), [contextual assessment](reports/contextual-evaluation-v1/assessment.md), and [source evidence assessment](reports/source-evidence-v1/assessment.md). Some documents describe earlier preparation phases; use the saved evaluation artifacts and stated scopes for result claims.

References: [HAN — Yang et al. (2016)](https://aclanthology.org/N16-1174/), [GloVe — Pennington et al. (2014)](https://nlp.stanford.edu/projects/glove/), [ASAP++ — Mathias & Bhattacharyya (2018)](https://lwsam.github.io/ASAP%2B%2B/lrec2018.html), and the [NLI DeBERTa model card](https://huggingface.co/cross-encoder/nli-deberta-v3-small). Dataset author repositories are linked above.
