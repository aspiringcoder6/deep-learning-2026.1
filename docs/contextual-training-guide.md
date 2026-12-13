# Contextual automated essay scoring: preparation and training guide

## Status

The additional data have been prepared, and a separate experimental contextual AES training/review pipeline is implemented. The task remains the **original eight ASAP-AES essay sets**. No model weights have been fitted in this preparation phase, no original held-out scores have been evaluated, and the existing application checkpoints have not been replaced.

### Prepared data (already on this machine)

Use **data/processed/contextual-v1/**. Its manifest fingerprint is
**52b1129c5e7e8d1edc7909dcde2a48995db96f8f627c1d9558bbe84bccb1c837**.

| Dataset/supervision | Train | Validation |
| --- | ---: | ---: |
| Deduplicated external essays (ASAP 2.0 and PERSUADE 2.0) | 22,659 | 2,515 |
| Human-labeled discourse effectiveness/roles | 130,016 passages | 14,247 passages |
| Original ASAP-AES essays | 10,384 | 1,294 |
| Original observed trait labels (not essays) | 45,551 | 5,678 |
| External counterfactual context pairs | 1,440 | — |
| Original human and weakly supervised quality-order pairs | 9,316 | 754 human pairs |

The two downloaded CSVs are in data/external/. The 7,725 overlapping essays are merged, not repeated as independent records. An inconsistent PERSUADE essay and four unresolved passage labels are excluded. Corpus labels remain separate; scores on different rubrics are not pooled as though they were interchangeable. Near-duplicates are grouped before external splitting using exact normalized fingerprints and a conservative lexical-shingle heuristic. The original split manifests are preserved; an original held-out response is not exported into any training/validation file. Demographic variables are not used.

**Source limitations:** the published PERSUADE source_text column gives reading titles/citations, not the article bodies. These are reference-only context for the source-based external essays. Full original-source passages are available for sets 3–6 (5,681 original training responses and 708 validation responses); these alone supply retrieved reading excerpts. The eight assignment contexts and summarized rubrics are recorded in contexts.json. Sets 7–8 use the project's documented assignment paraphrases. The data audit, file hashes, passage alignment and source coverage are in [summary.json](../reports/contextual-preparation-v1/summary.json).

The raw data, processed text, caches and model weights are ignored by Git. Copy the processed directory locally to a training machine, under your dataset access terms. Don't publish student essays or private model-training inputs. Sources: [ASAP 2.0](https://github.com/scrosseye/ASAP_2.0), [PERSUADE 2.0](https://github.com/scrosseye/persuade_corpus_2.0), [ASAP++](https://lwsam.github.io/ASAP%2B%2B/lrec2018.html).

## 1. Set up the training environment

The machine has an NVIDIA GeForce RTX 3050 Ti Laptop GPU with 4 GiB VRAM, driver 572.70 (nvidia-smi reports CUDA 12.8), but the inspected base Conda environment has CPU-only PyTorch and no Transformers. Python 3.12 in a separate Conda environment is recommended. Do not change the current project environment in place.

From the project root in PowerShell:

    conda create -n essay-contextual python=3.12 pip -y
    conda activate essay-contextual
    python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
    python -m pip install -r requirements-contextual.txt
    python -c "import torch,transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

The CUDA 12.6 package index is an example compatible with the observed Windows NVIDIA driver. Use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) for any other operating system or driver. If Conda activation does not work, prefix commands with `conda run -n essay-contextual --no-capture-output` instead. GPU training requires the CUDA test to print True. CPU mode is supported but can take substantially longer.

No pretrained encoder is stored in the project. The script downloads the tokenizer and safetensors from Hugging Face on the first real model load. A local downloaded snapshot may also be supplied with --encoder PATH --local-files-only. Do not upload student essays to an external model API; this runner processes text locally.

## 2. Choose a training preset

All presets use the same fixed data and score scales. Better semantics are a hypothesis to measure, not a promised accuracy result.

| Preset | Backbone | Encoder training | Suggested use |
| --- | --- | --- | --- |
| laptop | sentence-transformers/all-MiniLM-L6-v2 | Frozen + disk feature cache | Lowest memory, fast initial baseline |
| nli-frozen | cross-encoder/nli-deberta-v3-small | Frozen + disk feature cache | Recommended first semantic experiment on this 4 GiB laptop (test memory/time first) |
| gpu | cross-encoder/nli-deberta-v3-small | Last two layers trainable, gradient checkpointing | Stronger flexibility when a larger GPU is available; higher VRAM and time |

DeBERTa's [NLI checkpoint](https://huggingface.co/cross-encoder/nli-deberta-v3-small) was trained with natural language inference labels from SNLI/MultiNLI. Its contextual backbone initializes the essay model, **not** its pre-existing classification head. The NLI model is not a proven essay grader. The [MiniLM checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) is an alternative semantic backbone. In frozen presets, only the new hierarchy and tasks learn; the encoder is fixed and its contextual window embeddings are cached locally.

Keep multiple gigabytes of free storage for downloaded weights, caches, the last checkpoint (includes optimizer state) and the best checkpoint for each stage. The first epoch may be the slowest while building a cache. There is no measured training throughput yet.

## 3. Verify preparation without training

Already verified in the preparation environment for all three presets. Repeat on another machine if you copy the directory:

    python scripts/train_contextual_aes.py --preset nli-frozen --validate-only

This verifies file hashes, text/annotation alignment, split membership, rubric ranges, target traits, and builds the training schedule. It neither downloads a model nor starts training.

To check the real encoder/tokenizer and actual tensor inputs without fitting:

    python scripts/train_contextual_aes.py --preset nli-frozen --device cuda --dry-run

This downloads the selected model if necessary, performs a small forward-only smoke test across both corpora, span and rank losses, and reports GPU forward allocation. It does not create an optimizer, perform weight updates or save model checkpoints. Forward memory does not guarantee training peak memory, particularly when the encoder is trainable. A real-backbone dry run remains to be done on your network-enabled environment.

## 4. Start training yourself

Recommended laptop run after the CUDA and forward checks:

    python scripts/train_contextual_aes.py --preset nli-frozen --device cuda

The default directory will be outputs/contextual-aes-nli-frozen-v1/. For a lower-memory alternative:

    python scripts/train_contextual_aes.py --preset laptop --device cuda

For more capable GPU hardware:

    python scripts/train_contextual_aes.py --preset gpu --device cuda

The default --stage all performs three epochs of external pretraining, selects the best external checkpoint using validation, then performs six epochs of original-prompt fine-tuning. The runner never loads the original held-out test labels. Use --device cpu if CUDA is unavailable. If VRAM is insufficient, choose a frozen preset, or start a new run with smaller --encoder-microbatch, --doc-batch, --span-batch or --pair-batch. Reducing --max-chunks or --essay-tokens trades away some context and must be evaluated for coverage.

For a shorter initial experiment (still a real training run when you execute it):

    python scripts/train_contextual_aes.py --preset nli-frozen --device cuda --pretrain-epochs 1 --finetune-epochs 1 --span-per-epoch 4000 --pairs-per-epoch 512 --target-span-replay 1000 --target-doc-replay 200 --span-val-limit 1000 --out outputs/contextual-aes-pilot

This still uses all document examples; the reduced passage and pair samples are only for a pilot. Use the full preset for the final experiment. A pilot's sampled span-validation metrics are not directly comparable to full-span evaluation.

### Checkpoints, interruption and resume

Training is interruptible with Ctrl+C. The runner saves last.pt every 1,000 optimizer groups by default and at each epoch boundary, along with RNG, optimizer, scaler, scheduler and next-batch cursor. An interruption may lose progress since the most recent complete save. Change --save-every if needed. best.pt is the validation-selected model state, not necessarily the final epoch.

    python scripts/train_contextual_aes.py --preset nli-frozen --device cuda --resume

Use the same flags, Python/Transformers/PyTorch environment, device type, precision, source code and prepared manifest. Logging/checkpoint frequency may be changed; training configuration cannot silently change on a resume. To try different hyperparameters use a new --out path. If you want to separate the stages:

    python scripts/train_contextual_aes.py --preset nli-frozen --device cuda --stage pretrain
    python scripts/train_contextual_aes.py --preset nli-frozen --device cuda --stage finetune --resume

Each run saves run_config.json, the copied context and length-stat resources, tokenizer and encoder config. Each stage has history.json, last.pt, best.pt, best.json, best_validation_predictions.jsonl and complete.json. The selected checkpoint is verified by SHA-256 for review; after a completed run the review can work offline from this directory alone.

## 5. What the model learns

- **Contextual document representation.** The fast subword tokenizer retains original offsets. Each overlapping essay window is paired with the actual assignment and summarized criteria; original source-based tasks receive relevant excerpts retrieved from the assigned passage, not another student's essay. Reading titles are explicitly labeled as such. A small learned transformer and attentive pooling combine windows across the essay. If the window limit is reached, the input includes evenly spaced windows including the beginning/end and reports coverage.
- **Separate monotonic ordinal scoring heads.** Two external and eight original rubric heads have their own valid score ranges. Cumulative ordinal probability thresholds cannot cross; their mean gives the expected normalized score. The original topic heads are initialized from scratch and learned in fine-tuning.
- **Human writing traits.** Content, organization, language, sentence fluency, conventions, prompt adherence and other available traits are supervised only where the original rubric contains legitimate labels. Missing labels are masked. The heads do not grade unobserved traits by inventing targets.
- **Effectiveness and discourse roles.** Train directly on PERSUADE's verified effectiveness and role labels rather than equating attention weights with good writing.
- **Length and robustness.** Train-only context-normalized length/repetition features enter only a separate adequacy auxiliary head, not the holistic or trait prediction heads. Length is still implicitly observable from the text/window count; there is no claim that length bias disappears. The human length-matched pairs compare essays with a meaningful score gap, upweight cases where the better essay is shorter, and do not fabricate scores. Train-only short fragment, repeated phrase and wrong-topic pairs use relative ranking loss, not invented human grades. Source-based short answers are not treated as invalid merely because they are short.
- **Staged transfer.** All external document examples and rotating samples of real labeled spans are used during pretraining. Original fine-tuning uses all original train documents, human/synthetic comparisons, and external document/discourse replay to help retain the learned capabilities.

Implementation and default settings: src/essay_scoring/contextual/, [contextual-training-v1.json](../configs/contextual-training-v1.json), [train_contextual_aes.py](../scripts/train_contextual_aes.py). Optimization uses AdamW, different encoder/head learning rates, warmup/cosine learning-rate scheduling, accumulation, norm clipping, optional CUDA mixed precision, and a deterministic data schedule. Exact numeric reproducibility across devices is not guaranteed.

## 6. Evaluate semantics after training

First compare the target validation metrics by prompt to the original models using QWK, normalized MSE, MAE, residual-vs-length correlation, human length-matched ranking and higher-score-shorter ranking. The validation scorer also records token coverage, trait accuracy and external discourse effectiveness macro F1. The checkpoint selection criteria are in the config; they do not use the authored challenge or test set.

Run the authored semantic challenge (all eight topics, no invented human scores):

    python scripts/evaluate_contextual_challenge.py --run outputs/contextual-aes-nli-frozen-v1 --device cuda --out outputs/contextual-aes-nli-frozen-v1/authored-challenge.json

The check compares relevant developed answers against brief fragments, longer but wrong or contradictory answers, the four-word dog example and keyword repetition. It reports raw model scores, including for invalid-looking responses, so the review routing rule cannot hide poor learned grading. Expect the good answer to outrank the weaker responses; a failed order is a diagnostic, not a numerical human grade. Do not tune against this small fixed challenge. Build additional human-graded target-domain stress cases and use a fresh held-out test only once after model selection to establish performance. The previous experiment's authored challenge report is [comparison.md](../reports/semantic-comparison-v1/comparison.md).

## 7. Test an essay and inspect what helped/hurt

After both stages complete, put a sample essay in essay.txt (UTF-8) and choose the correct original prompt:

    python scripts/review_contextual_aes.py --run outputs/contextual-aes-nli-frozen-v1 --essay-set 1 --file essay.txt --json-out outputs/contextual-aes-nli-frozen-v1/essay-review.json

Or try the user's short-response example:

    python scripts/review_contextual_aes.py --run outputs/contextual-aes-nli-frozen-v1 --essay-set 1 --text "She is a dog."

The review outputs the rubric score/distribution, applicable writing traits, original text spans and character offsets, passage effectiveness and discourse-role probabilities, examples of retrieved reading context (when supplied), and changes in model score/traits after removing each selected passage.

- Positive original-minus-without delta: the passage supported this model's predicted score.
- Negative delta: the model predicted a higher score when the passage was removed.
- Small deltas or limited coverage: uncertain signal. The deltas are not additive marks, causal evidence, or guaranteed human-rater explanations.
- An obviously incomplete full-essay response (at most eight lexical words), substantial sentence repetition, or incomplete token coverage is routed to manual review instead of presented as a reliable score. The raw model prediction is still in the diagnostic output; the raw challenge does not apply these routing rules. Short source responses are not subject to the full-essay word-count rule.
- Passage effectiveness transfer is experimental: PERSUADE is argumentative/explanatory, and no original prompt has independently validated passage labels. In particular, narrative roles need different human evaluation. Retrieved source snippets are not proof of factual entailment.

The JSON response is suitable for a later web UI with green/amber/red highlights, but the existing demo is not switched to this model automatically. Use --granularity paragraph to review paragraphs, --max-ablations 0 to ablate every passage, or lower --batch-size for memory. Do not promote the checkpoint or show feedback as definitive until the new validation/challenge results and teacher-annotated passage checks support doing so.

## 8. Preparation verification and remaining work

- [Dataset audit](../reports/contextual-preparation-v1/summary.json) reports PASS.
- [Training readiness](../reports/contextual-preparation-v1/training-readiness.json) records offline contract checks and schedule verification.
- No actual pretrained-backbone forward or training has been performed by the assistant. No trained contextual checkpoint exists yet. The first manual dry run and training run are your next steps.
- An actual improvement in holistic accuracy, semantic fidelity and useful feedback can only be demonstrated after training and independent human evaluation. The original final test remains untouched and passage explanation does not yet have target-domain human labels.
