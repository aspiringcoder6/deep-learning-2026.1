# Prompt-conditioned, trait-aware and explainable essay scoring
## Scope and success criteria (2026-12-13)
Keep the eight predefined ASAP prompts (argumentative 1–2, source-based 3–6, narrative 7–8). Shared learning across these prompts and external training corpora is welcome, but custom/unseen-prompt scoring is **not a product requirement**. Preserve the selected-v1 HAN/Ridge models as immutable controls. Do not change the demo's default model until a candidate passes both accuracy and robustness gates.

The remote checkpoint publication is commit 8ba1928206187d1b628363165c73e2bd5b2df756. The local checkout has the complete bundle, all 16 checkpoint hashes matching, but a merge is in progress; leave Git index, staged updates and existing deletions untouched.

## Observed problems
- Selected H06 validation macro QWK 0.744668, NMSE 0.016208; Ridge 0.692192 / 0.018279. These are validation-selected metrics, not an independent test estimate. H06 three-seed mean validation QWK 0.72090 (SD 0.01436).
- Fresh H06 Set 1 inference (scale 2–12; trusted checkpoint; CPU): "She is a dog" = 5.75144; a short relevant argument about educational technology = 5.59306; a short unrelated dog paragraph = 6.37119. Diagnostic examples are not human-labeled. These outputs demonstrate wrong ordering, not an exact expected score.
- H06 seed-42 synthetic robustness diagnostics in report.md: off-topic normalized score 0.55473, gibberish 0.42162, repetition inflation above 0.05 normalized score 0.42004; held-aside paragraph repetition is a different suite. Do not call these synthetic probe metrics human grading accuracy.
- Train-only word/token-length scan: 10,384 essays; 3 at <=4 words, 16 at <=10. Median words by set: 368, 369, 102, 87, 120, 154, 155, 642. Longer writing is useful evidence of development, but reward meaningful content rather than word count. Source-based responses are intentionally shorter.
- The HTTP server selects a prompt-specific checkpoint, then calls predict([essay]); it does not assess task fulfillment explicitly. The HAN uses static word vectors, two recurrent attention levels and one regression output. Its attention weights are not explanations of rubric quality. First 48 chunks by 64 words can hide later content. Old H11–H13 trade-offs show that adding arbitrary penalties or ranking alone is insufficient.

## Data strategy
| Priority | Source | Purpose |
|---|---|---|
| P0 | Existing ASAP TSV plus eight frozen manifests | Holistic targets and controls. Preserve original labels, ranges and IDs. |
| P0 | [ASAP++ author annotations](https://lwsam.github.io/ASAP%2B%2B/lrec2018.html) | Six score files already acquired in data/external/asap-plus-plus; use content, organization, word choice, fluency, conventions (1–2), content, prompt adherence, language, narrativity (3–6). Same essays, not 10k extra essays. |
| P0 | Original rater trait fields for 7–8 | Four or six traits per essay. Use a documented mean of first two rater trait values on the native per-rater scale as auxiliary targets, not official adjudicated holistic scores. Verify trait names against rubrics and retain third-rater data separately. |
| P1 | [PERSUADE 2.0](https://github.com/scrosseye/persuade_corpus_2.0) ([paper](https://doi.org/10.1016/j.asw.2024.100865)) | >25k argumentative essays with holistic quality and discourse-element effectiveness ratings; transfer general writing features and supervised span feedback. Most valuable for sets 1–2, and source evidence where aligned. Do not assume discourse labels transfer to narrative text. |
| P1 | [ASAP 2.0](https://github.com/scrosseye/ASAP_2.0) ([competition](https://www.kaggle.com/competitions/learning-agency-lab-automated-essay-scoring-2)) | About 24k source-based argumentative essays with rubric/source texts; pretrain quality and evidence matching, then fine-tune on original eight prompts. Authors report overlap with PERSUADE, so deduplicate before combining and never sum corpus sizes as distinct samples. Use authorized training split only. |
| P2 | [Feedback Prize: English Language Learning](https://www.kaggle.com/competitions/feedback-prize-english-language-learning) | Cohesion, syntax, vocabulary, phraseology, grammar, conventions; optional linguistic auxiliary supervision, not another ASAP grade. |
| P0/P1 | Targeted eight-prompt challenge and review dataset | Annotate genuine high/medium/low responses, insufficient but grammatical responses, relevant short answers, fluent irrelevant answers, repeated passages, prompt copying, shuffled text, gibberish, evidence mismatches. Collect sentence/paragraph quality annotations. |

ASAP++ CSVs match the official Git blob hashes. Audit prompt 2: duplicate ID has conflicting rows in training, another training ID has no traits. Mask these two records' auxiliary labels; retain their original holistic scores. Prompt 4: two extra CSV IDs outside our raw file; ignore them. Eligible train trait coverage 10,382/10,384; validation coverage 1,294/1,294 when including native traits. All raw files stay ignored. Join by (essay_set, essay_id); do not alter the frozen split, silently fix foreign identifiers or parse held-out test labels during development.

Additional corpora must preserve dataset, genre, prompt, rubric, rating scale, label provenance and text groups. Verify licensing/allowed local use and anonymization; do not upload student essays to third-party inference services without authorization. Deduplicate exact and near-duplicate essays across corpora and parent variants before splitting. Pretrain a shared quality encoder with corpus/prompt-specific heads or separate tasks; never pool incompatible grades as if the same target. Fine-tune and calibrate on ASAP train/validation only.

Begin with 300–500 targeted human-reviewed examples distributed across these 8 prompts, including short correct source answers and full-essay failures; target 150–250 for training/development and an independent 150–250 for evaluation, stratified by failure type. Two raters with rubric and adjudication for test/challenge examples. Use controlled variants only from training parent essays for training; development and challenge parent IDs are disjoint. Synthetic variants can supervise ranks, relevance and completion where the relationship is known, but do not invent human holistic scores. Explicitly mark unverified synthetic labels and avoid assuming every deletion or shuffle worsens quality. Add ~100–200 paragraph annotations to the challenge, with content/relevance/development evidence and weaker-span reasons.

## Proposed architecture
1. **Input**: essay text, known prompt identifier and prompt description, genre, scoring rubric; for sets 3–6 obtain authorized original source passages (ASAP++ author page links these). Missing source is an evidence-assessment limitation. No arbitrary new prompt API.
2. **Shared encoder**: compare existing essay-only H06 to a prompt-conditioned hierarchical encoder initialized with verified H06 word vectors for the offline pilot. The desired next encoder uses a pretrained contextual model (e.g. frozen [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) chunk embeddings + small trainable aggregation, then [DeBERTa-v3-small](https://huggingface.co/microsoft/deberta-v3-small) fine-tuning via small batches/gradient accumulation). Encode sentences/paragraphs with prompt context; positional/context aggregation across chunks covers long essays. Test long-context encoder only when resources permit. A larger pretrained model still needs explicit relevance/quality training.
3. **Multiple heads**: shared contextual document embedding conditioned on task; normalized holistic score with prompt-specific regression/ordinal bounds; masked trait heads only for applicable, annotated traits; separate learned task-adherence/adequacy head (on/partial/off-topic, sufficient/insufficient) with curated examples. Preserve original rubric ranges and return only supported trait scores. For source-based tasks compare claims and quoted evidence to passage; don't reward source copying.
4. **Training**: compare normalized MSE baseline with ordinal cumulative-classification or Huber; add masked trait loss as a separate ablation, then validated pairwise ranking and hard-negative objectives. For selected high-quality training essays, train on wrong-prompt pairs, keyword-only, redundant and short undeveloped responses without guessed holistic scores. Use quality-preserving paraphrases with verified labels for invariance. Match length/genre when generating negatives and validate transforms. Train on all eight prompts to learn common writing quality; independent prompt heads keep rubric differences. Record seeds 42/43/44, training steps, checkpoint hashes, environment and budgets.
5. **Length without shortcuts**: show prompt-specific train length quantiles and answer-type profiles. Word count, unique content and redundancy are diagnostics and optional controlled features. Contrast good short vs bad long essays, length-matched ranked pairs, and high-quality essays with arbitrary padding or repetition. Include length-only control and ablate explicit features. A one-line response to a full essay can be insufficient; a concise correct source answer may be excellent. Avoid universal word-count floors. Only apply rubric-mandated score caps; otherwise use calibrated uncertainty/needs-review for insufficient or off-topic signals.
6. **Explainability**: segment essays with original text offsets. Compute per-sentence/paragraph perturbation attribution (original prediction minus prediction with segment omitted/masked). Positive/negative deltas indicate model sensitivity, not independent causal quality or additive points; length and context are confounders. Train a separate span quality/evidence head using PERSUADE discourse labels and local rater annotations. Display supported trait scores, positive and weak spans, evidence, concise rubric-specific reasons, uncertainty. Do not infer grammar problems or causal explanations from attention weights alone. For unverified span heads show explicitly labeled diagnostic attributions, not purported human feedback.

A response such as "She is a dog" should not receive positive development credit merely because it contains topical words. A long unrelated response should not outrank a genuinely relevant, well-developed one. For the narrative prompts, credit focus, development, sequencing and language rather than demanding argumentative structure.

## Experiment sequence and deliverables
| ID | Experiment | Advance only if |
|---|---|---|
| S00 | Restore/reload all 16 selected checkpoints; verify validation metrics; score controlled short/off-topic/repetition probes; length bins and matched-length quality ranking | Integrity verified, clear baseline; note runtime/version differences |
| S01 | Join audited ASAP++ and native traits, freeze train/val manifests. Train shared prompt-conditioned H06 initialization, then add masked trait multitask heads | No test leakage; report trait MAE/QWK where rubric scale appropriate; compare validation and robustness |
| S02 | Train explicit relevance and completeness supervision + length contrast, then rank/robustness losses separately | Strong independent dev/probe behavior with no scoring shortcuts |
| S03 | Pretrain/fine-tune contextual sentence/essay encoder; compare essay-only against prompt-conditioned model under matched data/budget; incorporate source passages for 3–6 | Gains in semantic ordering and ordinary essays with appropriate compute |
| S04 | Additional PERSUADE/ASAP2 general-quality pretraining, corpus-specific heads, deduplicated training-only subsets; optional ELL language traits | Incremental benefit vs same model without data transfer |
| S05 | Span-level quality training and attribution; evidence-based explanations with user-demo JSON | Human reviewers agree with highlighted strengths/weaknesses; stable attribution |
| S06 | Ordinal calibration, uncertainty/review gates, 3-seed comparisons and optional validated ensemble | All acceptance criteria below |
| S07 | New versioned bundle (do not overwrite selected-v1) and backward-compatible detailed endpoint/UI; independent frozen challenge evaluation and approved historical test evaluation | No unapproved blind-test reuse, reliable score and feedback, latency within budget |

## Proposed metrics and acceptance gates (targets, not claims)
- In-domain: macro per-prompt QWK and NMSE (current controls above), plus MAE, within-one-rating, per-score/per-length residuals, worst prompt, human-human agreement. Aim macro QWK >= 0.79 and NMSE <= 0.014 on comparable development splits; accept lower score only with explicitly documented robustness trade-off and no material per-prompt collapse. Compare same conditions, 3 seeds, paired/bootstrap confidence intervals; report selected vs mean metrics separately.
- Robustness: human-labeled off-topic/insufficient high-score rate (target <=5% of genuinely poor responses at a prespecified normalized high-score threshold), review/invalid recall >=95% and valid-response false rejection <=5% on suitably sized stratified examples; do not always reject. Same prior repetition suite inflation >0.05 target <=10% vs H06 ~42%. Target >=90% correct human-reviewed quality rankings incl. length-conflicting pairs; check no new length-only bias. Unlabeled variants support pair order/invariance diagnostics only.
- Explainers: blinded rater agreement that strongest/weakest highlighted spans reflect correct rubric reasoning (pilot target >=80% on at least 100 reviewed spans); evaluate unsupported/fabricated reasons separately. Measure faithfulness and stability under quality-preserving changes; do not equate attention weights with model contributions.
- Calibration: use a development-only confidence threshold and report coverage vs error, calibration curves, valid short-answer behavior, subgroup/per-prompt errors where counts support them. The historical ASAP test was examined before; use a new independently labeled challenge for strong generalization claims; do not tune after final test.
- Compute: this machine has an RTX 3050 Ti Laptop GPU 4 GB, current usable Conda base is CPU PyTorch 2.14.1, sklearn 1.8.0 (published Ridge 1.10.0 cross-version warning). Current uv venv cannot launch. Direct external network connections are restricted. Start local with cached verified H06 embeddings and a shared small network; external contextual weights/corpora and possibly a larger GPU are needed for S03/S04. Never silently change the existing environment or deploy a weak experimental model.

## Integration contract
Keep the existing API/scoring behavior intact while experimenting. Add versioned model/training modules, artifact metadata and a detailed endpoint only after promotion. Planned response: score/rubric scale, applicable predicted traits and ranges, input diagnostics, review status, sentence/paragraph offsets and sensitivity deltas, calibrated span judgments/reasons where validated, limitations for missing sources. If no valid semantic score, return review status rather than fabricate a grade. No automatic high-stakes grading without human oversight.

## References
- Mathias & Bhattacharyya (2018), ASAP++: https://aclanthology.org/L18-1187/
- Do, Kim & Lee (2023), prompt/trait interaction for AES: https://aclanthology.org/2023.findings-acl.98/
- Li & Ng (2024), cross-prompt AES model-component analysis (useful for ablations even though unseen-prompt deployment is out of scope): https://aclanthology.org/2024.acl-long.414/
- PERSUADE 2.0 primary corpus paper: https://doi.org/10.1016/j.asw.2024.100865
- Original ASAP competition: https://www.kaggle.com/competitions/asap-aes/data


## Execution record — first experimental cycle

**Completed, 2026-12-13.** The original dataset checksum and all eight frozen manifests were validated. All 16 published model checkpoint SHA-256 hashes matched after the user's pull. The local Git merge remains pending; no existing staged changes, original model files or historical reports were overwritten. Fresh baseline inference reproduced all eight HAN/Ridge QWK values with very small continuous floating-point differences (Conda base CPU PyTorch; Ridge pickle version warnings recorded). No held-out test inference.

- Six author CSVs in `data/external/asap-plus-plus/` verified byte-for-byte against their Git blobs; 10,382 training essays with eligible trait labels; 2 records retained for holistic supervision only. Native traits are scored as first-two-rater means with proper per-rater bounds (7: 0–3; 8: 1–6).
- Four original reading passage PDFs for sets 3–6 and six author guidelines PDFs downloaded and verified; context extracted in `data/external/asap-plus-plus/context/`, with normalized UTF-8 text in `context/normalized/` and provenance. The experimental models do **not** consume full source passages yet.
- Baseline, shared prompt-conditioned candidate, residual candidate and length-controlled candidate actually ran; each adaptive model is seed 42 only. New checkpoints are experimental and remain outside the published selected-v1 bundle.
- `outputs/semantic-experiments/residual-debiased-seed42-v1/` is an aborted intermediate (variable shadowing in the reporting stage); v2 is the completed experiment. Do not use the incomplete v1 output.

### Executed validation comparison

| Model | QWK | NMSE | Matched-length rank accuracy | Higher-score-shorter rank accuracy | Prediction–length r |
|---|---:|---:|---:|---:|---:|
| Published HAN | 0.7447 | 0.01621 | 0.814 | 0.789 | 0.768 |
| Published Ridge | 0.6922 | 0.01828 | 0.780 | 0.703 | 0.788 |
| Shared CNN/Transformer + traits and robustness | 0.6608 | 0.02398 | 0.723 | 0.711 | 0.691 |
| Frozen HAN residual + traits and robustness | 0.7741 | 0.01571 | 0.809 | 0.789 | 0.782 |
| Length-controlled residual + human length-rank pairs | 0.7632 | 0.01602 | 0.806 | 0.793 | 0.745 |

These are validation-selected candidate metrics from the same 1,294 validation essays, not independent test estimates. The residual has better QWK/NMSE, while length-controlled residual reduces explicit count dependence and only slightly improves length-conflict ranking. Do not equate correlation with bias: the genuine human ratings also correlate with length. Pair performance is needed alongside aggregate correlation.

The post-training authored challenge has 16 expected quality orders across the eight prompts; original HAN and residual each satisfy 13/16. Residual scores each good response above its very short fragment (8/8), but fails harder fluent wrong answers on sets 3, 6 and 7. The shared model has 12/16. These are authored, non-human-rated relative expectations; never tune to this seen challenge. Source-grounded understanding and narrative development remain weak.

Paired validation bootstrap (1,000 within-prompt resamples, conditional on selection): residual QWK gain 0.0291, 95% interval [0.0165, 0.0414]; residual NMSE change -0.000493, interval [-0.000884, -0.000117]. These are descriptive uncertainty intervals, not a correction for selection optimism.

Reports: `reports/semantic-baseline-v1/`, `reports/semantic-comparison-v1/` (comparison, authored challenge score orders, length-debiased metrics, paired bootstrap, review example), and versioned experiment outputs. The full raw TSV and all source/trait downloads are ignored by Git.

### Review prototype and reproduction

Start Folio, the old-library themed interface for the experimental essay reviewer, from the repository root:

```powershell
$env:PYTHONPATH = 'src'
& 'D:/miniConda/python.exe' -B -m essay_scoring.experimental.semantic_review --port 8001
```

Open `http://127.0.0.1:8001/` to explore a sample report or review your own draft on one of the eight prompts. A review uses the original score range for that prompt and includes estimated trait scores and a repeated-wording check. Expand **How passages affect the score** to see selected omission tests. Choose a check or result to highlight its passage. To keep an essay and its report, select **Save to history** in the report or check the save option when submitting. Search history by title or essay text, filter by topic, and reopen a saved essay to revise it. History stays in the browser profile at this server address across page reloads and server restarts.

The server defaults to `outputs/semantic-experiments/residual-seed42-v1`. Pass `--runs-root outputs/semantic-experiments/residual-debiased-seed42-v2` to use the length-controlled candidate. Open `http://127.0.0.1:8001/semantic-review.html` for the research view with raw model sensitivity and trait deltas. The experimental model uses the essay text for source-based prompts. Check factual details against the assigned reading.

Select **Revise draft** from a report, submit the new version, and choose **Compare drafts** to see text edits and estimated score and trait changes on the same prompt. Saving both reports keeps the comparison available in History. Comparisons between unsaved drafts are available for the current session.

For prompts 3–6, the writing desk opens the assigned reading, and the report shows excerpts with wording that overlaps the essay. Select an essay excerpt to find it in your response, or open the full reading to check the context. The local readings are loaded from `data/external/asap-plus-plus/context/normalized/sources`. Use `--source-dir` to select another folder with the four `Prompt-N.txt` files. When the local files are unavailable, Folio links to the original reading.

The source ranker is available as a separate experiment in the research view. In the contextual environment, start a second server with the fitted artifact and open `http://127.0.0.1:8003/semantic-review.html`. Choose a source-based prompt, then select **Run experimental ranker**.

```powershell
$env:PYTHONPATH = 'src'
python -m essay_scoring.experimental.semantic_review --port 8003 --experimental-source-ranker reports/source-ranker-v1/evaluation.json
```

Commands (use new output paths for reruns):

```powershell
$env:PYTHONPATH = 'src'
& 'D:/miniConda/python.exe' -B scripts/audit_semantic_baseline.py --out reports/semantic-baseline-reproduction --threads 2
& 'D:/miniConda/python.exe' -B scripts/train_prompt_trait.py --out outputs/semantic-experiments/shared-reproduction --mode robust --epochs 5 --batch-size 32 --threads 4
& 'D:/miniConda/python.exe' -B scripts/train_residual_traits.py --out outputs/semantic-experiments/residual-reproduction --epochs 20 --batch-size 96 --threads 3 --neg-per-type 192
& 'D:/miniConda/python.exe' -B scripts/train_residual_traits.py --out outputs/semantic-experiments/debiased-reproduction --epochs 20 --batch-size 96 --threads 3 --neg-per-type 192 --debiased
& 'D:/miniConda/python.exe' -B scripts/compare_semantic_experiments.py --out reports/semantic-comparison-reproduction
& 'D:/miniConda/python.exe' -B scripts/explain_prompt_trait.py --residual-root outputs/semantic-experiments/residual-seed42-v1 --essay-set 1 --essay-file demo/examples/all-sets/set-1.txt
```

### Concrete next stage (blocked on external downloads/contextual encoder)

The local sandbox could read public author resources through approved connectors but direct external HTTP connections were denied. No pretrained MiniLM/DeBERTa text encoder was cached; Conda base has CPU torch and no Transformers. The existing uv virtual environment cannot launch. Keep current runtime unchanged. To proceed with meaningful contextual transfer and human-validated span judgments, obtain the following authorized training artifacts (not competition test data):

1. [ASAP 2.0 official training ZIP](https://github.com/scrosseye/ASAP_2.0/blob/main/ASAP_2_Final_github_train.zip) (~10.7 MB), place it in `data/external/asap2/`. Use source passages/rubric from the same repository. Retain source corpus and score metadata.
2. [PERSUADE 2.0 official training CSV](https://drive.google.com/file/d/13phHyDzIsb0MHyJr6q-B-qIa9P2tM135/view?usp=sharing) (616,894,963 bytes; author Drive SHA-256 `f61319edd8bf16a982711ea0399fad59c05afaec05cdf0767f16a2c05c467e23` at check time), place it in `data/external/persuade/`. Ingest in chunks, dedupe repeated full essay rows by essay ID and align discourse spans; group by writer/essay ID, deduplicate against ASAP2 and verify licenses. Prioritize effectiveness labels for supervised feedback.
3. [MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) offline model snapshot, or DeBERTa-v3-small after a VRAM pilot, under `data/external/models/`. Set up a dedicated compatible Python environment with Transformers/tokenizers; do not modify the current working environments without need. Frozen contextual embeddings first; then parameter-efficient source/essay cross-encoder training on the 8 prompts.
4. Use authorized cleaned passages for 3–6; actual source-conditioned cross-attention/evidence matching and rubric-specific trait heads, including annotated claim contradictions. Add genuine labeled narrative and short source-response examples, not only argumentative examples. Train segment/discourse quality on PERSUADE and target-prompt annotations, validate feedback with human reviewers. Calibrate low-content/off-topic review status and retest on a newly authored independent human-rated challenge. Promote no model until this evidence exists.


### Verification and local state

- All **80 unit/integration tests passed** on the compatible bundled CPython 3.12.16 runtime with the project .venv packages (PyTorch 2.15.0 CPU, scikit-learn 1.9.1); 7 new tests cover trait IDs/masks, model shape/backpropagation, residual baseline preservation, length masking, and attribution. A pre-existing Windows fixture produced double CRLF; the one-line test-fixture fix normalizes before constructing the simulated CRLF manifest. Production artifact-integrity behavior is unchanged.
- HTTP reviews for all eight sets, invalid prompt/blank essay rejection, JavaScript syntax, and a browser visual + sample essay smoke test passed. Local experimental review server is running at http://127.0.0.1:8001/.
- A paired bootstrap of validation is saved; actual semantic human feedback still requires independent labels. No model was promoted, no Git commit or push performed. The user-initiated merge remains pending; complete it before staging new work.
