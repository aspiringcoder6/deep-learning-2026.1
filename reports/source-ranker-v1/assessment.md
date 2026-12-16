# Frozen scoring heads for source-based essays

## Review

A quick assistant review checked all 16 source facts and judged both pair types for each fact. It separately marked whether the factual error was central, supporting, or peripheral to the rubric. On six of the 16 short-versus-long comparisons the reviewer recorded a tie or uncertainty. For one of the ten clear preferences, the longer response addressed the prompt more directly despite the incidental factual error. These are provisional judgments from one reviewer. [provisional-review.csv](provisional-review.csv)

The review also inspected 12 original training responses from sets 3 and 6, with three flagged and three unflagged examples per prompt. This was a convenience sample of the first eligible rows in each group. In four of the six flagged cases, the top excerpt did not address the claim. The other two involved a garbled quotation and an overgeneralization. None of the six top excerpts established a clear, rubric-material contradiction in this review. One unflagged answer added an unsupported detail about the climate. These cases illustrate retrieval and interpretation errors. The sample is too small and too selective to estimate error rates. The original response text remains in the local audit output.

## Training and evaluation

The frozen residual and contextual scores supply the 50/50 starting score. Three small heads learn a bounded correction for sets 3–6. The scores for the other four prompts come directly from the blend. The calibration control uses the blend, disagreement between its components, and prompt indicators. The evidence head also uses three summaries of retrieved entailment and contradiction probabilities. The ranking head adds a preference loss to the evidence head's holistic loss.

Training used 725 original training responses, including 384 randomly selected holistic anchors and 192 genuine human-score ranking pairs. The ranking loss also used eight distinct factual pairs from the older NLI pilot as proxy supervision. The newly reviewed cases and the 708 source-based validation responses were held out from head fitting. The 1,294-essay validation comparison still uses base checkpoints previously selected on that validation split. The original test split was outside this experiment.

## Results

| Candidate | Source macro QWK ↑ | Source macro NMSE ↓ | Authored equal-length order | Authored short correct first | Provisional short-case agreement |
|---|---:|---:|---:|---:|---:|
| 50/50 blend | 0.7634 | 0.02296 | 13/16 | 2/16 | 3/10 |
| Fixed contradiction penalty | 0.7243 | 0.02551 | 14/16 | 9/16 | 8/10 |
| Calibration only | 0.7819 | 0.02247 | 12/16 | 2/16 | 3/10 |
| Evidence trained on holistic grades | 0.7834 | 0.02246 | 13/16 | 2/16 | 3/10 |
| Evidence trained on grades and rankings | 0.7822 | 0.02260 | 14/16 | 11/16 | 8/10 |

The ranking head raised source-prompt QWK by 0.0188. Its paired within-prompt bootstrap interval was +0.0018 to +0.0365, conditional on the fitted heads and existing validation split. The normalized MSE change was −0.00036, with an interval of −0.00104 to +0.00032. On ordinary source-prompt comparisons where the higher-rated response was shorter, accuracy was 70.1% with the ranker and 70.0% with the blend. Length-matched ranking accuracy decreased from 77.8% to 76.8%, and Set 5 normalized MSE increased slightly. The repeat reproduced the short-case counts. One near-tied equal-length baseline case changed order with batching.

The ranking head is the candidate for a fresh evaluation. Calibration by itself recovered nearly the same QWK, while the ranking loss produced the improvement on the authored short-answer cases. Real student pair performance and uncertainty in the scoring-error change limit conclusions about broader gains. [evaluation.json](evaluation.json)

## Reproduce

Run in the contextual environment from the repository root. The optional audit output contains student text and belongs in a local ignored directory.

```powershell
python scripts/evaluate_source_ranker.py --device cuda --precision bf16 --out .build/source-ranker-reproduction/evaluation.json
```
