# Claim-level source evidence for ASAP-AES

**Decision.** Keep the fixed 50/50 residual–DeBERTa blend as the experimental scoring benchmark. The source-evidence penalty improved the authored factual comparisons and degraded holistic scoring on all four source-based prompts. The evidence traces are suitable for further error analysis. Automatic grade adjustments need a policy that improves both forms of evaluation.

## Validation results

The scorer averages existing validation predictions from the residual and contextual checkpoints. The experimental variant subtracts up to 10% of the rubric range from the blend. A deduction requires an NLI contradiction probability of at least 0.90 on the top result. An entailment probability of at least 0.80 anywhere among the top three results vetoes that claim's deduction. Only the strongest surviving signal contributes. The rule is fixed for this run. The evidence retriever uses each response sentence as a query against overlapping sentence windows from the assigned reading.

| Prompt | Essays | Flagged | Blend QWK | With evidence QWK | Blend NMSE | With evidence NMSE |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 172 | 53 | 0.7062 | 0.6493 | 0.03195 | 0.03464 |
| 4 | 176 | 28 | 0.8044 | 0.7712 | 0.02730 | 0.03014 |
| 5 | 180 | 23 | 0.7955 | 0.7760 | 0.01362 | 0.01495 |
| 6 | 180 | 50 | 0.7475 | 0.7006 | 0.01896 | 0.02235 |
| Sets 3–6 macro | 708 | 154 | 0.7634 | 0.7243 | 0.02296 | 0.02552 |
| All eight sets macro | 1,294 | 154 | 0.7797 | 0.7601 | 0.01455 | 0.01583 |

When the higher-rated student response was shorter, source-prompt ranking accuracy declined from 70.0% to 65.6%. The prepared validation data supplies holistic grades and pair orders. Identifying false-positive contradiction flags requires sentence-level review. These essays were available for earlier checkpoint selection. The original test set was outside this run.

## Authored factual comparisons

| Expected order | Fixed blend | With evidence |
|---|---:|---:|
| Accurate above an equally long inaccurate version | 13/16 | 14/16 |
| Short accurate above a longer inaccurate version | 2/16 | 9/16 |

The real source phrase appeared in 23/32 top-ranked excerpts with sentence queries and 16/32 with the original retriever queried by whole response. Among the top three excerpts, the counts were 29/32 and 26/32. These retrieval comparisons change both the query and the passage window. The penalty flagged 10 of 16 inaccurate versions and zero of the 32 accurate variants. The two pair types reuse the same 16 facts. The expected orders are authored hypotheses, with human holistic ratings pending. A repeat at a different NLI batch size reproduced all counts, with small BF16 differences in mean score margins.

## Independent review

Give each of two raters a separate copy of [human-review.csv](human-review.csv), the assigned reading, and the original rubric for each prompt. The worksheet shuffles rows and the order of the two responses. Keep model outputs and authored expectations out of the rating materials. Have each rater grade both responses independently on the original scale, including ties. Preserve both rater scores and record any adjudicated scores in their own columns. Join by `pair_id` and compare model ordering with the adjudicated order. Keep a separate set of examples for tuning any revised policy.

## Reproduce

Run from the project root in the contextual environment. The runner uses local checkpoints and writes to new paths.

```powershell
python scripts/evaluate_source_evidence.py --device cuda --precision bf16 --batch-size 16 --out .build/source-evidence-reproduction/evaluation.json --review-out .build/source-evidence-reproduction/human-review.csv
```

The full report includes metrics by prompt, the exact model and validation input hashes, and the NLI scores and character offsets for the authored cases. [evaluation.json](evaluation.json)
