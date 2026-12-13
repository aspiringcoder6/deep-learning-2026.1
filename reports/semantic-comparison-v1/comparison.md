# Semantic experiment comparison

same frozen validation IDs, authored post-training challenge; no test inference; no human labels for the challenge

| Model | Macro QWK | Macro NMSE | Length-matched pair accuracy | High-score-shorter accuracy | Prediction-length correlation | Authored pair orders |
|---|---:|---:|---:|---:|---:|---:|
| han | 0.7447 | 0.01621 | 0.814 | 0.789 | 0.768 | 13/16 |
| ridge | 0.6922 | 0.01828 | 0.780 | 0.703 | 0.788 | 13/16 |
| shared | 0.6608 | 0.02398 | 0.723 | 0.711 | 0.691 | 12/16 |
| residual | 0.7741 | 0.01571 | 0.809 | 0.789 | 0.782 | 13/16 |

The authored challenge contains stronger, short undeveloped, and fluent but wrong responses written after training. Relative orders are diagnostic expectations, not human-assigned grades. Do not use this challenge for model selection or claim unbiased generalization from selected validation metrics.


## Length-controlled variant

| Model | QWK | NMSE | Matched-length rank accuracy | Higher-score-shorter rank accuracy | Prediction–length r |
|---|---:|---:|---:|---:|---:|
| Published HAN | 0.7447 | 0.01621 | 0.814 | 0.789 | 0.768 |
| Published Ridge | 0.6922 | 0.01828 | 0.780 | 0.703 | 0.788 |
| Shared CNN/Transformer + traits and robustness | 0.6608 | 0.02398 | 0.723 | 0.711 | 0.691 |
| Frozen HAN residual + traits and robustness | 0.7741 | 0.01571 | 0.809 | 0.789 | 0.782 |
| Length-controlled residual + human length-rank pairs | 0.7632 | 0.01602 | 0.806 | 0.793 | 0.745 |

Candidate selection remains on validation. See length_debiased.json and paired_bootstrap.json for details, and review-verification.json for the experimental review API checks.
