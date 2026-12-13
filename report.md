# Báo cáo so sánh các cấu hình ASAP-AES đã chạy

## Kết luận

**Giữ HAN H06: GloVe 6B 100d fine-tune + hierarchical BiGRU/attention gốc.** Trên cùng validation splits của8 đề, mean3 seeds42/43/44 đạt macro QWK **0,72090 ±0,01436**, NMSE **0,01751 ±0,00100**, length-matched pair accuracy **79,50% ±1,81%**. H11–H13 chưa giải quyết đồng thời accuracy, repetition, length-conflict ranking và abnormal scores; không chạy tổ hợp H10/H14 hoặc thêm seed cho các cấu hình không đạt screening.

Application đã ghép8 HAN H06 và8 Ridge theo validation NMSE từng set, QWK secondary. Ridge ưu tiên accuracy theo lựa chọn người dùng, gồm TF-IDF+độ dài ở set1/3/5. Cả hai model được phục vụ riêng; không ensemble hoặc trộn điểm.

## Dữ liệu, protocol và giới hạn

- Target duy nhất: `domain1_score`. Không dùng rater/domain2/trait làm features. Raw TSV SHA-256 `cf04127eaff3224ce4aab64654e62e5738d3d672c61bb998546dd1674c60d312`; raw không đổi.
-8 manifests đóng băng, split seed42, xấp xỉ80/10/10. Cleaning: strip, loại rỗng và text trùng casefold/whitespace, giữ ID nhỏ nhất.12.976 rows nguồn,12.972 sạch; set3/4 mỗi set loại2 bài trùng. Vocab/TF-IDF/scaler fit train-only.
- Model/checkpoint/seed selection chỉ dùng validation; **không chạy final-test inference trong các cải tiến này**. Test ASAP đã được xem trong lịch sử dự án; không tuyên bố untouched benchmark.
- QWK cao tốt, tính sau clip+half-up rounding; MSE/MAE từ continuous clipped scores. NMSE=MSE/range², NMAE=MAE/range. Macro là unweighted mean8 prompts; không xem QWK là accuracy%.
- Synthetic robustness variants không có human holistic scores, không tính QWK trên variants hoặc suy ra off-topic detector accuracy.
- H00 đã khớp production trên controlled inputs; H00 set8 khớp bit-exact weights với control CPU trước đó. Historical MPS khác CPU nhưng thiếu initialization/batch traces để quy nguyên nhân; không giả định backend là nguyên nhân duy nhất.

## Các cấu hình đã thực thi

Common HAN:48 chunks×64 tokens, BiGRU hidden32 mỗi chiều ở word/sentence, dropout.2, batch16,5 epochs, AdamW lr.001/wd.01, normalized MSE, CPU2 threads. Best checkpoint theo validation NMSE. Có19 Ridge fits,3 E2 HAN runs,112 H00–H09 main runs+1 H09 pilot,32 H11–H13 runs. Mean/word-count diagnostics và historical controls được tách riêng.

| ID | Thay đổi / phạm vi |
|---|---|
| E0 | Set3: original text vs conservative versioned encoding view, same TF-IDF/Ridge alpha1 |
| E1a | Set2/3: word TF-IDF(1,2), max30k; Ridge alpha.1/1/10 |
| E1b | Set2/3: thêm char_wb(3,5), max30k; alpha giữ từ E1a |
| E1c | Set1/3/5: word count, TF-IDF, TF-IDF+train-standardized word count; alpha1 |
| E2a | Set8:48→96 chunks, fixed train48 vocabulary; matched CPU control |
| E2b | Set8:48 chunks, max20 epochs, patience3, min_delta normalized MSE.0001 |
| H00 | Random64; word/sentence attention |
| H01 / H02 / H03 | Word mean / sentence mean / both masked mean; keep GRUs |
| H04 | Random100 dimension-matched control |
| H05 / H06 | GloVe100 frozen / trainable; same initial matrices/body |
| H07 | Ranking on H00: gap≥.20, relative length≤.10, margin.10, weight.10 |
| H08 | H00 +1 sentence MHA layer,4 heads, residual+LayerNorm |
| H09 | H00 + disruption classification head, weight.10; score regression only originals |
| H11 | H06 +.10*relu(pred_repeated−pred_original.detach()−.02),≤4 extra repeated essays/update |
| H12a / H12b | H06: training-only eligible tokens→UNK probability.01/.03; PAD masks preserved |
| H13 | Same ranking objective on H06,≤4 extra pairs/update |

Exact common/variant configuration: [configs/experiments.json](configs/experiments.json). Per-run actual config/history: [HAN configs](reports/han-optimization-v1/experiment_configs), [H11–H13 configs](reports/han-robustness-v1/experiment_configs), [Ridge run records](reports/improvements-v1/ridge). These include best epochs, budgets, initial hashes, trainable counts and measured runtime.

## Ridge và sequence/convergence ablations

| Set | Experiment | QWK | NMSE | MAE |
|---|---|---:|---:|---:|
| 1 | E1c-length | 0.7724 | 0.007673 | 0.6633 |
| 1 | E1c-tfidf | 0.7228 | 0.009508 | 0.7734 |
| 1 | E1c-tfidf-length | 0.8070 | 0.006856 | 0.6438 |
| 2 | E1a-alpha-0.1 | 0.6422 | 0.012442 | 0.4388 |
| 2 | E1a-alpha-1 | 0.5927 | 0.012760 | 0.4503 |
| 2 | E1a-alpha-10 | 0.4809 | 0.017934 | 0.5488 |
| 2 | E1b-word-char | 0.6865 | 0.012698 | 0.4431 |
| 3 | E0-original | 0.5684 | 0.044979 | 0.5168 |
| 3 | E0-repair | 0.5684 | 0.044979 | 0.5168 |
| 3 | E1a-alpha-0.1 | 0.5820 | 0.047015 | 0.5119 |
| 3 | E1a-alpha-1 | 0.5684 | 0.044979 | 0.5168 |
| 3 | E1a-alpha-10 | 0.1408 | 0.057146 | 0.6032 |
| 3 | E1b-word-char | 0.5860 | 0.040181 | 0.4828 |
| 3 | E1c-length | 0.7062 | 0.038646 | 0.4498 |
| 3 | E1c-tfidf | 0.5684 | 0.044979 | 0.5168 |
| 3 | E1c-tfidf-length | 0.6798 | 0.036732 | 0.4427 |
| 5 | E1c-length | 0.7376 | 0.017976 | 0.4083 |
| 5 | E1c-tfidf | 0.7003 | 0.020456 | 0.4468 |
| 5 | E1c-tfidf-length | 0.8090 | 0.014908 | 0.3869 |

E0 sửa artifacts đã nhận diện nhưng TF-IDF predictions không đổi. E1a chọn alpha.1 cho set2 và1 cho set3. E1b set3 NMSE giảm10,67% so Ridge gốc; E1b set2 QWK cao hơn nhưng NMSE kém word-only alpha.1. TF-IDF+length tăng accuracy set1/3/5 nhưng repetition inflation lớn, không được gọi là cải thiện robustness.

E2a xóa truncation set8 (train101/579, val8/72→0) nhưng matched CPU NMSE.005938→.005959, không cải thiện. E2b dừng epoch6/best epoch3, khôi phục cùng checkpoint control. Không ghép các thay đổi thất bại.

## H00–H09: macro validation seed42

| ID | QWK | NMSE | Pair accuracy | Repetition inflation | Gibberish normalized score | Train total(s) |
|---|---:|---:|---:|---:|---:|---:|
| H00 | 0.66429 | 0.020134 | 0.76483 | 42.0% | 0.67045 | 66.0 |
| H01 | 0.66154 | 0.020230 | 0.75448 | 43.1% | 0.62225 | 60.9 |
| H02 | 0.65460 | 0.020264 | 0.76233 | 41.0% | 0.62519 | 65.1 |
| H03 | 0.65064 | 0.020362 | 0.75180 | 43.1% | 0.63187 | 61.0 |
| H04 | 0.68172 | 0.021100 | 0.74048 | 41.3% | 0.59208 | 66.5 |
| H05 | 0.69491 | 0.018021 | 0.78516 | 46.5% | 0.48559 | 60.2 |
| H06 | 0.71312 | 0.017861 | 0.79223 | 42.0% | 0.42162 | 65.7 |
| H07 | 0.67739 | 0.020645 | 0.75906 | 44.1% | 0.63128 | 107.2 |
| H08 | 0.64075 | 0.020919 | 0.74348 | 42.8% | 0.56407 | 67.4 |
| H09 | 0.65791 | 0.020278 | 0.74901 | 40.7% | 0.66476 | 124.2 |

H06 so Random100: QWK+.0314, NMSE giảm15,35%, pair accuracy+.052 ở seed42. Random100 không tự cải thiện đồng thời mọi metric. H05 giảm error nhưng repetition tăng; H08/H09 không vượt multiobjective screening trong ngân sách5 epochs. Attention weights không là causal explanations. H09 có1 pilot set8:4 raw edits không đổi encoded48-chunk input; pilot giữ riêng, retrain set8 sau lọc no-ops, không đưa pilot vào macro/selection.

GloVe lấy từ Stanford HF fallback vì primary không kết nối được; không download model khác. ZIP SHA-256 `6471382cdd837544bf3ac72497a38715e845897d265b2b424b4761832009c837`; vector file SHA-256 `be4367dd257eb945217234f16307c5c74236b648a222cc0b4ffd0dda6a3350b6`. Fallback file400.001 rows gồm400.000 lexical vectors+final `<unk>` marker; raw giữ nguyên, marker loại khỏi lookup, HAN UNK vẫn deterministic. Không malformed/duplicate-token/nonfinite rows;100 dimensions. Có1 strict-validation scan thất bại count rồi1 corrective union extraction scan cho cả8 vocabularies. Coverage token-frequency94–98%; xem [embedding_coverage.csv](reports/han-optimization-v1/embedding_coverage.csv).

## Stability và so với TF-IDF Ridge

| Model | QWK mean±sample SD | NMSE mean±sample SD | Pair accuracy mean±SD |
|---|---|---|---|
| H00 | 0.67418 ± 0.00891 | 0.02044 ± 0.00028 | 0.76109 ± 0.01856 |
| H06 | 0.72090 ± 0.01436 | 0.01751 ± 0.00100 | 0.79501 ± 0.01809 |

Ba seeds42/43/44 cùng frozen splits. H06 NMSE giảm14,31% so H00; mean QWK và NMSE cải thiện ở8 set. Tuy vậy word-count-only vẫn vượt mean H06 về QWK ở set1/3. Prediction-length correlation mean seed42 tăng.702→.767 dù matched-pair accuracy tăng; chưa loại bỏ length shortcuts.

| Portfolio trên cùng validation | Macro QWK | Macro NMSE |
|---|---:|---:|
| Original TF-IDF Ridge | .64797 | .020375 |
| Ridge shortlist (set2 alpha.1, set3 word+char; other sets original) | .65635 | .019735 |
| Ridge best validation NMSE từng set, gồm length features | .69219 | .018279 |
| H06 mean3 seeds | .72090 | .017514 |

H06 tốt hơn trung bình các Ridge đã thử, không phải mọi set và không chứng minh optimality. Accuracy-best Ridge vẫn hơn H06 ở set1/5. Các checkpoint chọn bằng validation có selection optimism; không đánh đồng với test/generalization estimates.

## H11–H13: còn lại các failure modes

| ID seed42 | QWK | NMSE | Conflict accuracy | Repetition inflation | Gibberish score | Off-topic score |
|---|---:|---:|---:|---:|---:|---:|
| H00 | 0.66429 | 0.02013 | 0.71061 | 0.42044 | 0.67045 | 0.66319 |
| H06 | 0.71312 | 0.01786 | 0.78137 | 0.42004 | 0.42162 | 0.55473 |
| H11 | 0.66600 | 0.01989 | 0.77566 | 0.31855 | 0.44479 | 0.54184 |
| H12a | 0.72640 | 0.01724 | 0.78921 | 0.41964 | 0.46789 | 0.65331 |
| H12b | 0.72401 | 0.01730 | 0.79954 | 0.41627 | 0.47555 | 0.65101 |
| H13 | 0.71389 | 0.01805 | 0.76454 | 0.44097 | 0.36532 | 0.49624 |

H11 giảm repetition nhưng mất accuracy; H12a/b tăng accuracy song abnormal scores xấu hơn; H13 giảm abnormal scores nhưng không cải thiện length-conflicting ranking và combined repetition inflation tăng. Không có shortlist nên không chạy thêm43/44 hoặc H14. Controls3 seeds trong giai đoạn này được tái dùng, không train lại. Actual token dropout.9922%/2.9878%; không phải gibberish detector.

Conflict là high-score essay ngắn hơn, kể cả near-identical (relative difference≤.01). Pair pool giữ length difference≤.10, normalized score gap≥.20, degree≤2. Ties tính incorrect. Bootstrap1000 paired essay resamples; edge weights chung vertex multiplicities, không giả định edges độc lập. H06 seed42 delta QWK vs H00 CI95%[.0241,.0711], NMSE[−.003366,−.001280], pair accuracy[−.0203,.0774] còn cắt0. H13 conflict delta vs H06 CI[−.0711,.0286]. Intervals conditional, không multiple-testing corrected.

Robustness vẫn chưa giải quyết: trên held-aside sample trước, H06 paragraph inflation81,9% vs H00 73,6% (mean3 seeds); gibberish mean normalized score.5206±.1602 vẫn biến động. Các tỷ lệ42% ở bảng là aggregate3 repetition families trên suite khác/seed42, không so trực tiếp81,9%. New held-aside recipes của H11–H13 lưu [held_aside_summary.csv](reports/han-robustness-v1/held_aside_summary.csv). All-UNK gibberish mất nội dung lexical; measured UNK mass≈1 không chứng minh lỗi attention đơn độc. Không có rejection thresholds đã calibrate.

## Cấu hình đang dùng trong application

| Set | HAN H06 training seed | Ridge |
|---|---:|---|
| 1 | 43 | E1c-tfidf-length |
| 2 | 43 | E1a-alpha-0.1 |
| 3 | 43 | E1c-tfidf-length |
| 4 | 43 | original-word-tfidf |
| 5 | 42 | E1c-tfidf-length |
| 6 | 43 | original-word-tfidf |
| 7 | 43 | original-word-tfidf |
| 8 | 43 | original-word-tfidf |

Selected-checkpoint macro validation: HAN QWK.744668/NMSE.016208; Ridge QWK.692192/NMSE.018279. Đây là portfolio chọn seed/checkpoint riêng theo từng set, **không phải** mean3 seeds .72090 và không phải final-test metrics. Split seed42 tách với training seed. Final-selection schema2 khóa metadata/manifest/checkpoint checksums; cache từng set/model, API vẫn giữ rubric ranges.

[Application config đầy đủ](configs/application-selected-v1.json) có source paths/hashes, seeds và metrics. Nhánh `improved-model` hiện có sẵn [bundle ứng dụng đã chọn](outputs/application/selected-v1): 8 HAN H06 `.pt`, 8 Ridge `.pkl`, 16 `run.json`, 8 `final-selection.json` và `application-models.json` (41 file, khoảng 39,4 MiB). Đây là chính các checkpoint có checksum trong config, giữ nguyên trọng số và kết quả ở bảng trên. HAN đã chuyển sang định dạng inference của ứng dụng và chứa cả embedding/vocabulary; Ridge chứa pipeline TF-IDF/scaler/regressor đã fit. Không cần dataset hoặc GloVe riêng để chạy demo sau khi cài môi trường. Checkpoint nguồn của các run thử nghiệm khác, raw data, GloVe gốc và full-text probes vẫn ở ngoài Git; cần khôi phục chúng để đóng gói lại hoặc tái lập huấn luyện.

## Tái lập và kiểm thử

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

Cần dữ liệu ASAP có checksum trên và artifacts/checkpoints local đúng source paths trước khi chạy các runners.8 split manifests đã được commit; không chia lại dữ liệu. Raw embedding được tải từ URL đã ghi bởi người chạy, không phải bằng git. Version environment thực đo ở requirements-verified.txt; constraints portable chính nằm trong pyproject.toml.

```sh
# Rebuild the original expanded probes locally if full-text files were omitted.
python scripts/research_improvements.py init --out reports/improvements-reproduction
python scripts/research_improvements.py ridge --out reports/improvements-reproduction
python scripts/research_improvements.py smoke --out reports/improvements-reproduction
python scripts/research_improvements.py han --out reports/improvements-reproduction
python scripts/research_improvements.py robustness --out reports/improvements-reproduction

# H00-H09: new output root; no training is triggered by reviewing configs.
python scripts/optimize_han.py init --out reports/han-reproduction
python scripts/optimize_han.py train --out reports/han-reproduction --experiments H00 H01 H02 H03
python scripts/prepare_han_glove.py --out reports/han-reproduction --file data/external/glove.6B.100d.txt --allow-extra-unk --url https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip
python scripts/optimize_han.py train --out reports/han-reproduction --experiments H04 H05 H06 H07 H08 H09
python scripts/optimize_han.py train --out reports/han-reproduction --experiments H00 H06 --seeds 43 44

# H11-H13 reuse reports/han-optimization-v1 local controls/matrices/order files.
python scripts/run_han_robustness.py init --out reports/robustness-reproduction
python scripts/run_han_robustness.py train --out reports/robustness-reproduction --experiments H11 H12a H12b H13
python scripts/run_han_robustness.py references --out reports/robustness-reproduction
python scripts/report_han_robustness.py screen --out reports/robustness-reproduction
python scripts/report_han_robustness.py final --out reports/robustness-reproduction

# Application packaging requires selected source checkpoints from configs/application-selected-v1.json.
python scripts/prepare_application.py --output-root outputs/application/selected-v2 --ridge-policy accuracy
python -m essay_scoring.demo --runs-root outputs/application/selected-v2 --port 8000
```

Mọi output mới phải dùng path chưa tồn tại. Commands trên không mở final test. Historical train_all_sets.py có test-evaluation stage và **không thuộc commands development khuyến nghị này**. Runners cần original local control runs để reproduce guards/hash checks; các path excluded không được giả làm đã có trong Git.

## Phạm vi commit và kiểm chứng

Mã nguồn src/, scripts/, tests/, UI8-set integration, README và report.md; manifests/summary8 sets; configs canonical+per-run, validation predictions và bảng metrics số. Bổ sung duy nhất bundle checkpoint đã chọn ở `outputs/application/selected-v1`; `.gitignore` chỉ mở thư mục này và `.gitattributes` giữ model dưới dạng binary. Không commit ZIP/tar, raw TSV, GloVe gốc, các checkpoint thử nghiệm khác, full-text robustness inputs, vocabularies rời, draft reports hoặc logs tạm. File XLSX đã sửa trước đó không thuộc thay đổi này. Metadata provenance/history phản ánh thời điểm chạy, không đồng nghĩa mọi source SHA vẫn khớp sau các cải tiến application/portability.

Không phát hành model ra production ngoài local app, không huấn luyện thêm hay chạy final-test để chuẩn bị commit. Kiểm chứng source ban đầu ở [publishing-verification.json](reports/publishing-verification.json); kiểm chứng checkpoint bổ sung ở [checkpoint-publishing.json](reports/application-selected-v1/checkpoint-publishing.json). Kiểm thử bundle dùng các bài viết ví dụ trong repo để kiểm tra đủ 16 lựa chọn HTTP khớp predictor trực tiếp, không cần raw dataset.
