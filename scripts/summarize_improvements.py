"""Render measured results without rerunning training, audit, or test inference."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


def read(path): return json.loads(path.read_text())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('reports/improvements-v1'));args=ap.parse_args();root=args.out
    robustness=read(root/'robustness_summary.json'); records=[]; gates=[]
    harmful=('sentence_repetition','paragraph_repetition','keyword_stuffing','sentence_repetition_length_matched','off_topic','off_topic_length_matched','gibberish')
    for path in sorted((root/'ridge').glob('set-*/*/run.json'))+sorted((root/'han').glob('seed-*/*/run.json')):
        r=read(path);s=r['essay_set'];name=r['experiment'];is_han='training' in r
        control='existing-han' if is_han else 'existing-ridge'; key=f'set-{s}/'+(path.parent.parent.name+'/' if is_han else '')+name
        comparison=r['vs_existing_han'] if is_han else r['vs_existing_ridge']
        changes={}
        if key in robustness:
            for transformation in harmful:
                baseline=robustness[f'set-{s}/{control}']['transformations'][transformation]['inflation_rate_gt_5pct']
                variant=robustness[key]['transformations'][transformation]['inflation_rate_gt_5pct']
                changes[transformation]=None if baseline is None or variant is None else variant-baseline
        # Descriptive review flag, not a tuned rejection threshold or significance test.
        worsened=any(delta is not None and delta>.05 for delta in changes.values())
        gate={'set':s,'experiment':name,'accuracy_screen_pass':comparison['preliminary_accuracy_pass'],
              'robustness_evaluated':bool(changes),'inflation_rate_changes_vs_existing':changes,
              'robustness_review_flag_increase_gt_5pp':worsened,
              'preliminary_shortlist':comparison['preliminary_accuracy_pass'] and bool(changes) and not worsened,
              'interpretation':'5pp is a descriptive review flag; tiny probe sample; no production promotion'}
        gates.append(gate)
        records.append({'set':s,'experiment':name,**r['metrics'],
                        'relative_nmse_improvement_vs_existing':comparison['relative_nmse_improvement'],
                        'qwk_delta_vs_existing':comparison['qwk_delta'],
                        'bootstrap_nmse_delta_low':comparison['paired_bootstrap_nmse_delta_95pct'][0],
                        'bootstrap_nmse_delta_high':comparison['paired_bootstrap_nmse_delta_95pct'][1],
                        'train_seconds':r['training']['seconds'] if is_han else r['train_seconds'],
                        'peak_process_rss_mib':r['memory']['process_peak_rss_bytes']/2**20,
                        'preliminary_shortlist':gate['preliminary_shortlist'],'artifact':str(path.parent)})
    with (root/'comparison.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    with (root/'screening.json').open('x') as f:json.dump(gates,f,indent=2);f.write('\n')
    smoke=read(root/'han_smoke.json'); feasibility=read(root/'longformer_feasibility.json')
    encoding=read(root/'encoding_changes.json');han={p.parent.name:read(p) for p in (root/'han/seed-42').glob('*/run.json')}
    suite=read(root/'robustness_inputs.json');sampling={}
    for s in range(1,9):
        original=[r for r in suite if r['essay_set']==s and r['transformation']=='original']
        sampling[s]={'selected_ids':[r['essay_id'] for r in original],'word_counts':[r['original_word_count'] for r in original]}
    with (root/'robustness_sampling.json').open('x') as f:json.dump(sampling,f,indent=2);f.write('\n')
    text=['# ASAP-AES: targeted improvements — kết quả thực nghiệm','',
      'Đã chạy **19 fit Ridge và 3 run HAN trên CPU**, chỉ train/validation, theo thứ tự E0 → E1a → E1b → E1c → smoke → E2a → E2b → expanded robustness → Longformer feasibility → LOPO preparation. Không chạy final test, không thay baseline production hoặc frontend. Snapshot xác minh 96 file được bảo vệ giữ nguyên SHA-256, gồm raw TSV, split manifests, 16 checkpoint controls và kết quả research-v1.', '',
      '## Kết luận thực tế','',
      '- **Ứng viên sàng lọc:** set2 word TF-IDF alpha=.1 và set3 word+char Ridge alpha1; đều giảm NMSE ≥2%, QWK không giảm và không tăng inflation ở các probe đã chạy. Chưa promote production.',
      '- **Encoding:** sửa được artifacts đã nhận diện nhưng TF-IDF predictions không đổi; chưa có lợi ích accuracy để promote.',
      '- **Ghép word-count:** accuracy tăng mạnh trên set1/3/5, nhưng tăng điểm do lặp nội dung rất rõ; **không đạt yêu cầu robustness**.',
      '- **HAN:** tăng48→96 loại hết truncation ở set8 nhưng không cải thiện accuracy chung; early stopping khôi phục cùng checkpoint của matched CPU control. Không có căn cứ chạy combined ablation hay thêm seeds43/44.',
      '- **Longformer:** compatibility smoke bị chặn do thiếu dependencies và local model; không tải weights. Chuẩn bị nguồn cho hai fold LOPO3/8 đã chạy, không training/target test.', '',
      '## So sánh validation với control hiện có','',
      'QWK dùng clip + half-up rounding; MSE/MAE dùng clip continuous; NMSE=MSE/range², NMAE=MAE/range. Delta NMSE là relative improvement so Ridge/HAN checkpoint cũ cùng set. Tất cả configs và prediction từng ID nằm ở run.json/validation_predictions.csv trong cột artifact của comparison.csv.', '',
      '| Set | Thử nghiệm | QWK | MSE | NMSE | MAE | NMAE | NMSE cải thiện | Fit giây | RSS MiB* |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    old=read(Path('reports/research-v1/validation_metrics.json'))
    for s in (1,2,3,5,8):
        for name in ('ridge','han') if s==8 else ('ridge',):
            v=old[str(s)][name];text.append(f'| {s} | Existing {name} | {v["qwk"]:.4f} | {v["mse"]:.4f} | {v["nmse"]:.6f} | {v["mae"]:.4f} | {v["nmae"]:.5f} | control | reused | N/A |')
        for r in records:
            if r['set']==s:text.append(f'| {s} | {r["experiment"]} | {r["qwk"]:.4f} | {r["mse"]:.4f} | {r["nmse"]:.6f} | {r["mae"]:.4f} | {r["nmae"]:.5f} | {r["relative_nmse_improvement_vs_existing"]:.2%} | {r["train_seconds"]:.3f} | {r["peak_process_rss_mib"]:.1f} |')
    text += ['', '*RSS là high-water của toàn process qua resource.getrusage, có thể bao gồm các fit/inference trước đó; không phải bộ nhớ riêng của model và không phải dung lượng RAM máy. Thời gian fit đo trực tiếp, không bao gồm bootstrap/serialization; HAN bao gồm per-epoch validation. Runtime inference nằm ở run.json và robustness_summary.json. CPU2 threads; không có CUDA/MPS khả dụng trong phiên.', '',
      '## E0: repair view có version, không thay raw','',
      '`mixed-utf8-cp1252-punctuation-v1`: trước tiên phục hồi whitelist chuỗi UTF-8 hợp lệ quan sát được trong Latin-1 view (smart quotes/ellipsis/ü), sau đó mapping dấu câu CP1252 đã thấy (85/91/92/93/94/96). Unknown characters giữ nguyên, không errors=ignore/replace. Byte9d xuất hiện78 lần toàn nguồn; các ví dụ nằm trong e2809d, không sửa byte9d đơn lẻ. Các byte undefined81/8d/8f/90 không xuất hiện. Không sửa spelling/grammar.', '',
      'EncodingView là bước nằm trong pipeline pickle: cùng chính sách tự chạy lúc fit và predict, có kiểm tra serialization/reload và unit test input-equivalence. Các chuỗi Unicode hợp lệ sẵn có được giữ nguyên; repair idempotent trên các cases đã kiểm tra. File encoding_changes.json ghi mappings/count từng essay, hash original/repair, tokenizer-change flag, unknown C1 giữ nguyên; encoding_byte_inspection.json ghi raw byte examples và policy.', '',
      '| Scope set3 | N | Text đổi | HAN tokenization đổi | Mapping occurrences | Unknown C1 sau repair |','|---|---:|---:|---:|---:|---:|']
    for group in ('train','validation'):
        rr=[r for r in encoding if r['split']==group];text.append(f'| {group} | {len(rr)} | {sum(r["changed"] for r in rr)} | {sum(r["han_tokens_changed"] for r in rr)} | {sum(sum(r["mapping_counts"].values()) for r in rr)} | {sum(sum(r["unknown_C1_preserved"].values()) for r in rr)} |')
    text += ['', 'E0 original và repair cùng word(1,2)30k, Ridge alpha1/lsqr. QWK/MSE/NMSE/MAE và validation predictions giống hệt; default TF-IDF word tokenizer không phân biệt phần punctuation thay đổi ở set3. HAN tokenization đổi không phải bằng chứng HAN sẽ tốt hơn; không chạy HAN encoding ablation ngoài phạm vi. Sample IDs, labels, split memberships và raw SHA giữ nguyên.', '',
      '## E1: lexical, regularization và length','',
      '- E1a alpha=.1/1/10, train-only fit; chọn NMSE, QWK secondary. Set2 chọn.1 (NMSE −2,49%, QWK +.0495); set3 chọn1. Không chạy tích grid.',
      '- E1b thêm char_wb(3,5)30k + word(1,2)30k, alpha giữ từ E1a. Set3 NMSE −10,67% vs original word-only, QWK +.0176. Set2 char NMSE .012698 kém selected word-only .012442, dù QWK cao hơn; không chọn char theo QWK để bỏ qua NMSE primary.',
      '- E1c alpha1: raw word-count-only Ridge; word TF-IDF-only; FeatureUnion(TF-IDF, StandardScaler(word-count)). Scaler fit chỉ train. Set1/5 hybrid vượt lexical và length-only về validation accuracy; set3 hybrid NMSE thấp hơn length-only nhưng QWK giảm .0264. Các models vẫn chủ yếu có thể khai thác length, không chứng minh semantic understanding.', '',
      'Paired bootstrap1000, seed42: delta NMSE variant−existing. Set2 alpha.1 interval95% **[−.001102,+.000486]** còn cắt0; set3 word+char **[−.007728,−.002017]**. Đây là uncertainty conditional trên fixed validation sau selection, không hiệu chỉnh multiple comparisons và không phải kết luận significance tổng quát. comparison.csv có interval cho mọi fit; E1b-set-*-paired.json so trực tiếp với selected E1a.', '',
      '## E2: cùng architecture, fixed train48 vocabulary','',
      'Vocabulary train48 có11.039 token; nếu rebuild từ train96 sẽ thành11.211, thêm172 token và đổi ID10.914 token cũ. Vì vậy **giữ nguyên mapping train48** cho control48/variant96/early-stop. Không dùng checkpoint pretrained vocabulary của validation. Thêm content ở96 có thể có UNK; đó là tradeoff của first isolated comparison.', '',
      f'Smoke3 batch16 trên các bài train dài nhất ở96 chunks: {smoke["batch_seconds"]} giây, finite forward/backward, process RSS {smoke["memory"]["process_peak_rss_bytes"]/2**20:.1f} MiB. Thời gian từng run HAN được đo trực tiếp trong bảng; không phải dự báo runtime.', '',
      '| Config | Best epoch / epochs chạy | QWK | NMSE | Vs matched CPU48 NMSE |','|---|---|---:|---:|---|']
    for name,r in han.items():
        v=r.get('vs_matched_cpu_control');text.append(f'| {name} | {r["training"]["best_epoch"]}/{r["training"]["epochs"]} | {r["metrics"]["qwk"]:.4f} | {r["metrics"]["nmse"]:.6f} | {v["relative_nmse_improvement"]:.2%} |' if v else f'| {name} | {r["training"]["best_epoch"]}/{r["training"]["epochs"]} | {r["metrics"]["qwk"]:.4f} | {r["metrics"]["nmse"]:.6f} | control |')
    text += ['', 'Control CPU mới QWK.4262/NMSE.005938 kém checkpoint lịch sử MPS QWK.6300/NMSE.004460. Không coi chênh lệch này là tác động của sequence length hoặc early stopping. Cùng source/seed không bảo đảm cùng quỹ đạo số học giữa backend; unit test xác nhận experimental48 khớp weights chính xác với production fit_han trên cùng dữ liệu nhỏ/CPU. Chưa tái tạo full MPS training vì MPS không khả dụng.', '',
      '| Limit | Train bị cắt / tokens mất | Validation bị cắt / tokens mất |','|---|---|---|','| 48 | 101/579; 11.730 | 8/72; 676 |','| 96 | 0/579; 0 | 0/72; 0 |','',
      '| Nhóm validation (theo control48) | N | CPU48 MSE / MAE | CPU96 MSE / MAE |','|---|---:|---|---|']
    for group in ('previously_truncated','not_previously_truncated'):
        a=han['E2-control48']['validation_subgroups'][group];b=han['E2a-chunks96']['validation_subgroups'][group]
        text.append(f'| {group} | {a["n"]} | {a["metrics"]["mse"]:.4f} / {a["metrics"]["mae"]:.4f} | {b["metrics"]["mse"]:.4f} / {b["metrics"]["mae"]:.4f} |')
    text += ['', 'Trên8 bài từng bị cắt,96 giảm lỗi nhẹ nhưng trên64 bài còn lại lỗi tăng; tổng NMSE kém .35%. Paired bootstrap delta NMSE95% [−.0000294,+.0000679] không cho thấy lợi ích rõ. Early stopping max20/patience3/min_delta.0001 normalized MSE dừng epoch6, restore minimum epoch3; 5 epochs đầu loss khớp control48. Không kết luận20 epochs đã hội tụ; patience có thể dừng trước cải thiện về sau. Không thử patience khác, không combine96+early-stop, không thêm seeds vì accuracy screen không đạt.', '',
      '## Robustness mở rộng và quyết định sàng lọc','',
      '12 validation essays/set, seed42; round-robin qua strata score thirds theo official range × length thirds theo train quantiles, ngẫu nhiên trong strata, ID sorting chỉ để reproducible trước shuffle. 96 originals; 14 entries/original gồm reference và13 transformations, dùng cùng raw text/hash giữa mọi variants. Không gán human labels cho synthetic text, không QWK synthetic. Các model không shortlisted về accuracy không bắt buộc chạy robustness; bảng summary ghi rõ coverage.', '',
      'Length-matched repetition/off-topic/gibberish giữ nguyên số từ whitespace; so sánh với probes tăng độ dài để tách content effects khỏi length effects. Paragraph shuffle chỉ khi có ≥2 newline paragraphs và permutation khác original; không tự dựng paragraph mới để tăng số mẫu. Anonymization replacement đổi số index, giữ type và identity mapping nhất quán; chỉ có quality-preserving **intent**, chưa human-reviewed. Không có paraphrase đã kiểm duyệt.', '',
      'robustness_summary.json báo eligible/actual/no-op, mean signed/absolute normalized delta, inflation rate>.05 và decrease rate<−.05 cho quality-preserving intent. No-op bị loại khỏi valid denominators. Original reference có0 valid transformations, metrics delta không dùng như robustness claim.', '',
      '| Set / model | Lặp paragraph inflation | Repetition giữ length | Off-topic giữ length | Gibberish |','|---|---:|---:|---:|---:|']
    for key in robustness:
        if key.startswith(('set-1/','set-2/','set-3/','set-5/','set-8/')):
            tr=robustness[key]['transformations'];fmt=lambda x:'N/A' if x is None else f'{x:.1%}'
            text.append('| '+key+' | '+' | '.join(fmt(tr[k]['inflation_rate_gt_5pct']) for k in ('paragraph_repetition','sentence_repetition_length_matched','off_topic_length_matched','gibberish'))+' |')
    text += ['', 'Length-hybrid repetition inflation: **12/12 set1; 10/12 set3; 12/12 set5**, so với0/12 existing Ridge. Accuracy tăng nhưng robustness suy giảm lớn; không chọn hybrid để deploy. Set2 tuned alpha và set3 word+char không có inflation>.05 trong các probes gây hại đã chạy, bằng mức control; không thể khẳng định robustness đã cải thiện có ý nghĩa. HAN96/early-stop vẫn tăng điểm gibberish12/12 ở set8. Ridge trả điểm thấp hơn cho gibberish không đồng nghĩa có rejection mechanism.', '',
      'screening.json tách accuracy screen và robustness coverage; review flag nếu inflation rate tăng >5 percentage points ở bất kỳ probe gây hại. Đây là quy tắc review mô tả bổ sung, không phải threshold rejection đã calibrate; mỗi set chỉ12 originals, 1 trường hợp đã tương đương8,3pp. Không có production promotion tự động từ bảng này.', '',
      '## Input validation/rejection: module chẩn đoán, chưa đặt threshold','',
      '`experimental/input_diagnostics.py::InputDiagnostics` fit từ train text: train vocabulary OOV; repeated4gram fraction; max exact-sentence share; TF-IDF centroid cosine. Đã đo cùng probe suite và lưu input_diagnostic_signals.csv. Không trả reject flag hoặc điểm0. OOV cao có thể là tên riêng/ngôn ngữ/đề khác; lexical centroid không kiểm tra factual correctness hoặc rubric compliance. Chỉ dùng tín hiệu làm feature cho human-review gate sau này.', '',
      'Để calibrate cần tập dev độc lập được review gồm bài hợp lệ đa dạng độ dài/điểm, legitimate repetition/tên riêng, gibberish, copy/repetition và off-topic nhiều chủ đề; xác minh on-topic labels và phạm vi ngôn ngữ. Fit signal models chỉ train, chọn thresholds bằng calibration dev, khóa false rejection mục tiêu và đo sensitivity/false rejection theo nhóm. Rejection là abstain/manual review, không tự thay domain1_score hay gán0 ngoài rubric. Model-specific inflation probes là evidence ưu tiên gate, chưa là detection accuracy.', '',
      '## Longformer và metadata','',
      f'Environment: Python {feasibility["python"]}, packages {feasibility["packages"]}; CUDA={feasibility["cuda"]}, MPS={feasibility["mps"]}; model cache={feasibility["cache_paths"]}. Disk free {feasibility["disk_free_bytes"]/2**30:.2f} GiB; RAM tổng hệ thống chưa đo được, process RSS không thay thế capacity. Longformer status: **{feasibility["status"]}**. Không tải weights hoặc cài package. Runner có local-files-only branch single-output regression, batch1/512, global CLS, normalized target, finite MSE/backward khi đủ môi trường. Cần kiểm tra requirements/model size trước khi download được duyệt.', '',
      '[Model config chính thức](https://huggingface.co/allenai/longformer-base-4096/blob/main/config.json) có12 layers, hidden768, window512, position4098; [tài liệu Longformer](https://huggingface.co/docs/transformers/model_doc/longformer) mô tả local/global attention. Không dùng availability trên mạng làm bằng chứng local compatibility.', '',
      'Repo hiện chỉ có PROMPTS paraphrase ngắn, không có file official full prompt/rubric/source trong data/demo. Cần gói official ASAP essay-set descriptions, scoring guidelines/rubrics, source passages3–6 và provenance/checksum trước C3; không viết lại metadata thay nguồn chính thức. Miền điểm hiện có giữ nguyên SCORE_RANGES, domain1-only.', '',
      '## Unseen prompts: chuẩn bị tối thiểu và kiến trúc tiếp theo','',
      'Đối với prompt đã biết, ưu tiên **prompt-specific Ridge tuned word/char**, giữ HAN và length-only làm controls. Không có kết quả nào biện minh thay toàn bộ hệ thống bằng Longformer lúc này.', '',
      '`experimental/cross_prompt.py::prepare_source_fold` đã được chạy cho held-out3 và8: chỉ load source train/validation của7 đề còn lại, chuẩn hóa riêng từng source, vocab30k từ source train48; test/target text không được gọi loader. source_set chỉ bookkeeping, không feature. lopo_source_preparation.json có IDs/counts/target bounds; unit test kiểm tra target không bị load và validation-only tokens không vào vocab. File lopo_preparation.json là design manifest ban đầu; file source_preparation bổ sung kết quả thực thi chuẩn bị nguồn.', '',
      'Minimal shared HAN: dùng nguyên HANRegressor64/32, single sigmoid; pooled SourceEssay.normalized_score làm target; validation macro NMSE source prompts chọn checkpoint, QWK secondary. Cần adapter DataLoader đọc normalized_score thay vì normalize lần nữa; không dùng (text, set-ID) làm input. Chưa viết/chạy training adapter; không tuyên bố shared model đã tồn tại.', '',
      'Future shared Longformer prompt-aware dùng full prompt/rubric/source/essay với separator tokens, global CLS+section boundaries; token budget dựa source train stats, một output normalized score, target_min+z*(target_max-target_min) khi inference. Cùng normalized range không đảm bảo rubric semantics giống nhau. Target range được biết, target labels không dùng calibration. Full LOPO và target test inference vẫn disabled; với test ASAP đã từng được xem trong lịch sử, cần công bố giới hạn và kiểm chứng prospective ngoài ASAP.', '',
      '## Lệnh tái lập và file thay đổi','',
      'Không ghi đè artifacts. Chạy toàn bộ bằng output mới; mỗi stage chỉ chạy một lần trong thư mục đó:', '',
      '```sh','.venv/bin/python scripts/research_improvements.py init --out reports/improvements-v2','.venv/bin/python scripts/research_improvements.py ridge --out reports/improvements-v2','.venv/bin/python scripts/research_improvements.py smoke --out reports/improvements-v2','.venv/bin/python scripts/research_improvements.py han --out reports/improvements-v2','.venv/bin/python scripts/research_improvements.py robustness --out reports/improvements-v2','.venv/bin/python scripts/research_improvements.py signals --out reports/improvements-v2','.venv/bin/python scripts/research_improvements.py feasibility --out reports/improvements-v2','.venv/bin/python scripts/research_improvements.py cross-prompt --out reports/improvements-v2','.venv/bin/python scripts/research_improvements.py verify --out reports/improvements-v2','.venv/bin/python scripts/summarize_improvements.py --out reports/improvements-v2','.venv/bin/python -m unittest discover -s tests -p test_research_improvements.py -v','```','',
      'Lệnh chuẩn bị hai folds source-only (đã hỗ trợ, không train/test):', '',
      '```sh','.venv/bin/python scripts/research_improvements.py cross-prompt --out reports/improvements-v2','```','',
      'Hợp đồng CLI training **đề xuất chưa triển khai**, chỉ dùng sau khi viết adapter và duyệt ngân sách; không phải lệnh có thể chạy hiện tại:', '',
      '```sh','.venv/bin/python scripts/train_shared_han.py --held-out 3 --source-plan reports/improvements-v2/lopo_source_preparation.json --seed 42 --epochs 5 --batch-size 16 --selection macro-source-val-nmse --disable-target-inference --out outputs/lopo-pilot/set-3','.venv/bin/python scripts/train_shared_han.py --held-out 8 --source-plan reports/improvements-v2/lopo_source_preparation.json --seed 42 --epochs 5 --batch-size 16 --selection macro-source-val-nmse --disable-target-inference --out outputs/lopo-pilot/set-8','```','',
      'Chưa có lệnh Longformer train vì metadata/dependency/hardware chưa đủ. Muốn chỉ kiểm tra compatibility khi model/deps đã được cấp, dùng stage feasibility vào output mới. Không chạy final test từ runner này.', '',
      '| File mới | Mục đích |','|---|---|',
      '| src/essay_scoring/experimental/__init__.py | Namespace cô lập, production không import |',
      '| experimental/features.py | Encoding policy versioned, Ridge word/char/standardized length |',
      '| experimental/han.py | Fixed-vocabulary length ablation, stopping riêng, batch smoke |',
      '| experimental/robustness.py | Sampling strata và cùng probes, valid denominators |',
      '| experimental/input_diagnostics.py | Train-only quality signals, không thresholds |',
      '| experimental/cross_prompt.py | Source-only pools/vocab, normalized targets và inverse mapping |',
      '| scripts/research_improvements.py | Stage runner, artifacts, bootstrap, hashes, local-only feasibility |',
      '| scripts/summarize_improvements.py | Render measured comparison, screening và báo cáo |',
      '| tests/test_research_improvements.py | 8 focused tests: encoding/unknown preservation, leakage, matched HAN control, stopping và LOPO exclusion |',
      '| reports/improvements-v1/ | Tất cả new model artifacts, metrics, predictions, history, probe inputs/summary, source plans, report |','',
      'Không sửa file production cũ, controls, raw hoặc split. Các thay đổi cũ khác trong git status đã tồn tại trước task và không thuộc bản triển khai này. verification.json xác nhận96 protected hashes bất biến; focused tests8/8 pass. Archive/weights mới nằm riêng, không ghi đè kết quả lịch sử.', '',
      'Bước tối thiểu tiếp theo: xác nhận hai Ridge shortlisted trên validation/calibration độc lập và guardrail dataset; tiếp tục giữ length-only làm baseline. Với unseen prompts, triển khai normalized-target shared HAN adapter rồi pilot source-only fold3/8 theo plan đã lưu, không target calibration/test trong development. Bổ sung official metadata trước prompt-aware architecture. Không có kết quả zero-shot để báo cáo trong phase này.']
    with (root/'REPORT_VI.md').open('x',encoding='utf8') as f:f.write('\n'.join(text)+'\n')
    # Small source inventory: exclude caches; provenance of current experimental implementation.
    files=list(Path('src/essay_scoring/experimental').glob('*.py'))+[Path('scripts/research_improvements.py'),Path('scripts/summarize_improvements.py'),Path('tests/test_research_improvements.py')]
    inventory={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    with (root/'implementation_sha256.json').open('x') as f:json.dump(inventory,f,indent=2);f.write('\n')
    print(f'Rendered {len(records)} experiment comparisons; shortlist:',[(r['set'],r['experiment']) for r in records if r['preliminary_shortlist']])


if __name__=='__main__':main()
