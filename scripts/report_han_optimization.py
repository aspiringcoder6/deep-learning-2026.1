"""Final Vietnamese report and preservation checks, generated from saved artifacts only."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from essay_scoring.data import SCORE_RANGES
from optimize_han import csv_out,dump,split_for,metrics,corr,protected


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=Path('reports/han-optimization-v1'));args=ap.parse_args();root=args.out
    results=[json.loads(p.read_text()) for p in sorted((root/'results').glob('*.json'))]
    macro=list(csv.DictReader((root/'macro_metrics.csv').open()));screen=json.loads((root/'preliminary_screening.json').read_text())
    stable=json.loads((root/'seed_stability.json').read_text());download=json.loads((root/'glove_download.json').read_text())
    coverage=list(csv.DictReader((root/'embedding_coverage.csv').open()));baseline_preds=list(csv.DictReader(Path('reports/research-v1/validation_predictions.csv').open()))
    val_pairs=json.loads((root/'validation_pairs.json').read_text());training_pairs=json.loads((root/'training_pairs.json').read_text())
    refs=[]
    for s,bounds in SCORE_RANGES.items():
        val=split_for(s)['validation'];by_id={int(r['essay_id']):r for r in baseline_preds if int(r['essay_set'])==s}
        for name in ('word_count','ridge','han'):
            p=[float(by_id[e.essay_id][name]) for e in val];y=[e.score for e in val];pairs=val_pairs[str(s)]['pairs']
            refs.append({'model':name if name!='han' else 'historical_HAN','essay_set':s,**metrics(y,p,bounds),
                         'pairwise_accuracy':sum(p[r['high_index']]>p[r['low_index']]+1e-8 for r in pairs)/len(pairs),
                         'pair_count':len(pairs),'prediction_length_correlation':corr([len(e.text.split()) for e in val],p)})
        if s in (2,3):
            exp='E1a-alpha-0.1' if s==2 else 'E1b-word-char';rows=list(csv.DictReader(Path(f'reports/improvements-v1/ridge/set-{s}/{exp}/validation_predictions.csv').open()))
            pp={int(r['essay_id']):float(r['prediction']) for r in rows};p=[pp[e.essay_id] for e in val]
            refs.append({'model':'improved_Ridge','essay_set':s,**metrics([e.score for e in val],p,bounds),
                         'pairwise_accuracy':sum(p[r['high_index']]>p[r['low_index']]+1e-8 for r in pairs)/len(pairs),
                         'pair_count':len(pairs),'prediction_length_correlation':corr([len(e.text.split()) for e in val],p)})
    reference_path=root/'reference_baselines.csv'
    if reference_path.exists():
        saved=list(csv.DictReader(reference_path.open()))
        assert len(saved)==len(refs)
        for old,new in zip(saved,refs):
            assert old['model']==new['model'] and int(old['essay_set'])==new['essay_set']
            for key in ('qwk','mse','nmse','mae','nmae','pairwise_accuracy'):
                assert abs(float(old[key])-new[key])<1e-12
    else:
        csv_out(reference_path,refs)
    preserved=json.loads((root/'protected_before.json').read_text());after=protected()
    changed=[p for p,h in preserved.items() if after.get(p)!=h];assert not changed,changed
    checks=[]
    for r in results:
        path=root/'validation_predictions'/f'{r["key"]}.csv';rows=list(csv.DictReader(path.open()))
        m=metrics([int(v['actual']) for v in rows],[float(v['prediction']) for v in rows],SCORE_RANGES[r['essay_set']])
        for key in ('qwk','mse','nmse','mae','nmae'):assert abs(m[key]-r['metrics'][key])<1e-12
        manifest=json.loads(Path(f'data/splits/set-{r["essay_set"]}-v1.json').read_text())
        assert [int(v['essay_id']) for v in rows]==manifest['splits']['validation']
        orders=json.loads((root/'batch_orders'/f'H00-set-{r["essay_set"]}-seed-{r["seed"]}.json').read_text())
        assert all(sorted(o)==list(range(len(manifest['splits']['train']))) for o in orders)
        assert r['training']['optimizer_updates']==5*((len(manifest['splits']['train'])+15)//16)
        checks.append(r['key'])
    old=torch.load('reports/improvements-v1/han/seed-42/E2-control48/model.pt',weights_only=True)
    current=torch.load(root/'checkpoints/H00-set-8-seed-42.pt',weights_only=True)
    assert old['vocabulary']==current['vocabulary']
    exact_set8=all(torch.equal(old['weights'][k],current['weights'][k]) for k in old['weights'])
    assert exact_set8
    # Frozen and fine-tuned embeddings have exactly the same starting matrices/body.
    for s in range(1,9):
        a=next(r for r in results if r['experiment']=='H05' and r['essay_set']==s and r['seed']==42)
        b=next(r for r in results if r['experiment']=='H06' and r['essay_set']==s and r['seed']==42)
        assert a['training']['initial_embedding_sha256']==b['training']['initial_embedding_sha256']
        assert a['training']['initial_backbone_sha256']==b['training']['initial_backbone_sha256']
    source_files=[Path('src/essay_scoring/experimental/semantic_han.py')]+[Path('scripts')/n for n in ('optimize_han.py','prepare_han_glove.py','summarize_han_optimization.py','validate_han_finalists.py','report_han_optimization.py','archive_han_pilot.py')]+[Path('tests/test_semantic_han.py')]
    source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    provenance={'dataset_sha256':preserved['data/raw/training_set_rel3.tsv'],'protected_files_checked':len(preserved),'changed_protected_files':changed,
       'experiment_records_verified':len(checks),'H00_set8_exact_weights_equal_previous_CPU_control':exact_set8,'H05_H06_initialization_identical_all_sets':True,
       'glove':download,'environment':json.loads((root/'environment.json').read_text()),'test_inference':False,'production_promoted':False,
       'source_sha256':source_hashes,'checkpoint_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'checkpoints').glob('*.pt')}}
    dump(root/'provenance.json',provenance)
    pilots=json.loads((root/'pilot_runs.json').read_text())
    lines=['# HAN optimization: báo cáo kết quả thực nghiệm','',
      f'Đã hoàn tất **{len(results)} run chính + {len(pilots)} run pilot được lưu nguyên** trên train/validation của8 set. Không chạy test, cross-prompt, shared HAN, LOPO, Longformer/BERT hoặc sửa frontend/production. {len(preserved)} protected files giữ nguyên checksum; dataset, splits, labels và checkpoints lịch sử không đổi.', '',
      '## Pipeline và tính đối chứng','',
      'H00 giữ Random64, BiGRU32 mỗi chiều ở word/sentence, attention, dropout.2, 48 chunks×64 tokens, AdamW lr.001/weight_decay.01, normalized MSE, batch16,5 epochs, seed42. Vocabulary mỗi set chỉ fit train; manifest giữ nguyên. Chọn checkpoint bằng validation NMSE nhỏ nhất; QWK clip/half-up, MSE/MAE continuous clip, NMSE=MSE/range², NMAE=MAE/range.', '',
      'H00 custom model khớp initialization và weights sau train với production trong unit test; H00 set8 toàn bộ weights khớp **chính xác** control CPU của improvements-v1. Đã ghi initial backbone/embedding hash, batch permutation từng epoch, optimizer-update count, supervised exposures và best epoch. H01–H09 replay batch orders của H00 cùng set/seed; shared components giữ cùng khởi tạo trong các branches cùng dimension. Dropout RNG streams không bị cưỡng ép giống nhau sau các auxiliary/architecture changes; không diễn giải một seed như causal proof.', '',
      'Historical MPS checkpoints chỉ là reference: cùng seed/config không chứng minh trạng thái khởi tạo/order/backends thật sự giống nhau, và lịch sử không có initial-state/order trace để xác định nguyên nhân. Không quy toàn bộ discrepancy cho CPU/MPS. Môi trường mới CPU2 threads, không có accelerator khả dụng.', '',
      '## Macro validation — seed42','',
      '| ID | QWK | NMSE | MAE | Pair accuracy | Repetition inflation | Gibberish normalized score | Train tổng giây |','|---|---:|---:|---:|---:|---:|---:|---:|']
    screen_macros=[r for r in macro if r['seed']=='42']
    for r in screen_macros:
        lines.append(f'| {r["experiment_id"]} | {float(r["qwk"]):.4f} | {float(r["nmse"]):.6f} | {float(r["mae"]):.4f} | {float(r["pairwise_accuracy"]):.3f} | {float(r["repetition_inflation_rate"]):.1%} | {float(r["gibberish_mean_normalized_score"]):.3f} | {float(r["train_seconds_total"]):.1f} |')
    lines += ['', 'Macro là trung bình không trọng số theo8 đề. MSE/MAE gốc khác rubric range; ưu tiên NMSE/NMAE khi so giữa đề. comparison.csv có đủ per-run QWK/MSE/NMSE/MAE/NMAE, pair accuracy, length/residual correlations, inflation, gibberish score, params, runtime, latency, size và checkpoint path.', '',
      '## Per-set QWK và regressions','',
      '| Set | '+ ' | '.join(r['experiment_id'] for r in screen_macros)+' |','|---|'+'---:|'*len(screen_macros)]
    for s in range(1,9):
        lines.append('| '+str(s)+' | '+' | '.join(f'{next(v for v in results if v["experiment"]==r["experiment_id"] and v["essay_set"]==s and v["seed"]==42)["metrics"]["qwk"]:.4f}' for r in screen_macros)+' |')
    lines += ['', '| Variant | Set có QWK giảm so H00 seed42 | Set có NMSE tăng |','|---|---|---|']
    for r in screen_macros:
        e=r['experiment_id']
        if e=='H00':continue
        regs=[];mse_regs=[]
        for s in range(1,9):
            a=next(v for v in results if v['experiment']=='H00' and v['essay_set']==s and v['seed']==42)
            b=next(v for v in results if v['experiment']==e and v['essay_set']==s and v['seed']==42)
            if b['metrics']['qwk']<a['metrics']['qwk']:regs.append(f'{s} ({b["metrics"]["qwk"]-a["metrics"]["qwk"]:+.3f})')
            if b['metrics']['nmse']>a['metrics']['nmse']:mse_regs.append(str(s))
        lines.append(f'| {e} | {", ".join(regs) or "không"} | {", ".join(mse_regs) or "không"} |')
    lines += ['', '## H01–H03: attention pooling','',
      'H01 mean ở word; H02 mean ở sentence; H03 mean cả hai. Giữ GRU/context và shared initialization, padding không góp vào mean. Attention parameters không dùng được giữ để bảo toàn khởi tạo và freeze; parameter_count gồm cả phần giữ lại, trainable_parameter_count báo riêng. Attention ablations phải so accuracy/pairs/robustness cùng lúc; attention weights không phải causal explanations.', '',
      '## H04–H06: GloVe và dimension-matched control','',
      f'Nguồn Stanford không kết nối được; đã tải **một lần** từ `{download["actual_url"]}`. ZIP SHA-256 `{download["archive_sha256"]}`, khớp x-linked-etag từ HF preflight; unzip -t toàn archive đạt. Vector-file SHA-256 `{download["vector_sha256"]}`. Raw embedding được gitignore và không sửa; archive đã xóa sau khi xác minh.', '',
      'Khác biệt của nguồn dự phòng: file có400.001 dòng gồm400.000 lexical vectors và một `<unk>` cuối file. Check400.000 strict đầu tiên đã báo lỗi đúng; sau kiểm tra marker, dùng view400.000 lexical vectors, giữ nguyên raw. Không malformed rows, duplicate tokens hay nonfinite values; tất cả100 dimensions. Marker bổ sung không được gán vào HAN UNK. Có2 full scans: initial strict validation thất bại count, rồi một corrective union extraction scan cho cả8 vocabularies; không quét file8 lần.', '',
      'H04 Random100 là control dimension; H05 GloVe100 frozen, H06 GloVe100 trainable. PAD0 luôn zero, UNK1 và token không khớp khởi tạo deterministic theo seed. H05/H06 có cùng initial embedding và backbone hashes trên cả8 set. Trọng số embedding nằm trong checkpoint; inference không cần file GloVe. Genuine spelling errors và anonymized tokens giữ nguyên.', '',
      '| Set | Vocab coverage | Token-frequency coverage train |','|---|---:|---:|']
    for r in coverage:lines.append(f'| {r["essay_set"]} | {float(r["vocabulary_coverage"]):.1%} | {float(r["token_frequency_weighted_coverage"]):.1%} |')
    m42={r['experiment_id']:r for r in screen_macros}
    for e in ('H05','H06'):
        a,b=m42['H04'],m42[e];lines.append(f'\n{e} vs Random100: macro QWK delta {float(b["qwk"])-float(a["qwk"]):+.4f}; NMSE relative improvement {(float(a["nmse"])-float(b["nmse"]))/float(a["nmse"]):+.2%}; pair accuracy delta {float(b["pairwise_accuracy"])-float(a["pairwise_accuracy"]):+.3f}. Không suy ra semantic understanding chỉ từ QWK.')
    lines += ['', '## H07: ranking cùng độ dài','',
      'Pair rules không nới: relative length difference≤.10, normalized score gap≥.20, higher-score first; mỗi essay tối đa2 edges trong pair pool. Margin.10, λ.10. Chọn tối đa4 extra pairs/update, mỗi pair không lặp trong một epoch; pool lớn hơn phần được dùng thì chọn randomized subset deterministic. Supervised regression vẫn mỗi original1 lần/epoch, optimizer-update budget bằng H00; additional forwards và pair exposures/time được báo riêng.', '',
      '| Set | Train selected pairs / unique essays | Val pairs / unique essays |','|---|---|---|']
    for s in range(1,9):
        a=training_pairs[str(s)]['statistics'];b=val_pairs[str(s)]['statistics'];lines.append(f'| {s} | {a["selected_pairs"]}/{a["unique_essays"]} | {b["selected_pairs"]}/{b["unique_essays"]} |')
    a,b=m42['H00'],m42['H07'];lines += ['', f'H07 vs H00: pair accuracy delta {float(b["pairwise_accuracy"])-float(a["pairwise_accuracy"]):+.4f}; QWK delta {float(b["qwk"])-float(a["qwk"]):+.4f}; NMSE improvement {(float(a["nmse"])-float(b["nmse"]))/float(a["nmse"]):+.2%}. Không dùng lower correlation một mình để kết luận semantic improvement.', '',
      'Validation pairs đóng băng trước train, score/length rules giống train, ties tính sai và báo riêng. Set8 chỉ18 pairs/24 essays nên uncertainty lớn. Pair bootstrap dùng chung essay multiplicity cho mọi edge liên quan (vertex resampling, weight product endpoints), không xem các pairs là độc lập; intervals conditional trên fixed prompts/pairs và selection.', '',
      '## H08–H09: sentence context và disruption task','',
      ('Kiểm tra H09 phát hiện4 train perturbations set8 khác raw text nhưng giống input sau48 chunks. Run ban đầu được archive nguyên byte trong pilots/ với relocation hashes, không dùng selection; đã exclude model-input no-ops và retrain riêng H09 set8. Cả7 set còn lại có0 input no-op theo audit. coherence_input_noop_audit.json ghi counts ban đầu; H09 chính là run đã sửa.' if pilots else 'H09 loại model-input no-ops sau tokenization48 chunks trước khi tạo auxiliary classification labels.'), '',
      'H08 giữ BiGRU backbone; thêm đúng1 MHA4 heads trên sentence states64d, dropout.2, residual+LayerNorm trước sentence attention. Không full Transformer block. H09 dùng H00 backbone+Linear64→1 auxiliary classifier; score MSE chỉ original, disruption BCE weight.10 trên originals vs shuffled/same-prompt donor sentence replacements. Synthetic class labels không phải human coherence judgments, không có holistic labels cho variants.', '',
      'Replacement lấy donor từ bài train khác trong cùng prompt, length-match số từ; có thể vẫn liên quan nội dung, nên chỉ gọi controlled disruption, không khẳng định unrelated bởi con người. Whitespace/punctuation/spelling không sửa sạch; loại no-ops. Val classification dùng độc lập sentence shuffle/replacement và family chưa train là length-matched repetition; synthetic AUC/accuracy và length checks nằm trong results/H09-*.json. Các phép này chưa loại trừ classifier khai thác artifacts.', '',
      '## Robustness và chẩn đoán UNK','',
      'Dùng đúng96 originals/1.344 input rows của expanded suite trước, cùng input hashes cho mọi variant: repetition, length-matched repetition/off-topic/gibberish, shuffles, keyword stuffing, grammar/spelling corruption, truncation, anonymization. No-op loại khỏi denominator. Không QWK synthetic. robustness_summary.csv có signed/absolute normalized delta, inflation>.05, eligible/actual/no-op và median/p90/p95 absolute normalized score. Score cao trên abnormal content và inflation là hai đại lượng khác nhau.', '',
      'abnormal_diagnostics/*.csv ghi UNK ratio, UNK embedding norm, direct pooling UNK mass, document norm, logits/sigmoid và PAD norm. Direct mass là attention/mean pooling proxy; H08 có trộn context nên không là attribution causal. Token không có GloVe vẫn có ID riêng/random vector, không đồng nghĩa HAN UNK. PAD/masking invariance đã kiểm tra; không dùng length explicit feature.', '',
      'Gibberish dùng token ngoài vocabulary có thể collapse về chuỗi UNK giống nhau; điều đó làm mất khả năng phân biệt từ vựng. UNK hầu như không được score-supervise nếu toàn bộ train tokens nằm trong vocab, và default random UNK có norm khác pretrained word vectors. Đây là cơ chế cần kiểm tra qua diagnostics, không phải cớ tự thêm rejection thresholds hoặc gán score0. Không có production reject/calibration mới.', '',
      '## Multiobjective screening, H10 và stability','',
      'Screen trước khi tất cả branches xong: macro QWK tăng và NMSE giảm; pair accuracy không giảm>1pp; repetition inflation không tăng>2pp; gibberish absolute score không tăng>.02 range; ít nhất một abnormal metric giảm. Đây là screening criteria, không statistical-significance hay promotion rules. Các regressions từng set được công bố ở trên.', '',
      'Finalists preliminary: '+(', '.join(screen['finalists']) or 'không có ứng viên qua đủ criteria')+'.', '',
      '| Model | Seeds | QWK mean ± sample SD | NMSE mean ± sample SD | Pair accuracy mean ± SD |','|---|---|---|---|']
    for e,value in stable.items():
        def fmt(k):
            v=value['metrics'][k];return f'{v["mean"]:.5f} ± {v["sample_std"]:.5f}' if v['sample_std'] is not None else f'{v["mean"]:.5f} (1 seed)'
        lines.append(f'| {e} | {value["seeds"]} | {fmt("qwk")} | {fmt("nmse")} | {fmt("pairwise_accuracy")} |')
    base_stability=stable['H00']['metrics']
    stable_candidates=[]
    for experiment in screen['finalists']:
        values=stable[experiment]['metrics']
        if (values['qwk']['mean']>base_stability['qwk']['mean'] and values['nmse']['mean']<base_stability['nmse']['mean']
            and values['pairwise_accuracy']['mean']>=base_stability['pairwise_accuracy']['mean']-.01
            and values['repetition_inflation_rate']['mean']<=base_stability['repetition_inflation_rate']['mean']+.02
            and values['gibberish_mean_normalized_score']['mean']<=base_stability['gibberish_mean_normalized_score']['mean']+.02):
            stable_candidates.append(experiment)
    winner=min(stable_candidates,key=lambda e:stable[e]['metrics']['nmse']['mean']) if stable_candidates else 'H00'
    winner_checkpoint=torch.load(root/'checkpoints'/f'{winner}-set-1-seed-42.pt',weights_only=True)
    lines += ['', f'**Khuyến nghị thực nghiệm: {winner}**, dựa trên mean metrics các seeds hiện có; config `{winner_checkpoint["config"]}`, components `{winner_checkpoint.get("components",[])}`. Vẫn giữ word/sentence BiGRU32,48×64, dropout.2 và một sigmoid regression head. Đây là kiến trúc đề xuất cho vòng kiểm chứng tiếp theo, chưa promote production.']
    h10=list((root/'results').glob('H10-*.json'))
    lines += ['', 'H10 '+('đã chạy với các components độc lập vượt screening; xem config.' if h10 else 'không chạy: không có combination hai thành phần độc lập được chứng minh đủ điều kiện; không ghép các ablations thất bại.'), '',
      'Seeds43/44 chỉ chạy H00 và finalists đã chọn. Bootstrap trong bootstrap/*.json là paired macro deltas với1000 resamples; không hiệu chỉnh nhiều phép thử. Finalists được đánh giá thêm sample seed20261212 sau selection; finalist_sample_overlap.json công bố overlap với96 originals cũ. Đây vẫn là validation, không untouched test hoặc human-scored abnormal benchmark.', '',
      '## So với baselines và length shortcuts','',
      '| Model reference | Macro QWK | Macro NMSE | Macro pair accuracy |','|---|---:|---:|---:|']
    for model in ('word_count','ridge','historical_HAN'):
        rr=[r for r in refs if r['model']==model];lines.append(f'| {model} | {np.mean([r["qwk"] for r in rr]):.4f} | {np.mean([r["nmse"] for r in rr]):.6f} | {np.mean([r["pairwise_accuracy"] for r in rr]):.3f} |')
    lines += ['', 'reference_baselines.csv có per-set word-count, original TF-IDF, historical HAN và improved Ridge trên2 set có candidates. Không retrain/audit lại Ridge. Nhận định semantic phải đồng thời có ranking/within-length groups/robustness; length correlation giảm đơn độc không đủ. performance short/medium/long và Pearson/Spearman predicted/residual vs length nằm trong từng results/*.json, boundaries fit train. Không có source-aware evaluation nên không khẳng định hiểu source text ở set3–6.', '',
      '## Chi phí, hạn chế và kiến trúc khuyến nghị','',
      f'Tổng measured training time: {sum(r["train_seconds"] for r in results)+sum(r["train_seconds"] for r in pilots):.1f}s, chưa tính download, vector scan, evaluation/serialization/bootstrap. inference_latency_ms là batched validation wall time/N có tokenization, không cold-start latency. trainable params, inactive retained params, checkpoint sizes và process high-water RSS đều lưu trong configs/results; RSS tích lũy qua process, không per-model exclusive memory.', '',
      'Khuyến nghị dựa trên bảng3 seeds: chỉ chọn một finalist nếu score/pair/abnormal metrics vẫn cải thiện cùng nhau; nếu tradeoff hoặc regression rõ thì giữ H00 làm reference và tiếp tục kiểm chứng thay vì gọi là HAN semantic hoàn chỉnh. Backbone cuối vẫn hierarchical word BiGRU + pooling → sentence BiGRU (+MHA chỉ khi có evidence) → pooling → regression; không thêm explicit length, traits hay model ngoài phạm vi. Chưa promote production.', '',
      'Giới hạn: single fixed validation/split; historical test đã từng được xem ở task trước; multiple comparisons; pair benchmark dùng domain1 labels và coverage hạn chế; robustness suite synthetic không có human scores; GloVe mirror có extra reserved marker đã công bố; dropout streams không hoàn toàn matched giữa mọi branch; phần reference MPS thiếu trace để quy nguyên nhân. Chưa chứng minh universal semantic quality hoặc source adherence.', '',
      '## Files và lệnh tái lập','',
      'Files mới: `experimental/semantic_han.py`; scripts `optimize_han.py`, `prepare_han_glove.py`, `summarize_han_optimization.py`, `validate_han_finalists.py`, `report_han_optimization.py`; `tests/test_semantic_han.py`; thư mục report này. Không sửa production hoặc experimental modules cũ. Raw embeddings trong data/external đã được existing .gitignore loại khỏi Git.', '',
      'Các artifact bắt buộc: comparison.csv, macro_metrics.csv, embedding_coverage.csv, length_matched_pairs.csv, robustness_summary.csv, training_histories/, validation_predictions/, checkpoints/, experiment_configs/, provenance.json. Bổ sung batch_orders, pair pools, abnormal diagnostics, bootstrap, seed stability và held-aside probe sample.', '',
      'Chạy với output mới. GloVe local đã được xác minh, không tải lại:', '',
      '```sh','.venv/bin/python scripts/optimize_han.py init --out reports/han-optimization-v2','.venv/bin/python scripts/optimize_han.py train --out reports/han-optimization-v2 --experiments H00 H01 H02 H03','.venv/bin/python scripts/prepare_han_glove.py --out reports/han-optimization-v2 --file data/external/glove.6B.100d.txt --allow-extra-unk --url https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip','.venv/bin/python scripts/optimize_han.py train --out reports/han-optimization-v2 --experiments H04 H05 H06','.venv/bin/python scripts/optimize_han.py train --out reports/han-optimization-v2 --experiments H07 H08 H09','.venv/bin/python scripts/summarize_han_optimization.py screen --out reports/han-optimization-v2','```','',
      'Sau khi xem preliminary_screening.json, chỉ rerun control và finalists thật sự được chọn. Không chạy lại seeds42/artifacts có sẵn:', '',
      '```sh','.venv/bin/python scripts/optimize_han.py train --out reports/han-optimization-v2 --experiments H00 --seeds 43 44','```']
    if screen['finalists']:lines += ['```sh','.venv/bin/python scripts/optimize_han.py train --out reports/han-optimization-v2 --experiments '+' '.join(screen['finalists'])+' --seeds 43 44','```']
    lines += ['', '```sh','.venv/bin/python scripts/validate_han_finalists.py --out reports/han-optimization-v2','.venv/bin/python scripts/summarize_han_optimization.py final --out reports/han-optimization-v2','.venv/bin/python scripts/report_han_optimization.py --out reports/han-optimization-v2','.venv/bin/python -m unittest discover -s tests -p test_semantic_han.py -v','```','',
      'Artifact writers từ chối ghi đè. H10 runner yêu cầu --components đều có independent screening pass; không chạy tổ hợp tùy ý. Không có lệnh final-test trong pipeline này.']
    lines += ['', '## Bổ sung: chẩn đoán abnormal và coherence đã đo', '',
      '| Model seed42 / gibberish | UNK ratio | UNK pooling mass | UNK embedding norm | Document norm | Sigmoid score | Saturation fraction |',
      '|---|---:|---:|---:|---:|---:|---:|']
    for row in csv.DictReader((root/'abnormal_diagnostic_summary.csv').open()):
        if row['seed']=='42' and row['transformation']=='gibberish' and row['experiment'] in ('H00','H06','H08','H09'):
            lines.append('| '+row['experiment']+' | '+' | '.join(f'{float(row[key]):.3f}' for key in ('unk_ratio_mean','direct_pooling_unk_mass_mean','unk_embedding_norm_mean','document_norm_mean','normalized_score_mean','sigmoid_saturation_fraction'))+' |')
    lines += ['', 'Saturation định nghĩa sigmoid≤.01 hoặc≥.99, chỉ là chẩn đoán số học. UNK mass≈1 trên gibberish xác nhận model chỉ thấy cùng token unknown; không chứng minh attention là nguyên nhân duy nhất gây score cao. PAD norm và visible-token masks kiểm tra riêng. Không suy ra embedding OOV và HAN UNK là một.', '',
      '| H09 validation family | Tổng pairs | Macro synthetic AUC | Macro balanced accuracy |',
      '|---|---:|---:|---:|']
    for family in ('sentence_shuffle','same_prompt_sentence_replacement','sentence_repetition_length_matched'):
        measured=[r['coherence_validation'][family] for r in results if r['experiment']=='H09' and r['seed']==42 and family in r.get('coherence_validation',{})]
        if measured:lines.append(f'| {family} | {sum(v["pairs"] for v in measured)} | {np.mean([v["synthetic_auc"] for v in measured]):.3f} | {np.mean([v["synthetic_balanced_accuracy_at_0_5"] for v in measured]):.3f} |')
    lines += ['', 'Balanced classifier evaluation không phải human coherence accuracy hoặc off-topic rejection accuracy. Length-matched repetition là family không dùng trong auxiliary training. H08/H09 kết luận chỉ áp dụng với backbone/ngân sách5 epochs này, không chứng minh mọi self-attention/coherence method đều thất bại.', '',
      'Seeds43/44 chỉ thay random training seed; split manifests vẫn seed42 và không chia lại dữ liệu. per_set_seed_stability.csv báo mean/sample SD từng set; seed_stability.json báo macro. Ties của pairwise ranking được lưu trong comparison.csv/results.', '',
      ('Run pilot H09 set8 trước khi lọc4 invisible perturbations giữ đầy đủ checkpoint/predictions/history trong pilots/, có relocation checksum. comparison.csv thêm một dòng pilot để công bố nhưng không trộn vào macro8-set hoặc model selection.' if pilots else 'Không có pilot trong output directory này; mọi result được phân loại rõ theo experiment/seed.')]
    overlap=json.loads((root/'finalist_sample_overlap.json').read_text())
    new_robust=list(csv.DictReader((root/'finalist_robustness_summary.csv').open()))
    lines += ['', '## Kết luận cuối sau3 seeds và sample robustness bổ sung', '',
      '| Model | Macro QWK mean ± SD | Macro NMSE mean ± SD | Pair accuracy mean ± SD |',
      '|---|---|---|---|']
    for experiment in ('H00','H06'):
        values=stable[experiment]['metrics']
        lines.append('| '+experiment+' | '+' | '.join(f'{values[k]["mean"]:.5f} ± {values[k]["sample_std"]:.5f}' for k in ('qwk','nmse','pairwise_accuracy'))+' |')
    gain=(stable['H00']['metrics']['nmse']['mean']-stable['H06']['metrics']['nmse']['mean'])/stable['H00']['metrics']['nmse']['mean']
    lines += ['', f'H06 giảm macro NMSE **{gain:.2%}** qua3 seeds; GloVe fine-tune có evidence tốt hơn Random100 và H00 trên các phép đo hiện tại. Mean QWK tăng từ.67418 lên.72090, pair accuracy tăng từ.76109 lên.79501. Chưa chứng minh mô hình hiểu ngữ nghĩa/source passage như con người.', '',
      '| Set | H00 QWK mean | H06 QWK mean | H00 NMSE mean | H06 NMSE mean |',
      '|---|---:|---:|---:|---:|']
    per_set=list(csv.DictReader((root/'per_set_seed_stability.csv').open()))
    for s in range(1,9):
        a=next(r for r in per_set if r['experiment']=='H00' and r['essay_set']==str(s))
        b=next(r for r in per_set if r['experiment']=='H06' and r['essay_set']==str(s))
        lines.append(f'| {s} | {float(a["qwk_mean"]):.4f} | {float(b["qwk_mean"]):.4f} | {float(a["nmse_mean"]):.6f} | {float(b["nmse_mean"]):.6f} |')
    lines += ['', f'Sample mới có96 originals, trùng {sum(len(r["overlap_ids"]) for r in overlap["overlap"])} IDs với sample trước; cùng validation pool, không là test độc lập. Dưới đây là mean inflation rate qua8 set×3 seeds, valid denominator loại no-op:', '',
      '| Transformation | H00 inflation | H06 inflation |', '|---|---:|---:|']
    for family in ('paragraph_repetition','sentence_repetition','sentence_repetition_length_matched','gibberish','off_topic_length_matched'):
        values=[]
        for experiment in ('H00','H06'):
            valid=[r for r in new_robust if r['experiment']==experiment and r['transformation']==family and int(r['valid_denominator'])>0]
            values.append(float(np.mean([float(r['inflation_rate_gt_5pct']) for r in valid])))
        lines.append(f'| {family} | {values[0]:.1%} | {values[1]:.1%} |')
    lines += ['', '**Robustness chưa được giải quyết:** paragraph repetition trên sample mới tăng từ73,6% lên81,9%; sentence repetition cũng tăng. Gibberish inflation giảm từ53,5% xuống41,0%, nhưng absolute normalized score và biến động giữa seeds vẫn cao. Trên suite cũ, gibberish score mean±SD H00=.5925±.1187, H06=.5206±.1602; seed44 H06 còn tệ hơn H00 về chỉ số này. Không gọi H06 là thắng toàn bộ robustness objectives.', '',
      'Paired bootstrap seed42: macro delta QWK95% [.0241,.0711], delta NMSE [−.003366,−.001280]; pair accuracy delta95% [−.0203,.0774] vẫn cắt0. Intervals conditional trên validation/pairs và selection, không multiple-testing corrected. Pair ranking tăng qua3 seeds là evidence mô tả, chưa phải semantic-generalization proof.', '',
      'Khuyến nghị cuối: **H06 — GloVe100 trainable + hierarchical BiGRU/attention gốc**, giữ48×64/hidden32/dropout.2 và không ghép ranking/MHA/coherence đã thất bại screening. Tiếp tục xem length shortcut và UNK collapse là vấn đề còn mở; không dùng QWK tăng để tuyên bố semantic understanding, không deploy hoặc chấm final test trong task này.']
    with (root/'REPORT_VI.md').open('x',encoding='utf8') as file:file.write('\n'.join(lines)+'\n')
    print('Final report written; preserved hashes',len(preserved),'verified experiments',len(checks))


if __name__=='__main__':main()
