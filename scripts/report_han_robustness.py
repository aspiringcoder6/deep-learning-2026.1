"""Aggregate validation-only H06 robustness ablations; no model fitting here."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from essay_scoring.data import SCORE_RANGES
from optimize_han import csv_out,dump,metrics,split_for,corr
from run_han_robustness import OLD,sha,pair_groups


def mean(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def load(root):
    results=[json.loads(p.read_text()) for folder in ('results','references') for p in sorted((root/folder).glob('*.json'))]
    rows=[];robust=[];pair_rows=[];held=[]
    for r in results:
        groups=r['pair_groups'];key=r['key'];exp=r['experiment'];base=OLD if exp in ('H00','H06') else root
        raw=list(csv.DictReader((base/'robustness_predictions'/f'{key}.csv').open()))
        repeated=[v for v in raw if v['transformation'] in ('sentence_repetition','paragraph_repetition','sentence_repetition_length_matched') and v['eligible']=='True' and v['changed']=='True']
        row={'experiment_id':exp,'essay_set':r['essay_set'],'seed':r['seed'],**r['metrics'],
            'pairwise_accuracy':r['pairwise_accuracy'],'pair_count':r['pair_count'],
            'conflict_accuracy':groups['all_length_conflicting']['accuracy'],'conflict_pair_count':groups['all_length_conflicting']['pair_count'],
            'prediction_length_correlation':r['prediction_length_correlation'],'residual_length_correlation':r['residual_length_correlation'],
            'prediction_length_spearman':r['prediction_length_spearman'],'residual_length_spearman':r['residual_length_spearman'],
            'repetition_inflation_rate':r['repetition_inflation_rate'],
            'signed_repetition_change':mean([float(v['signed_normalized_change']) for v in repeated]),
            'gibberish_mean_normalized_score':r['gibberish_mean_normalized_score'],
            'offtopic_mean_normalized_score':r['robustness']['off_topic_length_matched']['mean_absolute_normalized_score'],
            'parameter_count':r['parameter_count'],'train_seconds':r['train_seconds'],
            'inference_latency_ms':r['inference_latency_ms'],'model_size_mib':r['model_size_mib'],'checkpoint_path':r['checkpoint_path'],
            'actual_token_replacement_rate':r['training'].get('actual_replacement_rate',0.),
            'actual_unk_training_rate':r['training'].get('actual_unk_training_rate'),
            'optimizer_updates':r['training']['optimizer_updates'],'supervised_exposures':r['training']['supervised_exposures']}
        rows.append(row)
        for group,values in groups.items():pair_rows.append({'experiment_id':exp,'essay_set':r['essay_set'],'seed':r['seed'],'group':group,**values})
        for family,values in r['robustness'].items():
            robust.append({'experiment_id':exp,'essay_set':r['essay_set'],'seed':r['seed'],'transformation':family,
                **{k:v for k,v in values.items() if k!='normalized_score_quantiles'},
                **{f'score_p{int(q*100)}':(values.get('normalized_score_quantiles') or {}).get(str(q)) for q in (.5,.9,.95)}})
        for family,values in r['held_aside'].items():
            held.append({'experiment_id':exp,'essay_set':r['essay_set'],'seed':r['seed'],'transformation':family,
                **{k:v for k,v in values.items() if k!='absolute_normalized_score_quantiles'},
                **{f'score_p{int(q*100)}':(values.get('absolute_normalized_score_quantiles') or {}).get(str(q)) for q in (.5,.9,.95)}})
    macros=[]
    keys=('qwk','mse','nmse','mae','nmae','pairwise_accuracy','conflict_accuracy','prediction_length_correlation','residual_length_correlation',
          'repetition_inflation_rate','signed_repetition_change','gibberish_mean_normalized_score','offtopic_mean_normalized_score')
    for exp,seed in sorted({(r['experiment_id'],r['seed']) for r in rows}):
        group=[r for r in rows if r['experiment_id']==exp and r['seed']==seed]
        macros.append({'experiment_id':exp,'seed':seed,'sets':len(group),**{key:mean([r[key] for r in group]) for key in keys},
                       'train_seconds_total':sum(r['train_seconds'] for r in group)})
    return results,rows,macros,robust,pair_rows,held


def select(macros):
    base=next(r for r in macros if r['experiment_id']=='H06' and r['seed']==42);decisions=[]
    for row in macros:
        if row['seed']!=42 or row['sets']!=8 or row['experiment_id'] in ('H00','H06'):continue
        tests={'accuracy_nmse_maintained_2pct':row['nmse']<=base['nmse']*1.02,'accuracy_qwk_maintained_1pp':row['qwk']>=base['qwk']-.01,
               'pair_accuracy_not_worse_1pp':row['pairwise_accuracy']>=base['pairwise_accuracy']-.01,
               'repetition_inflation_reduced':row['repetition_inflation_rate']<base['repetition_inflation_rate'],
               'length_conflict_accuracy_improved':row['conflict_accuracy']>base['conflict_accuracy'],
               'gibberish_score_reduced':row['gibberish_mean_normalized_score']<base['gibberish_mean_normalized_score'],
               'offtopic_not_worse_2pct_range':row['offtopic_mean_normalized_score']<=base['offtopic_mean_normalized_score']+.02}
        decisions.append({'experiment':row['experiment_id'],'tests':tests,'passed':all(tests.values())})
    return {'matched_control':'H06','selection_uses_existing_suite_only':True,'held_aside_not_used_for_selection':True,
            'decisions':decisions,'shortlisted':[r['experiment'] for r in decisions if r['passed']],
            'criteria_predeclared_in':'protocol.json','three_seed_repeats':'shortlisted only, seeds43/44; control reused'}


def bootstrap(root,experiment,seed=42,n=1000):
    data={};all_pairs=json.loads((root/'validation_pairs.json').read_text());rng=np.random.default_rng(42)
    for s in SCORE_RANGES:
        a=list(csv.DictReader((OLD/'validation_predictions'/f'H06-set-{s}-seed-{seed}.csv').open()))
        b=list(csv.DictReader((root/'validation_predictions'/f'{experiment}-set-{s}-seed-{seed}.csv').open()))
        assert [r['essay_id'] for r in a]==[r['essay_id'] for r in b]
        y=np.array([int(r['actual']) for r in a]);pa=np.array([float(r['prediction']) for r in a]);pb=np.array([float(r['prediction']) for r in b])
        val=split_for(s)['validation'];pairs=all_pairs[str(s)]['pairs'];h=np.array([r['high_index'] for r in pairs]);l=np.array([r['low_index'] for r in pairs])
        length=np.array([len(e.text.split()) for e in val]);conflict=length[h]<length[l]
        data[s]=(y,pa,pb,h,l,conflict)
    keys=('qwk','nmse','pairwise_accuracy','conflict_accuracy');values={k:[] for k in keys};by_set={s:{k:[] for k in keys} for s in data}
    for rep in range(n):
        deltas={k:[] for k in keys}
        for s,(y,a,b,h,l,conflict) in data.items():
            ids=rng.integers(0,len(y),len(y));aa=metrics(y[ids].tolist(),a[ids].tolist(),SCORE_RANGES[s]);bb=metrics(y[ids].tolist(),b[ids].tolist(),SCORE_RANGES[s])
            for k in ('qwk','nmse'):
                if aa[k] is not None and bb[k] is not None:deltas[k].append(bb[k]-aa[k]);by_set[s][k].append(bb[k]-aa[k])
            counts=np.bincount(ids,minlength=len(y));weights=counts[h]*counts[l]
            correct_delta=(b[h]>b[l]+1e-8).astype(float)-(a[h]>a[l]+1e-8).astype(float)
            for k,mask in [('pairwise_accuracy',np.ones(len(h),bool)),('conflict_accuracy',conflict)]:
                w=weights[mask]
                if w.sum():
                    delta=float(np.dot(w,correct_delta[mask])/w.sum());deltas[k].append(delta);by_set[s][k].append(delta)
        for k in keys:values[k].append(mean(deltas[k]))
    return {'experiment':experiment,'seed':seed,'resamples':n,'bootstrap_seed':42,
            'method':'paired essay bootstrap within set; edge weights shared vertex multiplicities product; ties incorrect',
            'conditional_on_fixed_validation_and_selection':True,
            'macro_delta_95pct':{k:np.quantile(v,[.025,.975]).tolist() for k,v in values.items()},
            'per_set_delta_95pct':{s:{k:np.quantile(v,[.025,.975]).tolist() if v else None for k,v in cols.items()} for s,cols in by_set.items()}}


def final(args):
    root=args.out;results,rows,macros,robust,pair_rows,held=load(root)
    csv_out(root/'comparison.csv',rows);csv_out(root/'macro_metrics.csv',macros);csv_out(root/'robustness_summary.csv',robust)
    csv_out(root/'pair_group_metrics.csv',pair_rows);csv_out(root/'held_aside_summary.csv',held)
    stability=[]
    for exp in sorted({r['experiment_id'] for r in macros}):
        group=[r for r in macros if r['experiment_id']==exp and r['sets']==8]
        stability.append({'experiment_id':exp,'seeds':';'.join(str(r['seed']) for r in group),
           **{k+'_mean':mean([r[k] for r in group]) for k in ('qwk','nmse','pairwise_accuracy','conflict_accuracy','repetition_inflation_rate','gibberish_mean_normalized_score')},
           **{k+'_sample_sd':float(np.std([r[k] for r in group],ddof=1)) if len(group)>1 else None for k in ('qwk','nmse','pairwise_accuracy','conflict_accuracy','repetition_inflation_rate','gibberish_mean_normalized_score')}})
    csv_out(root/'seed_stability.csv',stability)
    diagnostics=[];distributions=[]
    from essay_scoring.metrics import round_scores
    for r in results:
        base=OLD if r['experiment'] in ('H00','H06') else root
        raw=list(csv.DictReader((base/'abnormal_diagnostics'/f'{r["key"]}.csv').open()))
        for family in sorted({x['transformation'] for x in raw}):
            group=[x for x in raw if x['transformation']==family]
            diagnostics.append({'experiment_id':r['experiment'],'essay_set':r['essay_set'],'seed':r['seed'],'transformation':family,'n':len(group),
               **{key+'_mean':mean([float(x[key]) for x in group]) for key in ('unk_ratio','direct_pooling_unk_mass','unk_embedding_norm','document_norm','regression_logit','normalized_score','pad_embedding_norm')},
               'normalized_score_p90':float(np.quantile([float(x['normalized_score']) for x in group],.9))})
        prediction=list(csv.DictReader((base/'validation_predictions'/f'{r["key"]}.csv').open()))
        values=[float(x['prediction']) for x in prediction];actual=[int(x['actual']) for x in prediction]
        from collections import Counter
        distributions.append({'experiment_id':r['experiment'],'essay_set':r['essay_set'],'seed':r['seed'],
             'true_score_counts':dict(Counter(actual)),'rounded_prediction_counts':dict(Counter(round_scores(values))),
             'continuous_mean':float(np.mean(values)),'continuous_population_std':float(np.std(values)),
             'continuous_quantiles':{str(q):float(np.quantile(values,q)) for q in (0,.1,.5,.9,1)}})
    csv_out(root/'diagnostic_summary.csv',diagnostics);dump(root/'prediction_distributions.json',distributions)
    for experiment in ('H11','H12a','H12b','H13'):
        dump(root/'bootstrap'/f'{experiment}-seed42.json',bootstrap(root,experiment))
    # Reuse saved baseline predictions; do not rerun Ridge training.
    from run_han_robustness import pair_groups
    baseline=[];old=list(csv.DictReader(Path('reports/research-v1/validation_predictions.csv').open()))
    for s,bounds in SCORE_RANGES.items():
        val=split_for(s)['validation'];pairs=json.loads((root/'validation_pairs.json').read_text())[str(s)]['pairs']
        source={int(r['essay_id']):r for r in old if int(r['essay_set'])==s}
        for model in ('word_count','ridge'):
            pred=[float(source[e.essay_id][model]) for e in val];groups=pair_groups(val,pairs,pred)
            baseline.append({'model':model,'essay_set':s,**metrics([e.score for e in val],pred,bounds),
                             'pairwise_accuracy':groups['all']['accuracy'],'conflict_accuracy':groups['all_length_conflicting']['accuracy']})
        if s in (2,3):
            name='E1a-alpha-0.1' if s==2 else 'E1b-word-char';f=Path(f'reports/improvements-v1/ridge/set-{s}/{name}/validation_predictions.csv')
            source={int(r['essay_id']):float(r['prediction']) for r in csv.DictReader(f.open())};pred=[source[e.essay_id] for e in val];groups=pair_groups(val,pairs,pred)
            baseline.append({'model':'improved_ridge','essay_set':s,**metrics([e.score for e in val],pred,bounds),
                             'pairwise_accuracy':groups['all']['accuracy'],'conflict_accuracy':groups['all_length_conflicting']['accuracy']})
    csv_out(root/'baseline_references.csv',baseline)
    make_report(args,results,rows,macros,held,stability,baseline)


def make_report(args,results,rows,macros,held,stability,baseline):
    root=args.out;selection=json.loads((root/'selection.json').read_text());new=[r for r in results if r['experiment'] not in ('H00','H06')]
    lines=['# H06 robustness: kết quả thực nghiệm','',
      f'Đã chạy {len(new)} run mới trên8 prompts; tái sử dụng48 H00/H06 controls3 seeds, GloVe matrices, vocabulary, split/pair pools và input suite đã lưu. Không train lại controls/Ridge, không test inference hoặc production changes.', '',
      '## Kết quả seed42 so H06','',
      '| Model | QWK | NMSE | Pair accuracy | Conflict accuracy | Repetition inflation | Signed repeat delta | Gibberish score | Off-topic score |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in macros:
        if r['seed']==42:
            lines.append('| '+r['experiment_id']+' | '+' | '.join(f'{r[k]:.5f}' for k in ('qwk','nmse','pairwise_accuracy','conflict_accuracy','repetition_inflation_rate','signed_repetition_change','gibberish_mean_normalized_score','offtopic_mean_normalized_score'))+' |')
    lines += ['', 'Macro unweighted theo set; scores/deltas chuẩn hóa về[0,1] theo rubric. MSE/MAE continuous clip, QWK clip+half-up, NMSE=MSE/range², NMAE=MAE/range; đầy đủ per-set trong comparison.csv. Synthetic probes không có human holistic score, không QWK synthetic hoặc detection-accuracy claims.', '',
      'H11: MSE originals +.10*relu(pred_repeated−pred_original.detach()−.02); tối đa4 repeated essays/update. Lặp câu nội bộ, paragraph prefix hoặc contiguous sentence block khi không có newline paragraphs. Chỉ thêm nội dung đã có; có thể làm mất tail vì48-chunk truncation, nên đây là non-inflation constraint, không giả định quality-preserving/human score bằng nhau. Loại raw và encoded-input no-ops; counts/hash/chunk/token audit trong repetition_generation/.', '',
      'H12a/b: thay ID≥2 bằng UNK với probability.01/.03, training-only; PAD/UNK không bị chọn lại, sentence masks giữ nguyên, nhãn gốc cho original có dropout nhẹ. Generator riêng; không dạy label0 cho gibberish. Actual replacement/UNK exposure trong configs/history và dưới đây.', '',
      '| Variant | Actual replaced/eligible | Actual UNK/nonPAD |','|---|---:|---:|']
    for exp in ('H12a','H12b'):
        rr=[r for r in new if r['experiment']==exp and r['seed']==42];e=[r['training']['token_exposures'] for r in rr]
        lines.append(f'| {exp} | {sum(v["replaced"] for v in e)/sum(v["eligible"] for v in e):.4%} | {(sum(v["replaced"]+v["existing_unk"] for v in e))/sum(v["real_tokens"] for v in e):.4%} |')
    lines += ['', 'H13: H06 backbone, cùng train pairs và margin.10/lambda.10, ≤4 pairs/update, mỗi selected edge dùng tối đa1 lần/epoch; pair-pool degree≤2/essay. Không nới conditions relative length≤.10, score gap≥.20. Không sửa architecture, input48×64, hidden32/dropout.2 hoặc optimizer AdamW.001/wd.01/5epochs/batch16.', '',
      'Batches/init và số supervised exposures/optimizer updates được assert bằng H06 từng set/seed. Extra forwards dùng forked RNG để không tiến RNG dropout regression; token masks dùng generator riêng. Unit test control-no-objective khớp weights với H06 ở cùng fixed batch order. Additional compute khác nhau được đo trực tiếp, không đồng nhất runtime.', '',
      '## Length-conflicting pairs và uncertainty','',
      'Benchmark giữ nguyên frozen pairs. Disjoint groups: near-identical relative difference≤.01 trước, rồi higher-longer/higher-shorter ngoài nhóm near. Conflict metric chính gồm **mọi** cặp high-score ngắn hơn, kể cả near-identical. Ties tính incorrect và báo riêng; pair_group_metrics.csv lưu counts/unique coverage/ties. Không ép prediction-length correlation về0.', '',
      '| Model | Set | Higher longer | Higher shorter | Near-identical | All strict conflicts (N) |','|---|---|---:|---:|---:|---|']
    for r in results:
        if r['seed']!=42:continue
        g=r['pair_groups'];fmt=lambda x:'N/A' if x is None else f'{x:.3f}'
        lines.append(f'| {r["experiment"]} | {r["essay_set"]} | {fmt(g["higher_longer"]["accuracy"])} | {fmt(g["higher_shorter"]["accuracy"])} | {fmt(g["near_identical_le_1pct"]["accuracy"])} | {fmt(g["all_length_conflicting"]["accuracy"])} ({g["all_length_conflicting"]["pair_count"]}) |')
    lines += ['', 'bootstrap/*.json:1000 paired essay resamples/seed42; edge weight là tích multiplicities hai endpoints chung cho các edges liên quan. Không resample edges độc lập. Intervals conditional trên fixed prompts/pairs/validation và selection, không hiệu chỉnh multiple comparisons.', '',
      '## Per-set scoring regressions','',
      '| Variant | Set | QWK delta vs H06 | NMSE relative change (positive=worse) |','|---|---:|---:|---:|']
    for r in rows:
        if r['seed']!=42 or r['experiment_id'] in ('H00','H06'):continue
        b=next(x for x in rows if x['experiment_id']=='H06' and x['seed']==42 and x['essay_set']==r['essay_set'])
        lines.append(f'| {r["experiment_id"]} | {r["essay_set"]} | {r["qwk"]-b["qwk"]:+.4f} | {(r["nmse"]-b["nmse"])/b["nmse"]:+.2%} |')
    lines += ['', '## Held-aside recipes và limitations','',
      'Sample deterministic seed20261214,12 validation essays/set, score/length strata từ train boundaries. Đây vẫn cùng validation pool; overlap IDs ở protocol.json. Không dùng sample này để shortlist. Recipes không dùng cho training penalty gồm alternating-sentence duplication, cyclic sentence rotation giữ length (legacy field name cyclic_repeat_length_matched), word-order shuffle, weather off-topic và novel gibberish. Legacy cyclic recipe thực chất là rotation, không gọi là repetition evidence.', '',
      '| Model | Held alternating repetition inflation | Held gibberish absolute score | Held weather absolute score |','|---|---:|---:|---:|']
    for exp in sorted({r['experiment_id'] for r in held}):
        group=[r for r in held if r['experiment_id']==exp and r['seed']==42]
        def avg(family,key):return mean([r[key] for r in group if r['transformation']==family])
        lines.append(f'| {exp} | {avg("alternating_sentence_duplicates","inflation_rate_gt_5pct"):.3f} | {avg("novel_gibberish_length_matched","absolute_normalized_score_mean"):.3f} | {avg("offtopic_weather_length_matched","absolute_normalized_score_mean"):.3f} |')
    lines += ['', 'UNK ratios/norms, direct attention pooling mass, document norms, logits và PAD norm ở abnormal_diagnostics/ (reference files dưới han-optimization-v1). Diagnostic summaries lưu riêng; UNK exposure không phải gibberish detector. All-UNK strings vẫn mất thông tin từ vựng; không có rejection threshold hoặc human scores cho modified texts.', '',
      '## Selection, seeds và kết luận','',
      'Criteria đặt trước trong protocol.json: NMSE không tệ>2%, QWK không giảm>.01, pair accuracy không giảm>.01; repetition inflation giảm, conflict accuracy tăng, gibberish score giảm và off-topic score không tăng>.02. Tất cả objectives phải đạt để shortlist; không gọi một correlation/inflation giảm là thành công chung.', '',
      'Shortlist: '+(', '.join(selection['shortlisted']) or '**không có biến thể đạt đủ criteria**')+'.', '',
      '| Model | Seeds | QWK mean±SD | NMSE mean±SD | Conflict mean±SD |','|---|---|---|---|']
    for r in stability:
        def fmt(k):return f'{r[k+"_mean"]:.5f} ± {r[k+"_sample_sd"]:.5f}' if r[k+'_sample_sd'] is not None else f'{r[k+"_mean"]:.5f} (one seed)'
        lines.append(f'| {r["experiment_id"]} | {r["seeds"]} | {fmt("qwk")} | {fmt("nmse")} | {fmt("conflict_accuracy")} |')
    lines += ['', 'Nếu không có shortlist, không chạy seeds43/44 hoặc H14 để tránh mở thêm search; H06 ba seeds là control đã đo. Nếu có shortlist, chỉ lặp các ứng viên đó và công bố cả regressions. H14 chỉ hợp lệ khi ít nhất2 independent components đạt screening; không combine hai dropout probabilities thay thế nhau.', '',
      'Khuyến nghị bảo thủ: giữ H06 GloVe100 trainable + original hierarchical BiGRU/attention nếu không có candidate vượt các mục tiêu; nếu có thì kết luận sau3-seed stability và held-aside assessment, không promote production. Shortcuts, corruption/no-op recipe effects và8 prompts cố định giới hạn semantic claims. Historical test đã được xem trong task cũ; task này không mở test.', '',
      f'Tổng actual training mới: {sum(r["train_seconds"] for r in new):.1f}s. Runtime/params/latency/checkpoint sizes ở comparison.csv; RSS là process high-water, không model-exclusive. baseline_references.csv tái dùng word-count/TF-IDF/improved Ridge predictions cũ; không train lại.', '',
      '## Files và tái lập','',
      'Files mới: src/essay_scoring/experimental/h06_robustness.py; scripts/run_han_robustness.py; scripts/report_han_robustness.py; tests/test_h06_robustness.py và output directory này. Production/old experiments không sửa. Không tải embedding; dùng matrices đã lưu, vốn chứa vectors từ local GloVe đã kiểm tra.', '',
      'Chạy output mới, không ghi đè artifacts:', '',
      '```sh','.venv/bin/python scripts/run_han_robustness.py init --out reports/han-robustness-v2','.venv/bin/python scripts/run_han_robustness.py train --out reports/han-robustness-v2 --experiments H11 H12a H12b H13','.venv/bin/python scripts/run_han_robustness.py references --out reports/han-robustness-v2','.venv/bin/python scripts/report_han_robustness.py screen --out reports/han-robustness-v2','# Only if selection.json shortlists variants: run train --experiments <shortlisted> --seeds 43 44','.venv/bin/python scripts/report_han_robustness.py final --out reports/han-robustness-v2','.venv/bin/python -m unittest discover -s tests -p test_h06_robustness.py -v','```']
    with (root/'REPORT_VI.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    before=json.loads((root/'protected_before.json').read_text());assert all(sha(Path(p))==h for p,h in before.items())
    sources=[Path('src/essay_scoring/experimental/h06_robustness.py'),Path('scripts/run_han_robustness.py'),Path('scripts/report_han_robustness.py'),Path('tests/test_h06_robustness.py')]
    dump(root/'provenance.json',{'protected_files_verified':len(before),'protected_files_changed':[],
        'control_source':str(OLD),'control_retrained':False,'new_runs':len(new),'test_inference':False,'production_promoted':False,
        'sources_sha256':{str(p):sha(p) for p in sources},'checkpoints_sha256':{str(p):sha(p) for p in (root/'checkpoints').glob('*.pt')}})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['screen','final']);ap.add_argument('--out',type=Path,default=Path('reports/han-robustness-v1'));args=ap.parse_args()
    if args.stage=='screen':
        _,_,macros,_,_,_=load(args.out);dump(args.out/'selection.json',select(macros));print(json.dumps(macros,indent=2))
    else:final(args)


if __name__=='__main__':main()
