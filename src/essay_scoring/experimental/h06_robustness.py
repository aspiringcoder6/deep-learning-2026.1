"""H06-only loss/dropout ablations; existing architecture and artifacts are untouched."""
import hashlib
import random
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from essay_scoring.models.han import _sentences, _encode, _pad_batch, _collate_training, _prediction_loader, _predict, SENTENCE_BREAK
from essay_scoring.experimental.semantic_han import initialize, config_for, state_hash
from essay_scoring.metrics import evaluate_scores


def repeat_variant(text,index=0):
    """Duplicate existing sentences or a contiguous paragraph/block, never add content."""
    rng=random.Random(1907+index)
    sentences=[s for s in SENTENCE_BREAK.split(text) if s.strip()]
    paragraphs=[p for p in text.splitlines() if p.strip()]
    if not sentences:return text,'ineligible'
    if index%2==0:
        position=rng.randrange(min(len(sentences),12))
        changed=sentences[:position+1]+[sentences[position]]*2+sentences[position+1:]
        return ' '.join(changed),'internal_sentence_duplicate'
    if len(paragraphs)>1:
        # Prefix paragraph duplication makes the change visible even on long inputs.
        return paragraphs[0]+'\n'+text,'prefix_paragraph_duplicate'
    width=min(3,len(sentences));block=sentences[:width]
    return ' '.join(block+sentences),'prefix_contiguous_sentence_block_duplicate'


def repetition_pool(essays,vocabulary):
    pool={};counts=Counter();audit=[]
    for i,e in enumerate(essays):
        text,family=repeat_variant(e.text,e.essay_id)
        original=_encode(_sentences(e.text,48,64),vocabulary)
        modified=_encode(_sentences(text,48,64),vocabulary)
        raw_changed=text!=e.text;visible_changed=modified!=original
        counts['source_essays']+=1
        counts['raw_noop']+=not raw_changed;counts['model_input_noop']+=raw_changed and not visible_changed
        if raw_changed and visible_changed:
            pool[i]=modified;counts[family]+=1
        audit.append({'essay_id':e.essay_id,'family':family,'raw_changed':raw_changed,'visible_changed':visible_changed,
                      'original_chunks':len(original),'modified_chunks':len(modified),
                      'original_tokens':sum(map(len,original)),'modified_tokens':sum(map(len,modified)),
                      'changed_sha256':hashlib.sha256(text.encode()).hexdigest()})
    return pool,dict(counts),audit


def token_dropout(tokens,probability,generator):
    eligible=tokens.ge(2)
    replace=(torch.rand(tokens.shape,generator=generator)<probability)&eligible
    result=tokens.clone();result[replace]=1
    return result,{'eligible':int(eligible.sum()),'replaced':int(replace.sum()),'real_tokens':int(tokens.ne(0).sum()),
                   'existing_unk':int(tokens.eq(1).sum())}


def repetition_loss(repeated,original,epsilon=.02):
    return torch.relu(repeated-original.detach()-epsilon).mean()


def fit_h06(train,validation,bounds,vocabulary,matrix,batch_orders,experiment,seed=42,pairs=None,components=()):
    if experiment=='H14' and len(components)<2:raise ValueError('H14 requires independently justified components')
    active={experiment}|set(components)
    probability=.01 if 'H12a' in active else .03 if 'H12b' in active else 0.
    if 'H12a' in active and 'H12b' in active:raise ValueError('Token dropout probabilities are alternatives')
    do_rep='H11' in active;do_rank='H13' in active
    encoded=[(_encode(_sentences(e.text,48,64),vocabulary),(e.score-bounds[0])/(bounds[1]-bounds[0])) for e in train]
    validation_loader=_prediction_loader([e.text for e in validation],vocabulary,48,64,16)
    model=initialize(vocabulary,config_for('H06'),seed,matrix)
    initial_hash=state_hash(model,True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    dropout_rng=torch.Generator().manual_seed(seed+120000)
    pool,rep_counts,rep_audit=repetition_pool(train,vocabulary) if do_rep else ({},{},[])
    usage=Counter();rank_usage=Counter();exposure=Counter();history=[];best=float('inf');best_weights=None;best_epoch=None
    start=time.perf_counter();updates=0
    for epoch,order in enumerate(batch_orders):
        loader=DataLoader(encoded,batch_size=16,sampler=order,collate_fn=_collate_training)
        rank_order=np.random.default_rng(seed+epoch).permutation(len(pairs)) if do_rank and pairs else []
        rank_cursor=0;seen=0;totals=Counter();epoch_exposure=Counter();model.train();tick=time.perf_counter()
        for step,(tokens,targets) in enumerate(loader):
            indices=order[step*16:step*16+len(targets)]
            input_tokens=tokens
            if probability:
                input_tokens,counts=token_dropout(tokens,probability,dropout_rng);exposure.update(counts);epoch_exposure.update(counts)
            optimizer.zero_grad()
            original_prediction=model(input_tokens)
            mse=nn.functional.mse_loss(original_prediction,targets)
            rep=torch.tensor(0.);rank=torch.tensor(0.)
            # Extra passes cannot advance the main supervised-regression RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+200000+epoch*10000+step)
                if do_rep:
                    eligible=[(j,i) for j,i in enumerate(indices) if i in pool]
                    random.Random(seed+epoch*10000+step).shuffle(eligible);chosen=eligible[:4]
                    if chosen:
                        altered=model(_pad_batch([pool[i] for _,i in chosen]))
                        rep=repetition_loss(altered,original_prediction[[j for j,_ in chosen]])
                        usage.update(i for _,i in chosen);totals['rep_samples']+=len(chosen)
                if do_rank and rank_cursor<len(rank_order):
                    chosen=[pairs[int(j)] for j in rank_order[rank_cursor:rank_cursor+4]];rank_cursor+=len(chosen)
                    high=[p['high_index'] for p in chosen];low=[p['low_index'] for p in chosen]
                    values=model(_pad_batch([encoded[i][0] for i in high+low]));n=len(high)
                    rank=torch.relu(.10-(values[:n]-values[n:])).mean();rank_usage.update(high+low);totals['rank_pairs']+=n
            loss=mse+.10*rep+.10*rank
            if not torch.isfinite(loss):raise ValueError('Nonfinite objective')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite gradient')
            optimizer.step();updates+=1;n=len(targets);seen+=n
            totals['loss']+=loss.item()*n;totals['mse']+=mse.item()*n;totals['rep']+=rep.item()*n;totals['rank']+=rank.item()*n
        predicted=_predict(model,validation_loader,torch.device('cpu'),bounds)
        met=evaluate_scores([e.score for e in validation],predicted,bounds);nmse=met['mse']/(bounds[1]-bounds[0])**2
        row={'epoch':epoch+1,'total_loss':totals['loss']/seen,'score_normalized_mse':totals['mse']/seen,
             'repetition_loss':totals['rep']/seen,'ranking_loss':totals['rank']/seen,'repeated_samples':totals['rep_samples'],
             'ranking_pairs':totals['rank_pairs'],'validation_nmse':nmse,'validation_mse':met['mse'],'validation_qwk':met['qwk'],
             'replaced_tokens':epoch_exposure['replaced'],'eligible_tokens':epoch_exposure['eligible'],
             'unk_embedding_norm':float(model.embedding.weight[1].detach().norm()),'seconds':time.perf_counter()-tick}
        history.append(row)
        if nmse<best:best=nmse;best_epoch=epoch+1;best_weights={k:v.detach().clone() for k,v in model.state_dict().items()}
        print(f'{experiment} seed{seed} epoch{epoch+1}: QWK={met["qwk"]:.4f} NMSE={nmse:.6f}',flush=True)
    ckpt={'weights':best_weights,'vocabulary':vocabulary,'config':config_for('H06'),'experiment':experiment,'bounds':list(bounds),
          'training':{'seed':seed,'epochs':len(batch_orders),'batch_size':16,'best_epoch':best_epoch,'history':history,
          'train_seconds':time.perf_counter()-start,'optimizer_updates':updates,'supervised_exposures':len(train)*len(batch_orders),
          'parameter_count':sum(p.numel() for p in model.parameters()),'trainable_parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad),
          'initial_backbone_sha256':initial_hash,'token_dropout_probability':probability,'token_exposures':dict(exposure),
          'actual_replacement_rate':exposure['replaced']/exposure['eligible'] if exposure['eligible'] else 0.,
          'actual_unk_training_rate':(exposure['replaced']+exposure['existing_unk'])/exposure['real_tokens'] if exposure['real_tokens'] else None,
          'repetition_pool':rep_counts,'repetition_extra_exposures':sum(usage.values()),'repetition_unique_essays':len(usage),
          'repetition_max_extra_reuse':max(usage.values(),default=0),'ranking_extra_exposures':sum(rank_usage.values()),
          'ranking_unique_essays':len(rank_usage),'ranking_max_extra_reuse':max(rank_usage.values(),default=0),
          'extra_pass_rng':'forked; separate fixed seeds; original regression stream preserved','components':list(components)}}
    return ckpt,rep_audit
