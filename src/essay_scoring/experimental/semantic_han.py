"""Prompt-specific controlled HAN ablations. Production modules stay unchanged."""
import hashlib
import json
import math
import random
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader

from essay_scoring.models.han import (HANRegressor, AttentionEncoder, _sentences, _encode,
    _collate_training, _prediction_loader, _predict, SENTENCE_BREAK)
from essay_scoring.metrics import evaluate_scores


class PoolEncoder(AttentionEncoder):
    def __init__(self,input_size,hidden_size):
        super().__init__(input_size,hidden_size)
        self.pooling='attention'
        self.context=None
        self.last_weights=None

    def forward(self,inputs,mask):
        packed=pack_padded_sequence(inputs,mask.sum(dim=1).cpu(),batch_first=True,enforce_sorted=False)
        packed_states,_=self.gru(packed)
        states,_=pad_packed_sequence(packed_states,batch_first=True,total_length=mask.size(1))
        if self.context is not None:
            residual,_=self.context['mha'](states,states,states,key_padding_mask=~mask,need_weights=False)
            states=self.context['norm'](states+self.context['dropout'](residual))
        if self.pooling=='mean':
            weights=mask.to(states.dtype)/mask.sum(dim=1,keepdim=True)
        else:
            logits=self.attention(states).squeeze(-1).masked_fill(~mask,-torch.inf)
            weights=logits.softmax(dim=1)
        self.last_weights=weights.detach()
        return (states*weights.unsqueeze(-1)).sum(dim=1)


class SemanticHAN(HANRegressor):
    def __init__(self,vocabulary_size,embedding_size=64,word_pool='attention',sentence_pool='attention',self_attention=False,coherence=False,frozen=False):
        # Same parameter construction order and default values as production.
        nn.Module.__init__(self)
        self.embedding=nn.Embedding(vocabulary_size,embedding_size,padding_idx=0)
        self.words=PoolEncoder(embedding_size,32)
        self.sentences=PoolEncoder(64,32)
        self.dropout=nn.Dropout(.2)
        self.score=nn.Linear(64,1)
        self.words.pooling=word_pool; self.sentences.pooling=sentence_pool
        for encoder in (self.words,self.sentences):
            if encoder.pooling=='mean':
                for p in encoder.attention.parameters():p.requires_grad_(False)
        if self_attention:
            self.sentences.context=nn.ModuleDict({'mha':nn.MultiheadAttention(64,4,dropout=.2,batch_first=True),
                                                 'norm':nn.LayerNorm(64),'dropout':nn.Dropout(.2)})
        self.coherence=nn.Linear(64,1) if coherence else None
        self.embedding.weight.requires_grad_(not frozen)

    def diagnostics(self,tokens):
        self.eval()
        documents=self.encode_document(tokens)
        logits=self.score(documents).squeeze(-1)
        word_mask=tokens.ne(0); sentence_mask=word_mask.any(-1)
        sentence_unk_mass=(self.words.last_weights*tokens[sentence_mask].eq(1)).sum(-1)
        mass=torch.zeros(sentence_mask.shape,device=tokens.device)
        mass[sentence_mask]=sentence_unk_mass
        direct_mass=(mass*self.sentences.last_weights).sum(-1)
        return {'unk_ratio':(tokens.eq(1).sum((1,2))/word_mask.sum((1,2))).tolist(),
                'direct_pooling_unk_mass':direct_mass.tolist(),'document_norm':documents.norm(dim=-1).tolist(),
                'regression_logit':logits.tolist(),'normalized_score':logits.sigmoid().tolist()}


def config_for(experiment,components=()):
    config={'embedding_size':64,'word_pool':'attention','sentence_pool':'attention',
            'self_attention':False,'coherence':False,'frozen':False}
    if experiment in ('H01','H03'):config['word_pool']='mean'
    if experiment in ('H02','H03'):config['sentence_pool']='mean'
    if experiment in ('H04','H05','H06'):config['embedding_size']=100
    if experiment=='H05':config['frozen']=True
    if experiment=='H08':config['self_attention']=True
    if experiment=='H09':config['coherence']=True
    if experiment=='H10':
        if len(components)<2:raise ValueError('H10 requires at least two independently justified components')
        for component in components:
            other=config_for(component)
            if component in ('H01','H03'):config['word_pool']='mean'
            if component in ('H02','H03'):config['sentence_pool']='mean'
            if component in ('H04','H05','H06'):
                config['embedding_size']=100;config['frozen']=other['frozen']
            if component=='H08':config['self_attention']=True
            if component=='H09':config['coherence']=True
    return config


def initialize(vocabulary,config,seed,matrix=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=SemanticHAN(len(vocabulary)+2,**config)
    if matrix is not None:
        with torch.no_grad():model.embedding.weight.copy_(matrix)
    with torch.no_grad():model.embedding.weight[0].zero_()
    return model


def state_hash(model,exclude_extra=False):
    digest=hashlib.sha256()
    for key,value in model.state_dict().items():
        if exclude_extra and ('context.' in key or key.startswith('coherence.')):continue
        digest.update(key.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def length_pairs(essays,bounds,seed=42,max_uses=2):
    """Greedy randomized valid edges with bounded vertex degree; no rule relaxation."""
    lengths=np.array([len(e.text.split()) for e in essays],float)
    scores=np.array([(e.score-bounds[0])/(bounds[1]-bounds[0]) for e in essays])
    denom=(lengths[:,None]+lengths[None,:])/2
    relative=np.abs(lengths[:,None]-lengths[None,:])/np.maximum(denom,1)
    mask=(relative<=.10+1e-12)&(np.abs(scores[:,None]-scores[None,:])>=.20-1e-12)
    aa,bb=np.where(np.triu(mask,k=1)); order=np.random.default_rng(seed).permutation(len(aa))
    usage=Counter();pairs=[]
    for index in order:
        a,b=int(aa[index]),int(bb[index])
        if usage[a]>=max_uses or usage[b]>=max_uses:continue
        hi,lo=(a,b) if scores[a]>scores[b] else (b,a)
        pairs.append({'high_index':hi,'low_index':lo,'high_id':essays[hi].essay_id,'low_id':essays[lo].essay_id,
                      'relative_length_difference':float(relative[a,b]),'normalized_score_difference':float(abs(scores[a]-scores[b]))})
        usage[a]+=1;usage[b]+=1
    return pairs,{'candidate_pairs':len(aa),'selected_pairs':len(pairs),'unique_essays':len(usage),
                  'max_essay_reuse':max(usage.values(),default=0),'reuse_limit':max_uses,'criteria_relaxed':False}


def disruptions(essays,seed=42):
    """Same-prompt training-only donors; no artificial holistic target is returned."""
    rng=random.Random(seed);sentences=[[s for s in SENTENCE_BREAK.split(e.text) if s.strip()] for e in essays]
    result={}
    for i,e in enumerate(essays):
        current=sentences[i]; variants=[]
        if len(current)>1:
            shuffled=current.copy();rng.shuffle(shuffled)
            if shuffled==current:shuffled=shuffled[1:]+shuffled[:1]
            if shuffled!=current:variants.append(('sentence_shuffle',' '.join(shuffled)))
        if current and len(essays)>1:
            j=rng.randrange(len(essays)-1);j+=j>=i
            if sentences[j]:
                target=rng.randrange(len(current));donor=rng.choice(sentences[j]).split();n=len(current[target].split())
                replacement=' '.join((donor*((n+len(donor)-1)//len(donor)))[:n]) if donor else current[target]
                changed=current.copy();changed[target]=replacement
                if replacement!=current[target]:variants.append(('same_prompt_sentence_replacement',' '.join(changed)))
        if variants:
            family,text=variants[i%len(variants)]
            # A raw edit beyond the 48-chunk window is invisible to the classifier.
            if text!=e.text and _sentences(text,48,64)!=_sentences(e.text,48,64):
                result[i]=(family,text)
    return result


class TracedDataset:
    def __init__(self,records):self.records=records;self.trace=[]
    def __len__(self):return len(self.records)
    def __getitem__(self,index):self.trace.append(index);return self.records[index]


def fit(train,validation,bounds,vocabulary,experiment,seed=42,epochs=5,batch_orders=None,matrix=None,pairs=None,components=()):
    cfg=config_for(experiment,components)
    ranking_enabled=experiment=='H07' or 'H07' in components
    coherence_enabled=cfg['coherence']
    encoded=[(_encode(_sentences(e.text,48,64),vocabulary),(e.score-bounds[0])/(bounds[1]-bounds[0])) for e in train]
    data=TracedDataset(encoded)
    # Construct loader before initializing model, as in production. RNG is consumed at iteration only.
    default_loader=DataLoader(data,batch_size=16,shuffle=True,collate_fn=_collate_training)
    validation_loader=_prediction_loader([e.text for e in validation],vocabulary,48,64,16)
    model=initialize(vocabulary,cfg,seed,matrix)
    initial_hash=state_hash(model,exclude_extra=True)
    embedding_hash=hashlib.sha256(model.embedding.weight.detach().numpy().tobytes()).hexdigest()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    perturb=disruptions(train,42) if coherence_enabled else {}
    aux_encoded={i:_encode(_sentences(t,48,64),vocabulary) for i,(_,t) in perturb.items()}
    history=[];orders=[];best=float('inf');best_weights=None;best_epoch=None;total_updates=0
    rank_pairs=pairs if ranking_enabled else None
    rank_exposures=Counter();perturb_exposures=0
    from essay_scoring.models.han import _pad_batch
    tick=time.perf_counter()
    for epoch in range(epochs):
        model.train();start=time.perf_counter();data.trace=[]
        loader=default_loader if batch_orders is None else DataLoader(data,batch_size=16,sampler=batch_orders[epoch],collate_fn=_collate_training)
        pair_order=np.random.default_rng(seed+epoch).permutation(len(rank_pairs)) if rank_pairs else []
        pair_cursor=0;total=reg_total=aux_total=0.;seen=0;rank_count=0
        for step,(tokens,targets) in enumerate(loader):
            optimizer.zero_grad()
            documents=model.encode_document(tokens)
            predicted=torch.sigmoid(model.score(model.dropout(documents))).squeeze(-1)
            regression=nn.functional.mse_loss(predicted,targets);extra=torch.tensor(0.)
            if rank_pairs:
                # At most four extra ranking pairs per supervised update; one use per pair/epoch.
                chosen=[rank_pairs[int(j)] for j in pair_order[pair_cursor:pair_cursor+4]];pair_cursor+=len(chosen)
                if chosen:
                    hi=[p['high_index'] for p in chosen];lo=[p['low_index'] for p in chosen]
                    values=model(_pad_batch([encoded[i][0] for i in hi+lo]));n=len(hi)
                    extra=nn.functional.relu(.10-(values[:n]-values[n:])).mean();rank_count+=n
                    rank_exposures.update(hi+lo)
            if coherence_enabled:
                indices=data.trace[-len(targets):]
                eligible=[(k,i) for k,i in enumerate(indices) if i in aux_encoded]
                if eligible:
                    modified=model.encode_document(_pad_batch([aux_encoded[i] for _,i in eligible]))
                    logits=torch.cat((model.coherence(documents[[k for k,_ in eligible]]).squeeze(-1),model.coherence(modified).squeeze(-1)))
                    labels=torch.cat((torch.ones(len(eligible)),torch.zeros(len(eligible))))
                    extra=extra+nn.functional.binary_cross_entropy_with_logits(logits,labels);perturb_exposures+=len(eligible)
            loss=regression+.10*extra
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise ValueError('Nonfinite gradient')
            optimizer.step();total_updates+=1
            n=len(targets);total+=loss.item()*n;reg_total+=regression.item()*n;aux_total+=extra.item()*n;seen+=n
        orders.append(data.trace.copy())
        prediction=_predict(model,validation_loader,torch.device('cpu'),bounds)
        metrics=evaluate_scores([e.score for e in validation],prediction,bounds);nmse=metrics['mse']/(bounds[1]-bounds[0])**2
        history.append({'epoch':epoch+1,'total_loss':total/seen,'score_normalized_mse':reg_total/seen,'auxiliary_loss':aux_total/seen,
                        'validation_mse':metrics['mse'],'validation_nmse':nmse,'validation_qwk':metrics['qwk'],
                        'ranking_pairs_used':rank_count,'seconds':time.perf_counter()-start})
        if nmse<best:best=nmse;best_epoch=epoch+1;best_weights={k:v.detach().clone() for k,v in model.state_dict().items()}
        print(f'{experiment} seed{seed} epoch{epoch+1}: QWK={metrics["qwk"]}, NMSE={nmse:.6f}',flush=True)
    ckpt={'weights':best_weights,'vocabulary':vocabulary,'config':cfg,'experiment':experiment,'components':list(components),'bounds':list(bounds),
          'training':{'seed':seed,'epochs':epochs,'batch_size':16,'best_epoch':best_epoch,'history':history,
                      'train_seconds':time.perf_counter()-tick,'optimizer_updates':total_updates,'supervised_exposures':len(train)*epochs,
                      'rank_pair_exposures':sum(rank_exposures.values()),'rank_unique_essay_coverage':len(rank_exposures),'rank_max_essay_extra_exposures':max(rank_exposures.values(),default=0),
                      'perturbation_exposures':perturb_exposures,'perturbation_available':len(perturb),
                      'perturbation_family_counts':dict(Counter(family for family,_ in perturb.values())),
                      'initial_backbone_sha256':initial_hash,'initial_embedding_sha256':embedding_hash,
                      'parameter_count':sum(p.numel() for p in model.parameters()),'trainable_parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad)}}
    return ckpt,orders


def restore(checkpoint):
    model=SemanticHAN(len(checkpoint['vocabulary'])+2,**checkpoint['config'])
    model.load_state_dict(checkpoint['weights']);model.eval();return model


def predict(model,vocabulary,texts,bounds,batch_size=16):
    return _predict(model,_prediction_loader(texts,vocabulary,48,64,batch_size),torch.device('cpu'),bounds)
