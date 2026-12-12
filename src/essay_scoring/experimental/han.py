"""Controlled HAN experiments using the unchanged production architecture/helpers."""
import math
import random
import time
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from essay_scoring.models.han import HANRegressor, _sentences, _encode, _collate_training, _prediction_loader, _predict
from essay_scoring.metrics import evaluate_scores


def vocabulary_for(train, max_chunks=48):
    counts = Counter(w for e in train for sentence in _sentences(e.text,max_chunks,64) for w in sentence)
    return {w:i for i,(w,_) in enumerate(counts.most_common(30_000),2)}


def truncation(essays,max_chunks):
    lengths = [[len(sentence) for sentence in _sentences(e.text,10**9,64)] for e in essays]
    return {'samples':len(essays),'truncated_essays':sum(len(x)>max_chunks for x in lengths),
            'discarded_tokens':sum(sum(x[max_chunks:]) for x in lengths),'total_tokens':sum(map(sum,lengths))}


class EarlyStopping:
    """Patience uses min_delta; checkpoint selection always restores the true minimum."""
    def __init__(self,patience=3,min_delta=0.0001):
        self.patience,self.min_delta=patience,min_delta
        self.reference=float('inf'); self.wait=0

    def update(self,value):
        if self.reference-value >= self.min_delta:
            self.reference=value; self.wait=0
        else:
            self.wait+=1
        return self.wait>=self.patience


def fit_experimental_han(train,validation,bounds,*,vocabulary,seed=42,max_chunks=48,epochs=5,patience=None,min_delta=0.0001,batch_size=16):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    low,high=bounds; width=high-low
    encoded=[(_encode(_sentences(e.text,max_chunks,64),vocabulary),(e.score-low)/width) for e in train]
    loader=DataLoader(encoded,batch_size=batch_size,shuffle=True,collate_fn=_collate_training)
    validation_loader=_prediction_loader([e.text for e in validation],vocabulary,max_chunks,64,batch_size)
    model=HANRegressor(len(vocabulary)+2)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    loss_fn=nn.MSELoss(); history=[]; best=float('inf'); best_weights=None; best_epoch=None
    stop=EarlyStopping(patience,min_delta) if patience else None
    started=time.perf_counter()
    for epoch in range(1,epochs+1):
        tick=time.perf_counter(); model.train(); total=0.
        for tokens,targets in loader:
            optimizer.zero_grad(); output=model(tokens); loss=loss_fn(output,targets)
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite gradient')
            optimizer.step(); total+=loss.item()*len(targets)
        predicted=_predict(model,validation_loader,torch.device('cpu'),bounds)
        met=evaluate_scores([e.score for e in validation],predicted,bounds)
        nmse=met['mse']/width**2
        if not math.isfinite(nmse): raise ValueError('Nonfinite validation MSE')
        history.append({'epoch':epoch,'train_normalized_mse':total/len(train),'validation_normalized_mse':nmse,
                        'validation_mse':met['mse'],'validation_qwk':met['qwk'],'seconds':time.perf_counter()-tick})
        if nmse<best:
            best=nmse; best_epoch=epoch; best_weights={k:v.detach().clone() for k,v in model.state_dict().items()}
        print(f'HAN chunks={max_chunks} seed={seed} epoch={epoch}: val NMSE={nmse:.6f}, QWK={met["qwk"]}',flush=True)
        if stop and stop.update(nmse): break
    return {'weights':best_weights,'vocabulary':vocabulary,'max_sentences':max_chunks,'max_words':64,
            'model_config':{'embedding_size':64,'hidden_size':32},'score_bounds':list(bounds),
            'training':{'seed':seed,'epochs':len(history),'max_epochs':epochs,'batch_size':batch_size,'best_epoch':best_epoch,
                        'history':history,'seconds':time.perf_counter()-started,'patience':patience,'min_delta':min_delta,
                        'optimizer':'AdamW','learning_rate':.001,'weight_decay':.01,'dropout':.2,'loss':'normalized MSE',
                        'device':'cpu','torch_num_threads':torch.get_num_threads(),'vocabulary_policy':'fixed train48 vocabulary'}}


def training_smoke(train,bounds,vocabulary,max_chunks=96,batches=3):
    """Representative long training examples; weights are discarded."""
    torch.manual_seed(42)
    selected=sorted(train,key=lambda e:len(_sentences(e.text,10**9,64)),reverse=True)[:16*batches]
    low,high=bounds
    data=[(_encode(_sentences(e.text,max_chunks,64),vocabulary),(e.score-low)/(high-low)) for e in selected]
    model=HANRegressor(len(vocabulary)+2); optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    times=[]
    for x,y in DataLoader(data,batch_size=16,collate_fn=_collate_training):
        tick=time.perf_counter(); optimizer.zero_grad(); loss=nn.functional.mse_loss(model(x),y)
        loss.backward(); optimizer.step()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        times.append(time.perf_counter()-tick)
    return {'max_chunks':max_chunks,'batch_size':16,'longest_train_essays':True,'batch_seconds':times,'finite_forward_backward':True}
