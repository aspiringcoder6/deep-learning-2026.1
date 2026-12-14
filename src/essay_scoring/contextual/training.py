"""Two-stage contextual AES training; held-out test data is never opened.

The validate-only and dry-run paths DO NOT create an optimizer or train models.
Run-local metadata, portable best weights and resumable last checkpoints are
kept separate from the legacy application bundle.
"""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import torch

from .schema import PreparedBundle, sha256_file
from .inputs import ContextCollator, InputConfig
from .model import ContextualAES, ModelConfig, FrozenFeatureCache, encoder_weight_hash
from .objectives import document_loss, span_loss, pair_loss, class_weights
from .schedule import TrainingData, make_schedule, describe_schedule, validation_span_sample
from .evaluation import evaluate_documents, evaluate_spans

PROJECT=Path(__file__).resolve().parents[3]
RUN_VERSION=1
STAGES=("pretrain","finetune")

def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf8",newline="\n") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write("\n")
    os.replace(tmp,path)

def atomic_predictions(path,rows):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf8",newline="\n") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    os.replace(tmp,path)

def atomic_save(path,state):
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(state,tmp);os.replace(tmp,path)

def read_json(path):return json.loads(Path(path).read_text(encoding="utf8"))

def code_fingerprint():
    return canonical_hash({p.name:sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))})

def make_parser():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--prepared",type=Path,default=PROJECT/"data/processed/contextual-v1",help="Verified, prepared train/validation data")
    p.add_argument("--config",type=Path,default=PROJECT/"configs/contextual-training-v1.json")
    p.add_argument("--preset",choices=("laptop","nli-frozen","gpu"),default="laptop")
    p.add_argument("--out",type=Path,help="New run directory; defaults to outputs/contextual-aes-<preset>-v1")
    p.add_argument("--stage",choices=("all",*STAGES),default="all")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--validate-only",action="store_true",help="Verify hashes, all labels/offsets and schedule; no model download")
    mode.add_argument("--dry-run",action="store_true",help="Download/load encoder and run small FORWARD-ONLY smoke test; no optimization or checkpoints")
    p.add_argument("--resume",action="store_true",help="Resume same immutable run settings from last checkpoint")
    p.add_argument("--encoder",help="Hugging Face model ID or local snapshot directory with safetensors")
    p.add_argument("--encoder-revision",help="Pin a Hugging Face model commit")
    p.add_argument("--local-files-only",action="store_true")
    p.add_argument("--device",default="auto",help="auto, cpu, cuda, cuda:0, or mps")
    p.add_argument("--precision",choices=("auto","fp32","fp16","bf16"),default="auto")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--threads",type=int,default=min(8,os.cpu_count() or 1))
    for name in ("pretrain_epochs","finetune_epochs","pretrain_unfreeze_last","finetune_unfreeze_last",
                 "doc_batch","span_batch","pair_batch","accum","span_per_epoch","pairs_per_epoch",
                 "target_span_replay","target_doc_replay","span_val_limit"):
        p.add_argument("--"+name.replace("_","-"),type=int)
    for name in ("max_sequence","essay_tokens","overlap","max_chunks","source_tokens","source_top_k"):
        p.add_argument("--"+name.replace("_","-"),type=int)
    p.add_argument("--encoder-microbatch",type=int)
    p.add_argument("--lr-heads",type=float);p.add_argument("--lr-encoder",type=float)
    p.add_argument("--cache-frozen",action=argparse.BooleanOptionalAction,default=None)
    p.add_argument("--gradient-checkpointing",action=argparse.BooleanOptionalAction,default=None)
    p.add_argument("--warmup-ratio",type=float,default=.06)
    p.add_argument("--max-grad-norm",type=float,default=1.)
    p.add_argument("--save-every",type=int,default=1000,help="Save last at this many optimizer-update groups (0: epoch-only)")
    p.add_argument("--log-every",type=int,default=100)
    return p

def load_settings(args):
    config=read_json(args.config);settings=deepcopy(config["presets"][args.preset]);losses=deepcopy(config["losses"])
    for k in settings:
        if k not in ("input","model") and getattr(args,k,None) is not None:settings[k]=getattr(args,k)
    for k in settings["input"]:
        if getattr(args,k,None) is not None:settings["input"][k]=getattr(args,k)
    if args.encoder_microbatch is not None:settings["model"]["encoder_microbatch"]=args.encoder_microbatch
    settings["model"]["max_chunks"]=settings["input"]["max_chunks"]
    for k in ("pretrain_epochs","finetune_epochs","doc_batch","span_batch","pair_batch","accum"):
        if settings[k]<1:raise ValueError(f"{k} must be positive")
    for k in ("span_per_epoch","pairs_per_epoch","target_span_replay","target_doc_replay","span_val_limit"):
        if settings[k]<0:raise ValueError(f"{k} cannot be negative")
    for k in ("pretrain_unfreeze_last","finetune_unfreeze_last"):
        if settings[k]<-1:raise ValueError(f"{k}: choose -1, 0, or a positive layer count")
    for k in ("lr_heads","lr_encoder"):
        if settings[k]<=0 or not math.isfinite(settings[k]):raise ValueError(f"Invalid {k}")
    if not 0<=args.warmup_ratio<1 or args.max_grad_norm<=0 or args.save_every<0 or args.log_every<1 or args.threads<1:
        raise ValueError("Invalid training runtime settings")
    if settings["span_val_limit"] and settings["span_val_limit"]<30:raise ValueError("Use all passage validation labels or at least 30")
    InputConfig(**settings["input"]);ModelConfig(**settings["model"])
    for k,v in losses.items():
        if not math.isfinite(v) or v<0:raise ValueError(f"Invalid loss weight {k}")
    if losses["ordinal_weight"]>1:raise ValueError("ordinal_weight must not exceed one")
    return settings,losses

def choose_device(name,requested_precision):
    if name=="auto":
        name="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device=torch.device(name)
    if device.type not in ("cuda","cpu","mps"):raise ValueError("Unsupported device")
    if device.type=="cuda":
        if not torch.cuda.is_available():raise RuntimeError("CUDA is unavailable in this PyTorch installation. Install a CUDA-enabled wheel or use --device cpu.")
        torch.cuda.set_device(device if device.index is not None else 0)
        device=torch.device("cuda",torch.cuda.current_device())
    elif device.type=="mps" and not torch.backends.mps.is_available():raise RuntimeError("MPS is unavailable")
    precision=requested_precision
    if precision=="auto":
        precision=("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type=="cuda" else "fp32"
    if precision!="fp32" and device.type!="cuda":raise ValueError("This runner supports mixed precision on CUDA only; choose fp32 on CPU/MPS")
    if precision=="bf16" and not torch.cuda.is_bf16_supported():raise ValueError("GPU has no supported bfloat16; choose fp16 or fp32")
    return device,precision

def amp_factory(device,precision):
    if precision=="fp32":return nullcontext
    dtype=torch.bfloat16 if precision=="bf16" else torch.float16
    return lambda:torch.autocast(device_type=device.type,dtype=dtype)

def seed_everything(seed):
    random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def rng_state(device):
    return {"python":random.getstate(),"torch":torch.get_rng_state(),
            "cuda":torch.cuda.get_rng_state(device) if device.type=="cuda" else None}

def restore_rng(state,device):
    random.setstate(state["python"]);torch.set_rng_state(state["torch"])
    if device.type=="cuda" and state["cuda"] is not None:torch.cuda.set_rng_state(state["cuda"],device)

def identity_for(args,bundle,settings,losses,device,precision):
    return {"run_version":RUN_VERSION,"prepared_manifest_sha256":bundle.manifest_sha256,
            "code_sha256":code_fingerprint(),"preset":args.preset,"settings":settings,"losses":losses,
            "seed":args.seed,"device_type":device.type,"precision":precision,"threads":args.threads,
            "torch_version":str(torch.__version__),"warmup_ratio":args.warmup_ratio,"max_grad_norm":args.max_grad_norm,
            "gradient_checkpointing":args.gradient_checkpointing if args.gradient_checkpointing is not None else args.preset=="gpu"}

def local_hashes(directory):
    return {p.relative_to(directory).as_posix():sha256_file(p) for p in sorted(directory.rglob("*")) if p.is_file()}

def verify_resource_files(run,meta):
    for name in ("tokenizer","encoder_config"):
        if local_hashes(run/name)!=meta["resources"][name]:raise ValueError(f"Saved {name} resources changed")
    for name in ("contexts.json","length_stats.json"):
        if sha256_file(run/name)!=meta["resources"][name]:raise ValueError(f"Saved resource changed: {name}")

def check_tokenizer_config(encoder,tokenizer,settings):
    if not tokenizer.is_fast:raise ValueError("The tokenizer must provide FAST offsets")
    max_seq=settings["input"]["max_sequence"]
    model_max=getattr(encoder.config,"max_position_embeddings",None)
    if model_max and max_seq>model_max:raise ValueError(f"Sequence length {max_seq} exceeds encoder limit {model_max}")
    tok_max=tokenizer.model_max_length
    if tok_max and tok_max<1000000 and max_seq>tok_max:raise ValueError(f"Sequence length {max_seq} exceeds tokenizer limit {tok_max}")

def load_resources(args,run,bundle,settings,identity,*,dry=False):
    try:
        from transformers import AutoModel,AutoTokenizer,AutoConfig
    except ImportError as e:
        raise RuntimeError("Install requirements-contextual.txt in a compatible Python environment before training.") from e
    purpose="dry-run" if dry else "resume" if args.resume else "new run"
    print(f"Loading contextual encoder/tokenizer ({purpose}): {settings['encoder']}",flush=True)
    if args.resume and not dry:
        meta=read_json(run/"run_config.json")
        if meta["identity"]!=identity:
            changed=[k for k in identity if meta["identity"].get(k)!=identity[k]]
            raise ValueError(f"Resume settings/data/code changed: {changed}. Use the original flags/environment or create a new run.")
        if meta["run_id"]!=canonical_hash(identity):raise ValueError("Run identity mismatch")
        if meta["initialization"]["transformers_version"]!=__import__("transformers").__version__:
            raise ValueError("Transformers version changed; use the version recorded in run_config.json.")
        verify_resource_files(run,meta)
        tokenizer=AutoTokenizer.from_pretrained(run/"tokenizer",use_fast=True,local_files_only=True,trust_remote_code=False)
        has_checkpoint=any((run/s/f).is_file() for s in STAGES for f in ("last.pt","best.pt"))
        if has_checkpoint:
            config=AutoConfig.from_pretrained(run/"encoder_config",local_files_only=True,trust_remote_code=False)
            # Base weights are already in the checkpoint; no network necessary.
            encoder=AutoModel.from_config(config,trust_remote_code=False)
        else:
            encoder=AutoModel.from_pretrained(settings["encoder"],revision=meta["initialization"]["resolved_revision"],
                                              local_files_only=args.local_files_only,use_safetensors=True,trust_remote_code=False)
            if encoder_weight_hash(encoder)!=meta["initialization"]["base_weight_sha256"]:
                raise ValueError("Base weights changed after the run was initialized")
    else:
        kwargs={"local_files_only":args.local_files_only,"trust_remote_code":False,"revision":settings["encoder_revision"]}
        tokenizer=AutoTokenizer.from_pretrained(settings["encoder"],use_fast=True,**kwargs)
        encoder=AutoModel.from_pretrained(settings["encoder"],use_safetensors=True,**kwargs)
        check_tokenizer_config(encoder,tokenizer,settings)
        if not dry:
            # Do not create a run folder unless the required model/tokenizer loaded successfully.
            run.mkdir(parents=True,exist_ok=False)
            tokenizer.save_pretrained(run/"tokenizer")
            encoder.config.save_pretrained(run/"encoder_config")
            for name in ("contexts.json","length_stats.json","manifest.json"):
                shutil.copyfile(bundle.root/name,run/name)
            meta={"identity":identity,"run_id":canonical_hash(identity),
                  "initialization":{"encoder":settings["encoder"],"resolved_revision":getattr(encoder.config,"_commit_hash",None) or settings["encoder_revision"],
                                    "base_weight_sha256":encoder_weight_hash(encoder),
                                    "transformers_version":__import__("transformers").__version__},
                  "resources":{name:local_hashes(run/name) for name in ("tokenizer","encoder_config")},
                  "scope":"Validation-only selection; not an application release"}
            for name in ("contexts.json","length_stats.json"):meta["resources"][name]=sha256_file(run/name)
            atomic_json(run/"run_config.json",meta)
        else:meta=None
    check_tokenizer_config(encoder,tokenizer,settings)
    return ContextualAES(encoder,ModelConfig(**settings["model"])),tokenizer,meta

def tune_encoder(model,layers,checkpointing):
    model.configure_encoder(layers)
    if hasattr(model.encoder,"gradient_checkpointing_disable"):model.encoder.gradient_checkpointing_disable()
    if checkpointing and not model.encoder_frozen:
        if not getattr(model.encoder,"supports_gradient_checkpointing",False):
            raise ValueError("Selected encoder does not support gradient checkpointing; try --no-gradient-checkpointing.")
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})

def make_cache(model,run,identity,settings,device,precision):
    if not model.encoder_frozen or not settings["cache_frozen"]:return None
    key=canonical_hash({"run":identity,"encoder":encoder_weight_hash(model.encoder),
                        "precision":precision,"device":device.type,"cache_version":1})
    return FrozenFeatureCache(run/"frozen_features"/(key+".sqlite"),key,model.raw_dim)

def make_optimizer(model,settings):
    encoder=[];heads=[]
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        (encoder if name.startswith("encoder.") else heads).append(p)
    groups=[{"params":heads,"lr":settings["lr_heads"],"name":"heads"}]
    if encoder:groups.append({"params":encoder,"lr":settings["lr_encoder"],"name":"encoder"})
    return torch.optim.AdamW(groups,weight_decay=settings["weight_decay"])

def make_scheduler(optimizer,total,warmup_ratio):
    warmup=max(0,int(total*warmup_ratio))
    def factor(step):
        if step<warmup:return max(1,step+1)/max(1,warmup)
        progress=min(1.,max(0.,(step-warmup)/max(1,total-warmup)))
        return .05+.95*(1+math.cos(math.pi*progress))/2
    return torch.optim.lr_scheduler.LambdaLR(optimizer,factor)

def task_loss(model,collator,task,data,losses,weights,cache):
    name,items=task.task,task.items
    if name.endswith("documents"):
        batch=collator.documents(items);out=model.documents(batch,cache)
        loss,components=document_loss(out,batch,trait_weight=losses["trait_weight"],
                                      ordinal_weight=losses["ordinal_weight"],human_signal_weight=losses["human_signal_weight"])
        if name=="replay_documents":loss=losses["replay_doc_weight"]*loss
    elif name.endswith("spans"):
        batch=collator.spans(items);out=model.spans(batch,cache)
        loss,components=span_loss(out,batch,weights,role_weight=losses["role_weight"])
        loss=loss*(losses["replay_span_weight"] if name=="replay_spans" else losses["stage_span_weight"])
    elif name.endswith("pairs"):
        batch=collator.pairs(items,data.target_index if name=="target_pairs" else data.external_index)
        out=model.documents(batch,cache)
        loss,components=pair_loss(out,batch,rank_weight=losses["rank_weight"],signal_weight=losses["weak_signal_weight"])
    else:raise ValueError(f"Unknown minibatch {name}")
    return loss,components

def eval_epoch(model,collator,data,settings,stage,cache,amp,span_refs):
    if stage=="pretrain":
        docs=data.external_validation;rank_pairs=()
    else:
        docs=data.target_validation;rank_pairs=data.validation_pairs
    doc_metrics,predictions=evaluate_documents(model,collator,docs,settings["doc_batch"],cache,amp,rank_pairs)
    spans=evaluate_spans(model,collator,span_refs,settings["span_batch"],cache,amp)
    result={"document":doc_metrics,"passage":spans,"scope":"prepared validation only",
            "passage_validation_limit":settings["span_val_limit"]}
    span_f1=spans["effectiveness"]["macro_f1"];nmse=doc_metrics["macro"]["nmse"]
    if stage=="pretrain":
        criterion=nmse+.03*(1-span_f1)
    else:
        rank=doc_metrics["higher_score_shorter_accuracy"];trait=doc_metrics["trait_normalized_mae"]
        if rank is None or trait is None:raise ValueError("Target validation requires real human rank pairs and traits")
        criterion=nmse+.015*(1-rank)+.01*trait+.01*(1-span_f1)
    result["selection_value"]=float(criterion)
    if not math.isfinite(criterion):raise RuntimeError("Non-finite validation criterion")
    return result,predictions

def load_checkpoint(path,run_id,stage,kind):
    state=torch.load(path,map_location="cpu",weights_only=True)
    if (state.get("version"),state.get("run_id"),state.get("stage"),state.get("kind"))!=(RUN_VERSION,run_id,stage,kind):
        raise ValueError(f"Incompatible {kind} checkpoint: {path}")
    return state

def verified_best(run,run_id,stage,*,require_complete=True):
    folder=run/stage
    if require_complete and not (folder/"complete.json").is_file():raise ValueError(f"{stage} is not complete")
    meta=read_json(folder/"best.json");path=folder/"best.pt"
    if meta["run_id"]!=run_id or meta["stage"]!=stage or sha256_file(path)!=meta["checkpoint_sha256"]:
        raise ValueError(f"{stage} best checkpoint failed integrity verification")
    if require_complete:
        done=read_json(folder/"complete.json")
        if done["run_id"]!=run_id or done["best_checkpoint_sha256"]!=meta["checkpoint_sha256"]:
            raise ValueError("Completed stage fingerprint differs")
    return load_checkpoint(path,run_id,stage,"best"),meta

def tally(running,task,loss,components):
    m=running.setdefault(task,{"batches":0,"loss":0.})
    m["batches"]+=1;m["loss"]+=float(loss.detach().cpu())
    for k,v in components.items():m[k]=m.get(k,0.)+float(v.detach().cpu())

def summarized(running):
    return {name:{"batches":m["batches"],**{k:v/m["batches"] for k,v in m.items() if k!="batches"}}
            for name,m in running.items()}

def gradient_step(model,optimizer,scaler,settings,args,group,collator,data,losses,weights,cache,amp,running):
    optimizer.zero_grad(set_to_none=True)
    for task in group:
        with amp():
            loss,components=task_loss(model,collator,task,data,losses,weights,cache)
        if not torch.isfinite(loss):raise RuntimeError(f"Non-finite {task.task} loss; use fp32/bf16 or reduce learning rate in a new run.")
        # TaskBatch contains a mutable list, so it cannot be a dict key.
        # Aggregate (and checkpoint) metrics by the stable task-name string.
        tally(running,task.task,loss,components)
        scaler.scale(loss/len(group)).backward()
    scaler.unscale_(optimizer)
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],args.max_grad_norm,
                                        error_if_nonfinite=not scaler.is_enabled())
    old_scale=scaler.get_scale();scaler.step(optimizer);scaler.update()
    skipped=scaler.is_enabled() and scaler.get_scale()<old_scale
    optimizer.zero_grad(set_to_none=True)
    return skipped,float(norm.detach().cpu())

def train_stage(args,stage,model,collator,data,settings,losses,meta,run,device,precision,plans):
    folder=run/stage;folder.mkdir(parents=True,exist_ok=True)
    run_id=meta["run_id"];identity=meta["identity"]
    if (folder/"complete.json").exists():
        state,best=verified_best(run,run_id,stage)
        model.load_state_dict(state["model"],strict=True)
        print(f"{stage}: already complete; best validation criterion {best['selection_value']:.6f}",flush=True)
        return best
    last_path=folder/"last.pt"
    if last_path.exists():
        state=load_checkpoint(last_path,run_id,stage,"last")
        model.load_state_dict(state["model"],strict=True)
    else:
        state=None
        if stage=="finetune":
            pretrain,_=verified_best(run,run_id,"pretrain");model.load_state_dict(pretrain["model"],strict=True)
            del pretrain
        # Stage initialization independent of the preceding stage's stopping epoch.
        seed_everything(args.seed+(0 if stage=="pretrain" else 827))
    tune_encoder(model,settings[stage+"_unfreeze_last"],identity["gradient_checkpointing"])
    model.to(device)
    optimizer=make_optimizer(model,settings)
    scheduler=make_scheduler(optimizer,plans["planned_optimizer_steps"],args.warmup_ratio)
    scaler=torch.amp.GradScaler("cuda",enabled=precision=="fp16")
    amp=amp_factory(device,precision)
    weights=class_weights(data.external_train)
    cache=make_cache(model,run,identity,settings,device,precision)
    span_refs=validation_span_sample(data,settings["span_val_limit"],args.seed)
    if state is not None:
        optimizer.load_state_dict(state["optimizer"]);scheduler.load_state_dict(state["scheduler"]);scaler.load_state_dict(state["scaler"])
        epoch,cursor,global_step=state["epoch"],state["cursor"],state["global_step"]
        history=state["history"];best_value=state["best_value"];running=state["running"]
        skipped_steps=state["skipped_steps"];restore_rng(state["rng"],device);del state
    else:
        epoch=cursor=global_step=skipped_steps=0;history=[];best_value=None;running={}
    print(f"{stage}: trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}; "
          f"epochs={plans['epochs']}; batches/epoch={plans['batches_per_epoch']:,}; "
          f"optimizer groups/epoch={plans['optimizer_steps_per_epoch']:,}; resume epoch={epoch+1} batch={cursor}",flush=True)
    def save_last():
        atomic_save(last_path,{"version":RUN_VERSION,"run_id":run_id,"stage":stage,"kind":"last",
            "model":model.state_dict(),"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),
            "epoch":epoch,"cursor":cursor,"global_step":global_step,"history":history,"running":running,
            "best_value":best_value,"skipped_steps":skipped_steps,"rng":rng_state(device)})
    started=time.monotonic()
    try:
        # All checkpoints are taken at complete accumulation boundaries.
        while epoch<plans["epochs"]:
            schedule=make_schedule(data,settings,stage,epoch,args.seed)
            if not 0<=cursor<=len(schedule) or (cursor<len(schedule) and cursor%settings["accum"]):
                raise ValueError("Resume cursor is not at an accumulation boundary")
            model.train()
            while cursor<len(schedule):
                group=schedule[cursor:cursor+settings["accum"]]
                skipped,norm=gradient_step(model,optimizer,scaler,settings,args,group,collator,data,losses,weights,cache,amp,running)
                skipped_steps+=int(skipped)
                if not skipped:scheduler.step()
                cursor+=len(group);global_step+=1
                if global_step%args.log_every==0 or cursor==len(schedule):
                    m=summarized(running)
                    print(f"{stage} epoch {epoch+1}/{plans['epochs']} batch {cursor}/{len(schedule)} "
                          f"step {global_step}, elapsed={(time.monotonic()-started)/60:.1f}m "
                          f"loss={{{', '.join(k+':'+format(v['loss'],'.4f') for k,v in m.items())}}} "
                          f"lr={optimizer.param_groups[0]['lr']:.3g} skipped={skipped_steps}"
                          +(f" cache hits={cache.hits:,} misses={cache.misses:,}" if cache else ""),flush=True)
                if (args.save_every and global_step%args.save_every==0) or cursor==len(schedule):save_last()
            print(f"{stage} epoch {epoch+1}: evaluating validation documents and human-labeled passages...",flush=True)
            val,predictions=eval_epoch(model,collator,data,settings,stage,cache,amp,span_refs)
            criterion=val["selection_value"]
            entry={"epoch":epoch+1,"global_step":global_step,"train_mean_loss":summarized(running),"validation":val}
            history.append(entry)
            if best_value is None or criterion<best_value-1e-12:
                best_path=folder/"best.pt"
                atomic_save(best_path,{"version":RUN_VERSION,"run_id":run_id,"stage":stage,"kind":"best",
                                       "epoch":epoch+1,"model":model.state_dict()})
                atomic_predictions(folder/"best_validation_predictions.jsonl",predictions)
                atomic_json(folder/"best.json",{"run_id":run_id,"stage":stage,"epoch":epoch+1,"selection_value":criterion,
                                                "checkpoint_sha256":sha256_file(best_path),"metrics":val})
                best_value=criterion
            macro=val["document"]["macro"]
            print(f"{stage} epoch {epoch+1}: validation macro QWK={macro['qwk']} NMSE={macro['nmse']:.6f} "
                  f"passage F1={val['passage']['effectiveness']['macro_f1']:.4f} selection={criterion:.6f}",flush=True)
            epoch+=1;cursor=0;running={}
            atomic_json(folder/"history.json",history);save_last()
        state,best=verified_best(run,run_id,stage,require_complete=False)
        model.load_state_dict(state["model"],strict=True)
        atomic_json(folder/"complete.json",{"run_id":run_id,"stage":stage,"epochs_completed":epoch,
                                           "best_checkpoint_sha256":best["checkpoint_sha256"],
                                           "best_epoch":best["epoch"],"best_selection_value":best_value,
                                           "optimizer_groups":global_step,"skipped_optimizer_groups":skipped_steps,
                                           "scope":"validation-selected checkpoint; original held-out set not evaluated"})
        return best
    finally:
        if cache:cache.close()

@torch.no_grad()
def dry_run(args,model,tokenizer,bundle,data,settings,losses,device,precision):
    collator=ContextCollator(tokenizer,bundle.contexts,bundle.length_stats,InputConfig(**settings["input"]))
    model.to(device);model.eval()
    requested=(settings["pretrain_unfreeze_last"],settings["finetune_unfreeze_last"])
    layers=-1 if -1 in requested else max(requested)
    model.configure_encoder(layers)
    from .schedule import TaskBatch
    tasks=[TaskBatch("external_documents",data.external_train[:2]),
           TaskBatch("external_spans",data.train_spans[:min(3,settings["span_batch"])]),
           TaskBatch("external_pairs",data.external_pairs[:1]),
           TaskBatch("target_documents",[next(r for r in data.target_train if r["essay_set"]==3),
                                        next(r for r in data.target_train if r["essay_set"]==8)]),
           TaskBatch("target_pairs",data.target_pairs[:1])]
    weights=class_weights(data.external_train);amp=amp_factory(device,precision)
    for task in tasks:
        with amp():loss,parts=task_loss(model,collator,task,data,losses,weights,None)
        if not torch.isfinite(loss):raise RuntimeError(f"Non-finite dry-run loss for {task.task}")
        print(f"FORWARD PASS {task.task}: shape/loss checks OK",flush=True)
    if device.type=="cuda":print(f"Peak CUDA forward allocation: {torch.cuda.max_memory_allocated(device)/1024**2:.0f} MiB")
    print("DRY RUN PASS: no optimizer, parameter update or checkpoint. Forward-only memory is not training peak.",flush=True)

def main(argv=None):
    args=make_parser().parse_args(argv)
    if args.resume and (args.validate_only or args.dry_run):raise ValueError("--resume is for actual training only")
    settings,losses=load_settings(args)
    stages=STAGES if args.stage=="all" else (args.stage,)
    bundle=PreparedBundle(args.prepared)
    audit=bundle.validate()
    data=TrainingData(bundle)
    plans={stage:describe_schedule(data,settings,stage,args.seed) for stage in stages}
    print(json.dumps({"data_validation":"PASS","prepared_manifest_sha256":bundle.manifest_sha256,
                      "preset":args.preset,"counts":audit,"planned_schedule":plans},indent=2),flush=True)
    if args.validate_only:
        print("VALIDATION PASS: no encoder download, optimizer or training.",flush=True);return
    torch.set_num_threads(args.threads)
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    device,precision=choose_device(args.device,args.precision)
    if device.type=="cpu":print("WARNING: CPU training can be very slow. For CUDA, install a CUDA-enabled PyTorch wheel.",flush=True)
    if device.type=="cuda":torch.set_float32_matmul_precision("high")
    seed_everything(args.seed)
    identity=identity_for(args,bundle,settings,losses,device,precision)
    run=(args.out or PROJECT/"outputs"/f"contextual-aes-{args.preset}-v1").resolve()
    if not args.dry_run:
        if args.resume:
            if not (run/"run_config.json").is_file():raise FileNotFoundError("No initialized run to resume")
        elif run.exists():raise FileExistsError(f"Run directory already exists: {run}. Use --resume or a new --out.")
        if args.stage=="finetune" and (not args.resume or not (run/"pretrain"/"complete.json").is_file()):
            raise ValueError("Finetune requires a completed pretrain stage in an existing run; use --stage all or --resume --stage finetune.")
    model,tokenizer,meta=load_resources(args,run,bundle,settings,identity,dry=args.dry_run)
    print(f"Device={device}, precision={precision}, encoder={settings['encoder']}",flush=True)
    if args.dry_run:
        dry_run(args,model,tokenizer,bundle,data,settings,losses,device,precision);return
    collator=ContextCollator(tokenizer,bundle.contexts,bundle.length_stats,InputConfig(**settings["input"]))
    results={}
    try:
        for stage in stages:
            results[stage]=train_stage(args,stage,model,collator,data,settings,losses,meta,run,device,precision,plans[stage])
    except KeyboardInterrupt:
        print("\nInterrupted. Existing completed checkpoint boundary is preserved. Repeat the same command with --resume.",file=sys.stderr)
        raise SystemExit(130)
    except torch.OutOfMemoryError as e:
        print("Out of memory. Start a NEW run with smaller --doc-batch/--span-batch/--pair-batch, "
              "--encoder-microbatch or --essay-tokens/--max-chunks; use --preset laptop or freeze more encoder layers. "
              "An interrupted existing run can resume with its original settings.",file=sys.stderr)
        raise
    print("Requested training stage(s) complete; validation-selected checkpoints:",flush=True)
    for stage,best in results.items():print(f"{stage}: {run/stage/'best.pt'} (epoch {best['epoch']})")
    print("Held-out original test and legacy app were not used or modified.",flush=True)

if __name__=="__main__":main()
