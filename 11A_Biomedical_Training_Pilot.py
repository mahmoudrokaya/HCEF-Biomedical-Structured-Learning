"""Phase 11A: validation-only pilot. No test scoring; no dataset downloads."""
import argparse, csv, hashlib, importlib.util, json, math, os, random, time, traceback
from datetime import datetime, timezone
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
import torchvision
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    balanced_accuracy_score, f1_score, confusion_matrix)

ROOT = Path(r'D:\48\481\New Papers\HCEF\Final_Paper\Biomedical\Experiments')
RUN10B = '20261217T060729_157026Z'
RUN09B = '20261217T012006_336726Z'
H10B = '3e59273dd4d12740b543e93c3a033ca0ccc9e22a33929bee779750e21abaa34b'
H10 = 'e1421f77724734bf4bba53cdb54de9bceeea02701ddcc29c9e9e26453316c082'
PILOT = ['A6','B1','B2','B3','B4']
DATASETS = ['pathmnist','organamnist','pneumoniamnist']

def need(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def load_module(p,h,name):
    need(sha(p)==h or hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==h,
         f'Source mismatch: {p}')
    spec=importlib.util.spec_from_file_location(name,p)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def readj(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def readc(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def writej(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8'); os.replace(tmp,p)
def writec(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp,p)
def save(p,x):
    tmp=p.with_suffix('.tmp'); t.save(x,tmp); os.replace(tmp,p)

def seed_all(s,threads):
    random.seed(s); np.random.seed(s); t.manual_seed(s)
    if t.cuda.is_available(): t.cuda.manual_seed_all(s)
    t.set_num_threads(threads); t.use_deterministic_algorithms(True)
    t.backends.cudnn.benchmark=False
    t.backends.cudnn.deterministic=True
    if t.cuda.is_available(): t.backends.cuda.matmul.allow_tf32=False

def sync(d):
    if d.type=='cuda': t.cuda.synchronize(d)

def cpu_state(m): return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def rng_state(d):
    return {'cpu':t.get_rng_state(),'cuda':t.cuda.get_rng_state(d) if d.type=='cuda' else None}
def restore_rng(x,d):
    t.set_rng_state(x['cpu'].cpu())
    if d.type=='cuda': t.cuda.set_rng_state(x['cuda'].cpu(),d)

class Indexed(Dataset):
    def __init__(self,ds):
        need(ds.split in ('train','val'),'Test forbidden'); self.ds=ds; self.split=ds.split
        self.records=ds.records
    def __len__(self): return len(self.ds)
    def __getitem__(self,j):
        x,y=self.ds[j]; return x,y,self.records[j][0]

def balanced(ds,k,batch,steps,seed,epoch):
    need(ds.split=='train' and batch>=2*k,'Invalid training sampler')
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch]))
    groups=[np.array([j for j,(_,y) in enumerate(ds.records) if y==c]) for c in range(k)]
    batches=[]
    for s in range(steps):
        quotas=[batch//k+int((c-s-epoch)%k<batch%k) for c in range(k)]
        need(all(len(g)>=q for g,q in zip(groups,quotas)),'Class too small for distinct within-batch IDs')
        ids=rng.permutation(np.concatenate([rng.choice(g,q,replace=False) for g,q in zip(groups,quotas)]))
        need(len(set(ids.tolist()))==batch,'Duplicate within batch'); batches.append(ids.tolist())
    return batches

def first_conv(m,ch):
    return nn.Conv2d(ch,m.out_channels,m.kernel_size,m.stride,m.padding,
                     dilation=m.dilation,groups=m.groups,bias=m.bias is not None)

def make_model(pb,p10,ref,v,ch,k):
    if v in pb.VAR: return pb.build(ref,ch,k,64,v)
    if v=='B4': return p10.HCEF(ch,k)
    if v=='B1':
        m=models.resnet18(weights=None,num_classes=k)
        if ch!=3: m.conv1=first_conv(m.conv1,ch)
    elif v=='B2':
        m=models.mobilenet_v3_small(weights=None,num_classes=k)
        if ch!=3: m.features[0][0]=first_conv(m.features[0][0],ch)
    elif v=='B3':
        m=models.efficientnet_b0(weights=None,num_classes=k)
        if ch!=3: m.features[0][0]=first_conv(m.features[0][0],ch)
    else: raise ValueError('Unknown model '+v)
    return m

def uses_bank(pb,v): return v=='B4' or (v in pb.VAR and pb.VAR[v][3] in ('adaptive','geometry'))

def forward(pb,p10,m,v,x,y,beta):
    if v in pb.VAR:
        o=m(x,beta=beta); return o[0],m.objective(o,y)
    if v=='B4':
        old=bool(m.ready)
        if not beta: m.ready.fill_(False)
        try:
            o=m(x); l=p10.objective(o,y)
            return o['p'],l['fused']+.3*l['head']+.2*l['contrast']+.1*l['brier']
        finally: m.ready.fill_(old)
    z=m(x); return z.softmax(1),F.cross_entropy(z,y)

@t.no_grad()
def refresh(pb,ref,m,v,ds,k,batch,d):
    need(ds.split=='train' and uses_bank(pb,v),'Prototype refresh not permitted')
    allowed=[i for i,_ in ds.records]; need(len(set(allowed))==len(ds),'Bad training membership')
    was=m.training; m.eval(); qs=[]; ys=[]; ids=[]
    try:
        for x,y,i in DataLoader(ds,batch_size=batch,shuffle=False,num_workers=0):
            x=x.to(d)
            q=m(x)['z'] if v=='B4' else m(x,beta=0)[2]
            qs.append(q.cpu()); ys.append(y); ids.extend(i.tolist())
        need(ids==allowed,'Not exactly one ordered full training pass')
        q,y=t.cat(qs),t.cat(ys); need(t.isfinite(q).all(),'Nonfinite prototype embeddings')
        if v=='B4':
            m.prototypes.copy_(ref.prototypes(q,y,ids,allowed,k)); m.ready.fill_(True); bank=m.prototypes
        else: m.set_bank(q,y,ids,allowed); bank=m.bank
        need(t.isfinite(bank).all() and t.allclose(bank.norm(dim=1),t.ones(k,device=d),atol=1e-5),'Invalid prototype bank')
        return len(ids)
    finally: m.train(was)

def metrics(y,p,k):
    need(p.shape==(len(y),k) and np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(1),1,atol=1e-5),'Invalid probabilities')
    need(set(y.tolist())==set(range(k)),'Validation lacks a class')
    oh=np.eye(k)[y]; pred=p.argmax(1); cm=confusion_matrix(y,pred,labels=np.arange(k)); tp=cm.diagonal()
    fn=cm.sum(1)-tp; fp=cm.sum(0)-tp; tn=len(y)-tp-fn-fp
    confidence=p.max(1); correct=pred==y; bins=np.minimum((confidence*15).astype(int),14)
    ece=sum(float(mask.mean())*abs(float(confidence[mask].mean())-float(correct[mask].mean()))
            for b in range(15) if (mask:=bins==b).any())
    auc=roc_auc_score(y,p[:,1]) if k==2 else roc_auc_score(y,p,multi_class='ovr',average='macro')
    return dict(auc=float(auc),accuracy=float(accuracy_score(y,pred)),
        balanced_accuracy=float(balanced_accuracy_score(y,pred)),macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),
        macro_ap=float(average_precision_score(oh,p,average='macro')),
        nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-30)).mean()),
        brier=float(((p-oh)**2).sum(1).mean()),ece=float(ece),
        sensitivity=(tp/(tp+fn)).tolist(),specificity=(tn/(tn+fp)).tolist(),confusion=cm.tolist())

@t.no_grad()
def validate(pb,p10,m,v,ds,k,batch,d,beta):
    need(ds.split=='val','Validation only'); m.eval(); ys=[]; ps=[]; elapsed=0.
    for x,y,_ in DataLoader(ds,batch_size=batch,shuffle=False,num_workers=0):
        x,y=x.to(d),y.to(d); sync(d); start=time.perf_counter()
        p,_=forward(pb,p10,m,v,x,y,beta); sync(d); elapsed+=time.perf_counter()-start
        ps.append(p.cpu().numpy()); ys.append(y.cpu().numpy())
    result=metrics(np.concatenate(ys),np.concatenate(ps),k)
    return result,elapsed

def run(pb,p10,ref,name,v,ds,run_dir,settings,d,stop):
    ch,k=pb.DATA[name][:2]; train,val=Indexed(ds['train']),Indexed(ds['val'])
    batch=settings['batch']; epochs=settings['epochs']; warm=settings['warmup']; seed=settings['seed']
    steps=settings['steps']; run_dir.mkdir(parents=True,exist_ok=True)
    seed_all(seed,settings['threads']); model=make_model(pb,p10,ref,v,ch,k).to(d)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt=t.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001,weight_decay=.0001)
    sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs*steps)
    last=run_dir/'last.pt'; history=[]; best=None; best_auc=-1.; start_epoch=1
    sig=dict(settings,dataset=name,variant=v,device=str(d),torch=str(t.__version__),torchvision=str(torchvision.__version__))
    if last.exists():
        ck=t.load(last,map_location='cpu',weights_only=True)
        need(ck['signature']==sig,'Resume signature mismatch')
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler'])
        history=ck['history']; best=ck['best']; best_auc=ck['best_auc']; start_epoch=ck['epoch']+1
        restore_rng(ck['rng'],d)
    for epoch in range(start_epoch,epochs+1):
        if stop and epoch>stop: break
        beta=float(epoch>warm and uses_bank(pb,v))
        model.train(); ids=balanced(train,k,batch,steps,seed,epoch)
        # Save original manifest indices, not local row positions; exact schedule reproducible.
        actual=np.array([[train.records[j][0] for j in b] for b in ids],dtype=np.int64)
        np.save(run_dir/f'epoch_{epoch:03d}_train_ids.npy',actual,allow_pickle=False)
        if d.type=='cuda': t.cuda.reset_peak_memory_stats(d)
        sync(d); start=time.perf_counter(); total=0.
        for x,y,_ in DataLoader(train,batch_sampler=ids,num_workers=0):
            x,y=x.to(d),y.to(d); opt.zero_grad(set_to_none=True)
            p,loss=forward(pb,p10,model,v,x,y,beta)
            need(bool(t.isfinite(loss)) and bool(t.isfinite(p).all()),'Nonfinite forward')
            loss.backward()
            need(all(p.grad is not None and bool(t.isfinite(p.grad).all()) for p in model.parameters() if p.requires_grad),'Missing/nonfinite gradient')
            opt.step(); sched.step(); total+=float(loss.detach())
        sync(d); train_time=time.perf_counter()-start
        proto_time=0.; proto_n=0
        if uses_bank(pb,v) and epoch>=warm:
            sync(d); start=time.perf_counter(); proto_n=refresh(pb,ref,model,v,train,k,batch,d)
            sync(d); proto_time=time.perf_counter()-start
        # Beta belongs to the current epoch; refreshed bank is stored for next epoch.
        sync(d); start=time.perf_counter(); met,infer=validate(pb,p10,model,v,val,k,batch,d,beta)
        sync(d); val_time=time.perf_counter()-start
        if met['auc']>best_auc:
            best_auc=met['auc']; best=dict(epoch=epoch,beta=beta,model=cpu_state(model),metrics=met)
        row=dict(dataset=name,variant=v,epoch=epoch,seed=seed,steps=steps,batch=batch,beta=beta,
                 loss=total/steps,lr=opt.param_groups[0]['lr'],train_seconds=train_time,
                 prototype_seconds=proto_time,prototype_images=proto_n,val_seconds=val_time,
                 val_forward_seconds=infer,val_forward_ms_per_image=1000*infer/len(val),
                 train_images_per_second=steps*batch/max(train_time,1e-9),
                 peak_cuda_allocated_bytes=t.cuda.max_memory_allocated(d) if d.type=='cuda' else None,
                 peak_cuda_reserved_bytes=t.cuda.max_memory_reserved(d) if d.type=='cuda' else None,
                 active_parameters=params,**met)
        history.append(row)
        ck=dict(epoch=epoch,signature=sig,model=cpu_state(model),optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),history=history,best=best,best_auc=best_auc,rng=rng_state(d))
        save(last,ck); writej(run_dir/'history.json',history)
        print(name,v,epoch,'loss',round(row['loss'],5),'val_auc',round(met['auc'],5),flush=True)
    need(bool(history),'No completed epoch')
    save(run_dir/'best_validation.pt',dict(signature=sig,**best))
    return history,dict(dataset=name,variant=v,status='PASS' if history[-1]['epoch']==epochs else 'PAUSED',
                        epochs_completed=history[-1]['epoch'],best_epoch=best['epoch'],best_auc=best_auc,
                        active_parameters=params)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--phase07-source',type=Path); ap.add_argument('--phase10-source',type=Path)
    ap.add_argument('--phase10b-source',type=Path); ap.add_argument('--phase10b-run',type=Path)
    ap.add_argument('--device',default='auto',choices=['auto','cpu','cuda'])
    ap.add_argument('--datasets',nargs='+',choices=DATASETS,default=DATASETS)
    ap.add_argument('--variants',nargs='+'); ap.add_argument('--resume',type=Path)
    ap.add_argument('--self-test',action='store_true'); ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--stop-after',type=int,help='Pause after this completed epoch for checkpoint testing')
    a=ap.parse_args(); code=a.root/'Code'
    pb=load_module(a.phase10b_source or code/'10B_Architecture_Protocol_Finalization.py',H10B,'phase10b')
    p10=load_module(a.phase10_source or code/'10_HCEF_Architecture_Implementation.py',H10,'phase10')
    ref=pb.load_ref(a.phase07_source or code/'07_Validate_Mathematics_verified.py')
    p9=a.root/'outputs'/'Phase09B'/RUN09B
    p10b=a.phase10b_run or a.root/'outputs'/'Phase10B'/RUN10B
    s=readj(p10b/'12_summary.json'); arch=readj(p10b/'03_final_architecture.json')
    checks=readc(p10b/'02_implementation_equivalence.csv')
    need(s['status']=='PROTOCOL_DRAFT_READY' and s['source_sha256']==H10B and s['checks_passed']==43 and
         len(checks)==43 and all(r['status']=='PASS' for r in checks) and not s['test_scoring_performed'],'Phase10B evidence invalid')
    need(arch['source_sha256']==pb.R07 and arch['normalization_sha256']==sha(p9/'06_training_normalization.json'),'Reference/normalization mismatch')
    variants=a.variants or (list(pb.VAR)+list(pb.BASE) if a.self_test else PILOT)
    need(len(set(variants))==len(variants) and all(v in set(pb.VAR)|set(pb.BASE) for v in variants),'Invalid variants')
    need(len(set(a.datasets))==len(a.datasets) and a.threads>0,'Invalid options')
    d=t.device(('cuda' if t.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    need(d.type!='cuda' or t.cuda.is_available(),'CUDA not available')
    need(a.self_test or d.type=='cuda' or a.device=='cpu','No GPU; explicitly select --device cpu to authorize slow biomedical pilot')
    out=a.resume or a.root/'outputs'/'Phase11A'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True,exist_ok=bool(a.resume))
    cfg=dict(mode='SYNTHETIC' if a.self_test else 'BIOMEDICAL_PILOT',datasets=a.datasets,variants=variants,
             seed=481,epochs=2 if a.self_test else 7,warmup=1 if a.self_test else 5,
             device=str(d),threads=a.threads,torch=str(t.__version__),torchvision=str(torchvision.__version__),
             phase10b_summary_sha256=sha(p10b/'12_summary.json'),source_sha256=sha(Path(__file__)),
             normalization_sha256=arch['normalization_sha256'],test_scoring_performed=False)
    if a.resume: need(readj(out/'01_run_config.json')==cfg,'Run configuration changed')
    else: writej(out/'01_run_config.json',cfg)
    writej(out/'02_environment.json',dict(torch=str(t.__version__),torchvision=str(torchvision.__version__),
        numpy=np.__version__,cuda=t.version.cuda,device=str(d),gpu=t.cuda.get_device_name(d) if d.type=='cuda' else None,
        gpu_total_bytes=t.cuda.get_device_properties(d).total_memory if d.type=='cuda' else None))
    results=[]; hist=[]; errors=[]; audits=[]; estimates=[]
    for name in a.datasets:
        try:
            ch,k=pb.DATA[name][:2]
            rec,mean,sd=p10.manifest(p9,name,p10.SPEC[name])
            if a.self_test:
                ds=p10.synthetic(ch,k,2,481,out,name); batch=2*k; steps=1
            else:
                ds=p10.open_data(a.root/'data'/name/f'{name}_64.npz',p10.SPEC[name],rec,mean,sd)
                batch=64; steps=math.ceil(len(ds['train'])/batch)
            audits.append(dict(dataset=name,mode=cfg['mode'],train=len(ds['train']),val=len(ds['val']),
                               test_arrays_loaded=False,manifest_sha256=p10.SPEC[name][3],status='PASS'))
            settings=dict(cfg,batch=batch,steps=steps,manifest_sha256=p10.SPEC[name][3],archive_sha256=p10.SPEC[name][4])
            for v in variants:
                try:
                    h,r=run(pb,p10,ref,name,v,ds,out/name/v,settings,d,a.stop_after)
                    hist.extend(h); results.append(r)
                    if not a.self_test and r['status']=='PASS':
                        tr=np.mean([q['train_seconds'] for q in h]); va=np.mean([q['val_seconds'] for q in h])
                        pr=[q['prototype_seconds'] for q in h if q['prototype_images']]
                        seconds=50*(tr+va)+46*(np.mean(pr) if pr else 0.)
                        estimates.append(dict(dataset=name,variant=v,estimated_50epoch_hours=float(seconds/3600),
                                              prototype_passes=46 if uses_bank(pb,v) else 0,
                                              scope='pilot extrapolation; excludes checkpoint I/O and final test'))
                except Exception as e:
                    errors.append(dict(dataset=name,variant=v,error=str(e),traceback=traceback.format_exc()))
                    print('FAIL',name,v,e,flush=True)
                    if d.type=='cuda': t.cuda.empty_cache()
            del ds
        except Exception as e:
            errors.append(dict(dataset=name,variant='ALL',error=str(e),traceback=traceback.format_exc()))
    writec(out/'03_dataset_audit.csv',audits); writec(out/'04_run_results.csv',results)
    writej(out/'05_epoch_metrics.json',hist); writec(out/'06_epoch_metrics.csv',
        [{k:(json.dumps(v) if isinstance(v,list) else v) for k,v in r.items()} for r in hist])
    writec(out/'07_computational_estimates.csv',estimates); writec(out/'08_errors.csv',errors)
    passed=sum(r['status']=='PASS' for r in results)
    verdict='FAIL' if errors else ('PAUSED' if passed<len(a.datasets)*len(variants) else ('SYNTHETIC_PASS_ONLY' if a.self_test else 'PILOT_PASS'))
    summary=dict(status=verdict,mode=cfg['mode'],expected_runs=len(a.datasets)*len(variants),passed_runs=passed,
                 epoch_records=len(hist),errors=len(errors),test_scoring_performed=False,
                 full_training_authorized=False,patient_independence_verified=False)
    writej(out/'09_summary.json',summary); print(json.dumps(summary,indent=2)); print(out)
    return int(bool(errors))

if __name__=='__main__': raise SystemExit(main())
