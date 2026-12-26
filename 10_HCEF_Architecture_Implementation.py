"""Phase 10: provisional HCE-F implementation; smoke tests, never test scoring."""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Subset

ROOT = Path(r'D:\48\481\New Papers\HCEF\Final_Paper\Biomedical\Experiments')
SPLITS = ('train', 'val', 'test')
SPEC = {
    'pathmnist': (3, 9, (89996, 10004, 7180),
        'da50cdbc633c3c4c2c7cea5c93cfc985884df9f7c7f19b984b21ebe5fc00b0f2',
        '1e7fc200dd5aac79f39f0da26178be801ffac8e6d59c8533e51acebae953745a'),
    'organamnist': (1, 11, (34561, 6491, 17778),
        '65b509aeec5db4342d094d88b8bd6b50397f3c592c78e889802478dbdc1af884',
        '7c39150fd57085477a9f0b7f1dcec76eae366f578f4e600653ddc15d46aab6e0'),
    'pneumoniamnist': (1, 2, (4682, 524, 621),
        '2db93b663a6e0cdf35f77971f645779dd71290e03bf866e94c78933902abe21d',
        '97c5a52c65a74f6c5b77a3d8b3bb8aba58276d5a1aaa3b0340d079e54f8e9756'),
}
CFG = dict(width=32, rank=16, embedding=64, projection=32,
           temperature=.1, cosine_scale=10., prototype_temperature=.2,
           fusion_beta=4., head_weight=.3, contrastive_weight=.1,
           brier_weight=.1, lr=.001, warmup_epochs=1)
FILES = {1:'dataset_validation', 3:'tensor_shape_validation',
         4:'mathematical_consistency', 5:'gradient_validation',
         6:'leakage_safety_checks', 7:'model_complexity',
         8:'smoke_training_results', 9:'reproducibility_checks', 10:'errors'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def load_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def rows(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def choose_run(root, explicit=None):
    candidates = [explicit] if explicit else sorted(
        (root/'outputs'/'Phase09B').glob('20*'), reverse=True)
    for p in candidates:
        try:
            s = load_json(p/'07_summary.json')
            n = load_json(p/'06_training_normalization.json')
            require(s['phase']=='09B' and s['manifest_only'] is False,
                    'Not a full Phase09B run')
            require(s['candidates']==s['expected_candidates']==8672,
                    'Candidate count mismatch')
            require(s['review_queue']==0 and set(n)==set(SPEC), 'Pending review or missing statistics')
            return p
        except (OSError, KeyError, ValueError, TypeError):
            if explicit:
                raise
    raise RuntimeError('No complete Phase09B run found')


def manifest(run, name, spec):
    ch, k, expected, mh, _ = spec
    p = run/f'{name}_corrected_manifest.csv'
    ready = [r for r in rows(run/'05_readiness.csv') if r['dataset']==name]
    require(len(ready)==1, 'Ambiguous readiness record')
    r = ready[0]
    require(r['decision']=='CONDITIONAL_IMAGE_BENCHMARK' and
            all(int(r[x])==0 for x in ('high','possible','not_adjudicated',
                                       'exact_label_conflict_groups')), 'Readiness failed')
    require(digest(p)==mh==r['manifest_sha256'], 'Manifest checksum mismatch')
    out = {s:[] for s in SPLITS}; seen=set(); hashes=set()
    for a in rows(p):
        s, i, y, h = a['split'], int(a['index']), int(a['label']), a['image_sha256']
        require(a['dataset']==name and s in out and i>=0 and 0<=y<k, 'Invalid record')
        require(len(h)==64 and all(c in '0123456789abcdef' for c in h), 'Invalid hash')
        require((s,i) not in seen and h not in hashes, 'Duplicate manifest record/image')
        seen.add((s,i)); hashes.add(h); out[s].append((i,y))
    require(tuple(len(out[s]) for s in SPLITS)==expected, 'Split counts mismatch')
    n = load_json(run/'06_training_normalization.json')[name]
    mean, std = np.array(n['mean']), np.array(n['std'])
    require(mean.shape==std.shape==(ch,) and np.isfinite(mean).all() and
            np.isfinite(std).all() and (std>0).all() and
            int(n['train_images'])==expected[0], 'Invalid normalization')
    return out, mean, std


class Images(Dataset):
    def __init__(self, array, records, mean, std, split):
        require(split in ('train','val'), 'Test access prohibited')
        self.array, self.records, self.split = array, records, split
        self.mean = torch.tensor(mean, dtype=torch.float32)[:,None,None]
        self.std = torch.tensor(std, dtype=torch.float32)[:,None,None]
    def __len__(self): return len(self.records)
    def __getitem__(self, j):
        i,y = self.records[j]; a = self.array[i]
        if a.ndim==2: a=a[...,None]
        x = torch.from_numpy(a.copy()).permute(2,0,1).float()/255
        return (x-self.mean)/self.std, y


def open_data(path, spec, records, mean, std):
    ch,k,_,_,ah=spec
    require(digest(path)==ah, 'Archive SHA256 mismatch')
    ds={}
    with np.load(path, allow_pickle=False) as f:
        for s in ('train','val'):  # never materialize test images or labels
            a, y = f[s+'_images'], f[s+'_labels'].reshape(-1)
            valid = ((64,64),(64,64,1)) if ch==1 else ((64,64,3),)
            require(a.dtype==np.uint8 and a.shape[1:] in valid and len(a)==len(y), 'Array format')
            require(all(i<len(a) and int(y[i])==c for i,c in records[s]), 'Index or label mismatch')
            ds[s]=Images(a,records[s],mean,std,s)
        # independently recompute normalization on corrected training images
        ids=np.array([i for i,_ in records['train']]); a=ds['train'].array
        total=np.zeros(ch); sq=np.zeros(ch); count=0
        for j in range(0,len(ids),128):
            x=a[ids[j:j+128]].reshape(-1,ch).astype(np.float64)/255
            total+=x.sum(0); sq+=(x*x).sum(0); count+=len(x)
        m=total/count; sd=np.sqrt(np.maximum(sq/count-m*m,0))
        require(np.allclose(m,mean,atol=1e-6,rtol=0) and
                np.allclose(sd,std,atol=1e-6,rtol=0), 'Training statistics mismatch')
    return ds


class TensorResidual(nn.Module):
    def __init__(self,c,h=8):
        super().__init__()
        self.U=nn.Parameter(torch.eye(c)); self.V=nn.Parameter(torch.eye(h))
        self.W=nn.Parameter(torch.eye(h)); self.norm=nn.GroupNorm(4,c)
    def transform(self,x):
        return torch.einsum('oi,ph,qw,bihw->bopq',self.U,self.V,self.W,x)
    def forward(self,x):
        return x+F.gelu(self.norm(self.transform(x)))


class HCEF(nn.Module):
    def __init__(self,ch,k):
        super().__init__(); c=CFG['width']; r=CFG['rank']; d=CFG['embedding']; z=CFG['projection']
        self.stem=nn.Sequential(nn.Conv2d(ch,16,3,2,1),nn.GroupNorm(4,16),nn.GELU(),
            nn.Conv2d(16,c,3,2,1),nn.GroupNorm(4,c),nn.GELU(),nn.AvgPool2d(2))
        self.tensor=TensorResidual(c); self.a=nn.Conv2d(c,r,1); self.b=nn.Conv2d(c,r,1)
        self.embed=nn.Sequential(nn.Linear(c+r*r,d),nn.LayerNorm(d),nn.GELU())
        self.project=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,z))
        self.linear=nn.Linear(d,k); self.mlp=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,k))
        self.cosine=nn.Parameter(torch.randn(k,d)*.1)
        self.register_buffer('prototypes',torch.zeros(k,z)); self.register_buffer('ready',torch.tensor(False))
    def forward(self,x):
        t=self.tensor(self.stem(x)); a=self.a(t).flatten(2); b=self.b(t).flatten(2)
        bil=torch.bmm(a,b.transpose(1,2))/a.shape[-1]
        v=bil.flatten(1); v=F.normalize(v/(v.abs()+1e-6).sqrt(),dim=1)
        e=self.embed(torch.cat([t.mean((2,3)),v],1)); z=F.normalize(self.project(e),dim=1)
        logits=torch.stack([self.linear(e),self.mlp(e),CFG['cosine_scale']*
                             (F.normalize(e,dim=1)@F.normalize(self.cosine,dim=1).T)],1)
        heads=logits.softmax(-1)
        if bool(self.ready):
            q=(z@self.prototypes.T/CFG['prototype_temperature']).softmax(-1)
            rel=1-js(heads,q[:,None,:])/math.log(2)
            w=(CFG['fusion_beta']*rel).softmax(1)
        else:
            w=torch.ones_like(heads[:,:,0])/3
        return dict(tensor=t,bilinear=bil,embedding=e,z=z,heads=heads,weights=w,
                    p=(w[:,:,None]*heads).sum(1))


def js(p,q):
    m=(p+q)/2; eps=1e-12
    return .5*((p*(p.clamp_min(eps).log()-m.clamp_min(eps).log())).sum(-1)+
               (q*(q.clamp_min(eps).log()-m.clamp_min(eps).log())).sum(-1))


def supcon(z,y):
    n=len(y); diag=torch.eye(n,dtype=torch.bool,device=z.device)
    pos=(y[:,None]==y[None,:]) & ~diag; count=pos.sum(1)
    sim=(z@z.T)/CFG['temperature']; lp=sim-torch.logsumexp(sim.masked_fill(diag,-torch.inf),1,keepdim=True)
    valid=count>0
    if not bool(valid.any()): return z.sum()*0
    return -(lp.masked_fill(~pos,0).sum(1)[valid]/count[valid]).mean()


def objective(o,y):
    target=F.one_hot(y,o['p'].shape[-1]).float(); eps=1e-12
    fused=-(target*o['p'].clamp_min(eps).log()).sum(-1).mean()
    head=-(target[:,None,:]*o['heads'].clamp_min(eps).log()).sum(-1).mean()
    contrast=supcon(o['z'],y); brier=((o['p']-target)**2).sum(-1).mean()
    total=fused+CFG['head_weight']*head+CFG['contrastive_weight']*contrast+CFG['brier_weight']*brier
    return dict(total=total,fused=fused,head=head,contrast=contrast,brier=brier)


@torch.no_grad()
def refresh(model, dataset, indices, k):
    require(dataset.split=='train', 'Prototype update requires training split')
    prev=model.training; model.eval(); sums=torch.zeros_like(model.prototypes); counts=torch.zeros(k)
    try:
        for x,y in DataLoader(Subset(dataset,indices),batch_size=32):
            z=model(x)['z']; sums.index_add_(0,y,z); counts.index_add_(0,y,torch.ones(len(y)))
        require(bool((counts>0).all()) and bool((sums.norm(dim=1)>1e-8).all()), 'Missing/degenerate prototype')
        model.prototypes.copy_(F.normalize(sums,dim=1)); model.ready.fill_(True)
    finally: model.train(prev)


def batches(dataset,k,seed,steps):
    rng=np.random.default_rng(seed); groups=[]
    for c in range(k):
        ids=[j for j,(_,y) in enumerate(dataset.records) if y==c]
        require(len(ids)>=2*steps,'Insufficient samples for balanced smoke batches')
        groups.append(rng.choice(ids,2*steps,replace=False))
    return [rng.permutation(np.concatenate([g[2*i:2*i+2] for g in groups])).tolist() for i in range(steps)]


def state_equal(a,b):
    return all(torch.equal(a[k],b[k]) for k in a) and a.keys()==b.keys()


def perform(name,ch,k,ds,out,log,seed,steps):
    seed_all(seed); model=HCEF(ch,k); initial={k:v.clone() for k,v in model.state_dict().items()}
    opt=torch.optim.AdamW(model.parameters(),lr=CFG['lr']); batch_ids=batches(ds['train'],k,seed,steps)
    x,y=next(iter(DataLoader(Subset(ds['train'],batch_ids[0]),batch_size=2*k)))
    o=model(x); N=len(y)
    expected={'tensor':(N,32,8,8),'bilinear':(N,16,16),'embedding':(N,64),
              'z':(N,32),'heads':(N,3,k),'weights':(N,3),'p':(N,k)}
    for key,shape in expected.items():
        require(tuple(o[key].shape)==shape,'Shape mismatch '+key); log(3,name,key,shape=str(shape))
    a=torch.tensor([[.3,.7]]); b=torch.tensor([[.8,.2]])
    require(torch.allclose(js(a,b),js(b,a)) and torch.allclose(js(a,a),torch.zeros(1)),'JS identity')
    t=torch.randn(1,32,8,8); require(torch.allclose(model.tensor.transform(t),t),'Identity mode transform')
    require(torch.allclose(o['weights'],torch.full_like(o['weights'],1/3)),'Warmup weights')
    with torch.no_grad():
        model.tensor.U[0,1]=.25; model.tensor.V[0,1]=.5; model.tensor.W[0,1]=.75
        ref=(t.permute(0,2,3,1)@model.tensor.U.T).permute(0,3,1,2)
        ref=(ref.transpose(2,3)@model.tensor.V.T).transpose(2,3)@model.tensor.W.T
        require(torch.allclose(model.tensor.transform(t),ref,atol=1e-5),'Mode contraction mismatch')
        model.tensor.U[0,1]=0; model.tensor.V[0,1]=0; model.tensor.W[0,1]=0
    require(torch.allclose(js(torch.tensor([[1.,0.]]),torch.tensor([[0.,1.]])),
                           torch.tensor([math.log(2)])),'JS upper bound')
    log(4,name,'JS symmetry/bound, independent mode contraction, uniform warmup')
    for epoch in range(2):
        model.train(); before=model.prototypes.clone(); losses=[]; all_ids=[]
        for ids in batches(ds['train'],k,seed+epoch,steps):
            all_ids+=ids; x,y=next(iter(DataLoader(Subset(ds['train'],ids),batch_size=len(ids))))
            opt.zero_grad(); o=model(x); L=objective(o,y)
            for v in (o['p'],o['heads'],o['weights']):
                require(bool(torch.isfinite(v).all() and (v>=0).all()) and
                        torch.allclose(v.sum(-1),torch.ones_like(v.sum(-1)),atol=1e-6),'Invalid probability')
            require(torch.allclose(o['z'].norm(dim=1),torch.ones(len(y)),atol=1e-5),'Projection norm')
            require(all(bool(torch.isfinite(v)) for v in L.values()),'Nonfinite loss')
            if epoch>0:
                q=(o['z']@model.prototypes.T/CFG['prototype_temperature']).softmax(-1)
                w=(CFG['fusion_beta']*(1-js(o['heads'],q[:,None,:])/math.log(2))).softmax(1)
                require(torch.allclose(o['weights'],w) and torch.allclose(o['p'],(w[:,:,None]*o['heads']).sum(1)),'Fusion mismatch')
            L['total'].backward()
            for p in model.parameters(): require(p.grad is not None and bool(torch.isfinite(p.grad).all()),'Missing/nonfinite gradient')
            for module in ('stem','tensor','a','b','embed','project','linear','mlp'):
                g=sum(float(p.grad.square().sum()) for p in getattr(model,module).parameters())**.5
                require(g>0,'Zero gradient '+module); log(5,name,module,epoch=epoch,gradient_norm=g)
            require(float(model.cosine.grad.norm())>0,'Zero cosine gradient')
            opt.step(); losses.append({a:float(b.detach()) for a,b in L.items()})
            require(torch.equal(before,model.prototypes),'Prototype changed within epoch')
        refresh(model,ds['train'],all_ids,k)
        require(torch.allclose(model.prototypes.norm(dim=1),torch.ones(k),atol=1e-5),'Prototype norm')
        log(8,name,'train_smoke',epoch=epoch,examples=len(all_ids),**{a:float(np.mean([v[a] for v in losses])) for a in losses[0]})
    require(not state_equal(initial,model.state_dict()),'No parameter updates')
    model.eval(); saved={k:v.clone() for k,v in model.state_dict().items()}
    vx,vy=next(iter(DataLoader(ds['val'],batch_size=min(16,len(ds['val'])))))
    with torch.no_grad():
        p=model(vx)['p']; require(torch.isfinite(p).all(),'Validation inference')
        require(torch.allclose(p,model(vx)['p']),'Inference instability')
    require(state_equal(saved,model.state_dict()),'Validation mutated model')
    try: refresh(model,ds['val'],[0],k)
    except ValueError: pass
    else: raise ValueError('Validation prototype write accepted')
    require(state_equal(saved,model.state_dict()),'Rejected update mutated state')
    log(6,name,'training-only prototype refresh; frozen within epoch; validation immutable; test unopened')
    log(4,name,'finite normalized probabilities and unit embeddings/prototypes; finite loss')
    ck=out/f'{name}_smoke_checkpoint.pt'; torch.save(dict(model=saved,config=CFG,channels=ch,classes=k),ck)
    restored=HCEF(ch,k); restored.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model']); restored.eval()
    with torch.no_grad(): require(torch.equal(p,restored(vx)['p']),'Checkpoint prediction mismatch')
    seed_all(seed); require(state_equal(initial,HCEF(ch,k).state_dict()),'Initialization replay mismatch')
    log(9,name,'seed replay and exact checkpoint prediction replay',seed=seed)
    log(7,name,'parameters',trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        parameter_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
        buffer_bytes=sum(p.numel()*p.element_size() for p in model.buffers()),
        approximate_core_macs=32*32*16*ch*9+16*16*32*16*9+
        32*32*8*8+2*32*8**3+2*32*16*64+16*16*64+
        (32+16*16)*64+2*64*64+64*32+3*64*k+32*k,
        mac_scope='Core conv, mode products, bilinear, linear and prototype dot products; excludes elementwise operations')


def synthetic(ch,k,steps,seed,out,name):
    rng=np.random.default_rng(seed); arrays={}; rec={}
    for s,n in [('train',2*steps*k),('val',2*k)]:
        a=rng.integers(0,256,(n,64,64,ch),dtype=np.uint8)
        arrays[s+'_images']=a if ch==3 else a[...,0]
        arrays[s+'_labels']=np.arange(n)%k
        rec[s]=[(i,i%k) for i in range(n)]
    # Deliberately omit test arrays: the smoke loader must never need them.
    path=out/f'{name}_synthetic_fixture.npz'; np.savez(path,**arrays)
    t=arrays['train_images'].reshape(-1,ch).astype(np.float64)/255
    m,sd=t.mean(0),t.std(0); spec=(ch,k,None,None,digest(path))
    ds=open_data(path,spec,rec,m,sd)
    try: open_data(path,(ch,k,None,None,'0'*64),rec,m,sd)
    except ValueError: pass
    else: raise ValueError('Incorrect archive hash accepted')
    try: open_data(path,spec,rec,m+.01,sd)
    except ValueError: pass
    else: raise ValueError('Incorrect normalization accepted')
    return ds


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--phase09b',type=Path); p.add_argument('--audit-only',action='store_true')
    p.add_argument('--self-test',action='store_true'); p.add_argument('--seed',type=int,default=481)
    p.add_argument('--steps',type=int,default=3); args=p.parse_args()
    require(1<=args.steps<=10,'Smoke steps must be 1..10')
    require(not(args.self_test and args.audit_only),'Choose one mode')
    mode='synthetic' if args.self_test else ('manifest_audit' if args.audit_only else 'biomedical_smoke')
    root=args.root; stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=root/'outputs'/'Phase10'/stamp; out.mkdir(parents=True,exist_ok=False)
    report={i:[] for i in FILES}; run=None
    def log(i,d,test,**kw): report[i].append(dict(dataset=d,test=test,status='PASS',**kw))
    try:
        if not args.self_test: run=choose_run(root,args.phase09b)
        for name,spec in SPEC.items():
            try:
                ch,k=spec[:2]
                if args.self_test: ds=synthetic(ch,k,args.steps,args.seed,out,name); log(1,name,'synthetic archive: valid loader; invalid hash/stats rejected')
                else:
                    rec,m,sd=manifest(run,name,spec); log(1,name,'pinned manifest and readiness',train=len(rec['train']),val=len(rec['val']),test_count=len(rec['test']),manifest_sha256=spec[3])
                    if args.audit_only: continue
                    ds=open_data(root/'data'/name/f'{name}_64.npz',spec,rec,m,sd); log(1,name,'archive SHA256, train/val labels and training normalization')
                perform(name,ch,k,ds,out,log,args.seed,args.steps)
            except Exception as e:
                report[10].append(dict(dataset=name,test='execution',status='FAIL',error=str(e),traceback=traceback.format_exc()))
    except Exception as e:
        report[10].append(dict(dataset='ALL',test='setup',status='FAIL',error=str(e),traceback=traceback.format_exc()))
    finally:
        for i,title in FILES.items():
            rr=report[i]; fields=list(dict.fromkeys(['dataset','test','status']+[k for r in rr for k in r]))
            with (out/f'{i:02d}_{title}.csv').open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rr)
        config=dict(config=CFG,spec=SPEC,architecture='Phase07 narrative reconstruction; equation parity not verified',
                    torch=str(torch.__version__),numpy=np.__version__,python=sys.version,device='cpu',
                    epochs=2,steps=args.steps,seed=args.seed,mode=mode)
        (out/'02_architecture_specification.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        verdict='FAIL' if report[10] else {'synthetic':'SYNTHETIC_PASS_ONLY','manifest_audit':'MANIFEST_AUDIT_PASS_ONLY','biomedical_smoke':'CONDITIONAL_FUNCTIONAL_PASS'}[mode]
        summary=dict(phase='10',status=verdict,mode=mode,phase09b=str(run) if run else None,
            rows={str(i):len(r) for i,r in report.items()},patient_independence_verified=False,
            phase07_equation_parity_verified=False,test_scoring_performed=False,
            full_training_authorized=False,source_sha256=digest(Path(__file__)))
        (out/'11_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        (out/'12_Phase10_Report.md').write_text('# Phase 10\n\n'+
            f'Verdict: **{verdict}**\n\nMode: {mode}\n\nPhase09B: {run}\n\n'+
            'CPU smoke only. No test scoring, patient independence claim, or full training authorization. '+
            'Architecture and hyperparameters are provisional pending comparison with Phase07 equations. '+
            'Prototype updates use only the sampled training images at the end of each epoch. '+
            'No performance conclusions should be drawn. See CSV and JSON reports.\n',encoding='utf-8')
    print(verdict,out); return int(bool(report[10]))


if __name__=='__main__':
    sys.exit(main())
