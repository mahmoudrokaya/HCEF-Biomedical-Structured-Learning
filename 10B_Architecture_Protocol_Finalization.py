"""Phase 10B: restore audited Phase07B model and prepare a locked draft protocol.
No biomedical model training or test scoring. Requires original 07_Validate_Mathematics.py.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from datetime import datetime, timezone
import zipfile

ROOT = Path(r'D:\48\481\New Papers\HCEF\Final_Paper\Biomedical\Experiments')
R07 = '5e9c9d1035889571f5643a575a11035ebda7cd851b0dfb50677c99cf3e968ae9'
R10 = 'e1421f77724734bf4bba53cdb54de9bceeea02701ddcc29c9e9e26453316c082'
RUN09 = '20261217T012006_336726Z'
RUN10 = '20261217T022744_707803Z'
DATA = {
    'pathmnist': (3,9,89996,10004,7180,'da50cdbc633c3c4c2c7cea5c93cfc985884df9f7c7f19b984b21ebe5fc00b0f2'),
    'organamnist': (1,11,34561,6491,17778,'65b509aeec5db4342d094d88b8bd6b50397f3c592c78e889802478dbdc1af884'),
    'pneumoniamnist': (1,2,4682,524,621,'2db93b663a6e0cdf35f77971f645779dd71290e03bf866e94c78933902abe21d')
}
SEEDS = [481,482,483,484,485]
# residual, bilinear, contrast, fusion, Brier, auxiliary head supervision
VAR = {
    'A0': (0,0,0,'single',0,0),
    'A1': (1,0,0,'single',0,0),
    'A2': (1,1,0,'single',0,0),
    'A3': (1,1,1,'single',0,0),
    'A4': (1,1,1,'uniform',0,1),
    'A5': (1,1,1,'adaptive',0,1),
    'A6': (1,1,1,'adaptive',1,1),
    'R1': (0,1,1,'adaptive',1,1),
    'R2': (1,0,1,'adaptive',1,1),
    'R3': (1,1,0,'adaptive',1,1),
    'R4': (1,1,1,'learned',1,1),
    'R5': (1,1,1,'geometry',1,1),
    'R6': (1,1,1,'uniform',1,1),
    'R7': (1,1,1,'adaptive',1,0),
}
BASE = {
    'B1': 'ResNet18; from scratch; native channels; original stem',
    'B2': 'MobileNetV3-Small; from scratch; native channels',
    'B3': 'EfficientNet-B0; from scratch; native channels',
    'B4': 'Phase10 provisional compact HCE-F; retain its architecture; unified objective coefficients matched where applicable'
}
MAP = [
    ('M01','Encoder','Residual Conv-BN blocks 32/64/96/128','Compact Conv-GN stem','Restore Phase07 encoder; input channel adaptation only'),
    ('M02','Tensor','Rectangular compression/reconstruction with independent factors','Square mode transform','Restore rectangular factors; 14->4 at 224, 4->2 at 64'),
    ('M03','Residual','Channel-wise learned sigmoid gate','Ungated additive GELU','Restore channel gate and residual reconstruction'),
    ('M04','Bilinear','A(z) elementwise B(z), LayerNorm','Spatial cross Gram matrix','Restore projected quadratic feature'),
    ('M05','Embedding','128 shared, 64 projection','64 shared, 32 projection','Restore 128/64'),
    ('M06','Heads','Linear, MLP dropout .2, scaled cosine','Linear, MLP no dropout, cosine','Restore original heads'),
    ('M07','Fusion','softmax(a-beta*normalized_JS), learned a','softmax(4*(1-normalized_JS))','Restore learned a and beta=1'),
    ('M08','Warmup','beta=0, learned weights','Uniform weights','Restore learned weights; 5 epochs proposed'),
    ('M09','Contrast','SupCon tau=.1, coefficient .2','Coefficient .1','Restore .2'),
    ('M10','Loss','Fused NLL + .3 head NLL + .2 SupCon + .1 Brier','SupCon coefficient differs','Restore objective; epsilon 1e-30'),
    ('M11','Prototype','Unique allowed train IDs; detached normalized sums','Split-string guard; sampled refresh','Use reference membership guard, full train refresh'),
    ('M12','Gradient modes','full, head, geometry, both','Full only','Restore reference fusion API; main protocol full')
]

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def readj(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def readc(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def writej(p,x): p.write_text(json.dumps(x,indent=2),encoding='utf-8')
def writec(p,x):
    keys=list(dict.fromkeys(k for r in x for k in r)) or ['status']
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(x)

def require(ok,msg):
    if not ok: raise ValueError(msg)

def load_ref(path):
    # Only import the previously recovered and verified source, never an arbitrary script.
    require(sha(path)==R07 or hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==R07,
            'Phase07 source hash mismatch')
    spec=importlib.util.spec_from_file_location('phase07_verified',path)
    ref=importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
    return ref

def build(ref,ch,k,size=64,variant='A6'):
    """Restored architecture. Reuses verified Phase07 functions and layers."""
    t,nn,F=ref.t,ref.nn,ref.F
    residual,bilinear,contrast,fusion,brier,aux=VAR[variant]
    require(size in (64,224),'Supported sizes: 64 and 224')
    class Canonical(ref.Model):
        def __init__(self):
            super().__init__(k)
            if ch!=3: self.encoder[0]=nn.Conv2d(ch,32,3,2,1,bias=False)
            if size==64:
                dims=[(4,2),(4,2),(128,16)]
                self.u=nn.ParameterList([nn.Parameter(t.empty(a,b)) for a,b in dims])
                self.v=nn.ParameterList([nn.Parameter(t.empty(a,b)) for a,b in dims])
                for m in [*self.u,*self.v]: nn.init.orthogonal_(m)
                self.norm=nn.LayerNorm((2,2,16))
                self.A=nn.Linear(64,128); self.B=nn.Linear(64,128)
            # Freeze parameters belonging only to disabled components.
            if not residual:
                self.v.requires_grad_(False); self.gate.requires_grad_(False)
            if not bilinear:
                for m in (self.A,self.B,self.bn): m.requires_grad_(False)
            if not residual and not bilinear:
                self.u.requires_grad_(False); self.norm.requires_grad_(False)
            if fusion=='single':
                self.head2.requires_grad_(False); self.cos.requires_grad_(False)
            if fusion in ('single','uniform','geometry'): self.adapt.requires_grad_(False)
            if not contrast and fusion not in ('adaptive','geometry'): self.proj.requires_grad_(False)
        def features(self,x):
            z=F.gelu(self.norm(ref.compress(x,*self.u))) if residual or bilinear else None
            r=x+self.gate(x.mean((1,2)))[:,None,None,:]*ref.reconstruct(z,*self.v) if residual else x
            b=self.bn(self.A(z.flatten(1))*self.B(z.flatten(1))) if bilinear else t.zeros_like(r.mean((1,2)))
            return self.shared(t.cat([r.mean((1,2)),b],1))
        def forward(self,x,beta=1.,mode='full',encoded=False):
            h=self.features(x if encoded else self.encoder(x).permute(0,2,3,1))
            q=F.normalize(self.proj(h),dim=-1)
            p=t.stack([self.head1(h),self.head2(h),10*F.normalize(h,dim=-1)@F.normalize(self.cos,dim=-1).T],1).softmax(-1)
            a=self.adapt(h)
            if fusion in ('adaptive','geometry') and beta and not bool(self.bank_ready):
                raise ValueError('Prototype bank not initialized')
            r=(q@self.bank.T/.2).softmax(-1)
            if fusion=='single':
                w=t.zeros_like(a); w[:,0]=1
                return p[:,0],p,q,w,r,ref.js(p,r[:,None,:])
            if fusion in ('uniform','geometry'): a=t.zeros_like(a)
            if fusion in ('uniform','learned'): beta=0
            out,w,d=ref.fuse(p,a,r,beta,mode)
            return out,p,q,w,r,d
        def objective(self,o,y):
            p,heads,q,*_=o
            nll=-p[t.arange(len(y),device=y.device),y].clamp_min(1e-30).log().mean()
            head=-heads.gather(2,y[:,None,None].expand(-1,3,1)).clamp_min(1e-30).log().mean()
            return nll+.3*aux*head+.2*contrast*ref.supcon(q,y)+.1*brier*((p-F.one_hot(y,k))**2).sum(1).mean()
        @t.no_grad()
        def set_bank(self,q,y,ids,allowed):
            require(len(ids)==len(allowed) and set(ids)==set(allowed),'Full corrected training membership required')
            self.bank.copy_(ref.prototypes(q,y,ids,allowed,k)); self.bank_ready.fill_(True)
    return Canonical()

def verify(ref):
    t=ref.t; t.set_num_threads(1); t.manual_seed(481)
    t.use_deterministic_algorithms(True)
    checks=[]; counts={}
    def check(name,fn):
        try: checks.append(dict(test=name,status='PASS',detail=str(fn())))
        except Exception as e: checks.append(dict(test=name,status='FAIL',detail=str(e)))
    def parity():
        a=ref.Model(3).eval(); b=build(ref,3,3,224).eval()
        b.load_state_dict(a.state_dict(),strict=True)
        x=t.randn(2,3,224,224); y=t.tensor([0,1])
        a.bank_ready.fill_(True); b.bank_ready.fill_(True)
        for mode in ('full','head','geometry','both'):
            for beta in (0.,1.):
                p,q=a(x,beta,mode),b(x,beta,mode)
                for u,v in zip(p,q): t.testing.assert_close(u,v,atol=1e-6,rtol=1e-6)
                t.testing.assert_close(ref.loss(p,y),b.objective(q,y),atol=1e-6,rtol=1e-6)
        a.zero_grad(); b.zero_grad(); ref.loss(a(x),y).backward(); b.objective(b(x),y).backward()
        for (n,u),(m,v) in zip(a.named_parameters(),b.named_parameters()):
            require(n==m,'Parameter name mismatch'); t.testing.assert_close(u.grad,v.grad,atol=1e-6,rtol=1e-5)
        return '224 RGB: identical state structure, 8 forward settings, loss and parameter gradients'
    check('Phase07 original-size equivalence',parity)
    for name,(ch,k,*_) in DATA.items():
        for v in VAR:
            def run():
                model=build(ref,ch,k,64,v); model.eval()
                counts[(name,v)]=sum(p.numel() for p in model.parameters() if p.requires_grad)
                x=t.randn(2*k,ch,64,64); y=t.arange(2*k)%k
                ids=list(range(len(y)))
                with t.no_grad(): model.set_bank(model(x,0)[2],y,ids,ids)
                before=model.bank.clone(); model.train(); o=model(x,1); loss=model.objective(o,y); loss.backward()
                require(o[0].shape==(2*k,k),'Output shape')
                require(bool(t.isfinite(loss)) and all(bool(t.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None),'Nonfinite gradient/loss')
                require(all(p.grad is not None for p in model.parameters() if p.requires_grad),'Disconnected active parameter')
                t.testing.assert_close(o[0].sum(1),t.ones(len(y)))
                t.testing.assert_close(model.bank,before,atol=0,rtol=0)
                try: model.set_bank(o[2].detach(),y,ids[:-1]+[999],ids)
                except ValueError: pass
                else: raise ValueError('Foreign ID accepted')
                try: model.set_bank(o[2].detach(),y,ids[:-1]+[0],ids)
                except ValueError: pass
                else: raise ValueError('Duplicate ID accepted')
                if v=='A6': t.testing.assert_close(loss,ref.loss(o,y),atol=1e-6,rtol=1e-6)
                return f'64x64, {counts[(name,v)]} active parameters; finite gradients and normalized output'
            check(name+' '+v,run)
    return checks,counts

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--phase07-source',type=Path)
    ap.add_argument('--phase07-results',type=Path,help='Original Phase07B_Validation_Results.zip or report directory')
    ap.add_argument('--phase09b',type=Path)
    ap.add_argument('--phase10',type=Path)
    a=ap.parse_args(); root=a.root
    out=root/'outputs'/'Phase10B'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True,exist_ok=False)
    p7=a.phase07_source or root/'Code'/'07_Validate_Mathematics.py'
    p7r=a.phase07_results or root/'outputs'/'Phase07_MathValidation'
    p9=a.phase09b or root/'outputs'/'Phase09B'/RUN09
    p10=a.phase10 or root/'outputs'/'Phase10'/RUN10
    gates=[]; checks=[]; counts={}; norm_hash=None
    def gate(name,fn):
        try: gates.append(dict(check=name,status='PASS',detail=str(fn())))
        except Exception as e: gates.append(dict(check=name,status='BLOCKED',detail=str(e)))
    def old():
        def get(n):
            if p7r.is_dir(): return (p7r/n).read_text(encoding='utf-8-sig')
            with zipfile.ZipFile(p7r) as z: return z.read(n).decode('utf-8-sig')
        s=json.loads(get('08_summary.json')); r=list(csv.DictReader(get('01_test_results.csv').splitlines()))
        require(s['status']=='PASS' and s['passed']==30 and s['failed']==0 and len(r)==30 and all(x['status']=='PASS' for x in r),'Phase07 report mismatch')
        return '30 historical synthetic tests passed'
    gate('Phase07 historical evidence',old)
    def prior():
        s=readj(p10/'11_summary.json')
        require(s['status']=='CONDITIONAL_FUNCTIONAL_PASS' and s['source_sha256']==R10 and not s['test_scoring_performed'],'Phase10 evidence mismatch')
        require(not readc(p10/'10_errors.csv'),'Phase10 errors')
        return 'Phase10 smoke verified; superseded architecture'
    gate('Phase10 evidence',prior)
    def manifests():
        nonlocal norm_hash
        s=readj(p9/'07_summary.json')
        require(not s['manifest_only'] and s['review_queue']==0,'Not a complete adjudicated run')
        for name,(_,k,n,v,te,h) in DATA.items():
            f=p9/f'{name}_corrected_manifest.csv'; require(sha(f)==h,'Manifest mismatch '+name)
            rows=readc(f); seen=set(); ids=set(); ns=dict(train=0,val=0,test=0)
            for r in rows:
                i=(r['split'],int(r['index'])); ih=r['image_sha256']
                require(r['dataset']==name and 0<=int(r['label'])<k and i not in ids and ih not in seen,'Invalid/duplicate row')
                ids.add(i); seen.add(ih); ns[i[0]]+=1
            require(list(ns.values())==[n,v,te],'Split count mismatch')
        f=p9/'06_training_normalization.json'; stats=readj(f)
        for name,(ch,_,n,*_) in DATA.items():
            x=stats[name]; require(x['train_images']==n and len(x['mean'])==len(x['std'])==ch and all(math.isfinite(v) for v in x['mean']+x['std']) and all(v>0 for v in x['std']),'Normalization invalid')
        norm_hash=sha(f); return 'Pinned corrected manifests and training statistics'
    gate('Manifest integrity',manifests)
    def architecture():
        nonlocal checks,counts
        ref=load_ref(p7); checks,counts=verify(ref)
        require(all(x['status']=='PASS' for x in checks),'Executable equivalence/variant check failed')
        return f'{len(checks)} executable checks passed'
    gate('Restored model verification',architecture)
    train=dict(seeds=SEEDS,epochs=50,batch_size=64,optimizer='AdamW',lr=.001,weight_decay=.0001,
        schedule='cosine decay per optimizer step; no early stopping',warmup_epochs=5,
        sampling='Identical seeded class-balanced batches, replacement as needed; >=2 examples per class; ceil(Ntrain/64) updates/epoch. Log IDs; avoid duplicate within batch.',
        augmentation='None; native 64x64; train-only normalization; no pretraining',
        prototype='At end of epoch 5 onward: eval/no_grad full corrected train manifest exactly once, detach normalized class sums; beta=1 from epoch 6; freeze during next epoch. No val/test IDs.',
        selection='Highest validation macro one-vs-rest ROC-AUC; earliest epoch on tie; store model and matching bank; no test-driven changes',
        objective='Fused NLL + .3 head NLL + .2 SupCon + .1 Brier (only enabled terms); conventional baselines CE; B4 provisional uses matched coefficients',
        execution='GPU preferred; FP32; deterministic seed and logged environment; baseline adapters/loader implementation required before full runs')
    evaluation=dict(primary='Macro one-vs-rest ROC-AUC (binary positive-class ROC-AUC for PneumoniaMNIST)',
        secondary=['accuracy','balanced accuracy','macro F1','per-class sensitivity/specificity','macro PR-AUC','NLL','multiclass Brier','ECE 15 equal-width bins','confusion matrix','params','MACs','latency','peak memory'],
        statistic='Report mean and SD over 5 paired seeds; paired seed differences descriptive; exploratory exact paired sign-flip tests with Holm across predeclared contrasts per dataset; five seeds have limited resolution. No patient-level inference.',
        uncertainty='Image-level paired bootstrap on fixed test predictions, clearly conditional on image independence; omit or qualify intervals if group identity unavailable; no pooling seeds as independent images.',
        test_policy='One locked final test evaluation per configured run after all validation choices; no test feedback. Corrected protocol distinguished from official benchmark.',
        scope='Image-level benchmark, not clinical diagnosis or segmentation; patient independence not established.')
    arch=dict(status='PROPOSED_FREEZE',authority='Phase07B source',source_sha256=R07,
        native_size=64,encoder_channels=[32,32,64,96,128],encoded_shape=[4,4,128],
        ranks=[2,2,16],shared=128,projection=64,bilinear=128,heads=3,
        tau=.1,prototype_temperature=.2,beta=1,cosine_scale=10,head_weight=.3,contrastive_weight=.2,brier_weight=.1,
        native_adaptation='64 vs 224: feature map 4x4 vs 14x14, ranks 2x2 vs 4x4; grayscale first conv; all other equations preserved',
        phase10='Provisional architecture, not canonical; B4 comparator only',normalization_sha256=norm_hash)
    ab=[dict(id=v,residual=x[0],bilinear=x[1],contrast=x[2],fusion=x[3],brier=x[4],aux_head=x[5],
             description={'A0':'GAP linear shared baseline','A1':'Add tensor residual','A2':'Add bilinear','A3':'Add contrast','A4':'Add uniform multihead and auxiliary head loss','A5':'Add learned prototype-guided fusion','A6':'Full model','R1':'Remove residual reconstruction, retain compression','R2':'Remove bilinear','R3':'Remove SupCon','R4':'Remove geometry; learned logits only','R5':'Remove learned logits; geometry only','R6':'Uniform fusion','R7':'Remove auxiliary head loss'}[v]) for v,x in VAR.items()]
    matrix=[]; budget=[]
    for name,(_,_,n,_,_,h) in DATA.items():
        for v in list(VAR)+list(BASE):
            steps=math.ceil(n/64)
            for seed in SEEDS: matrix.append(dict(dataset=name,variant=v,seed=seed,epochs=50,steps_per_epoch=steps,manifest_sha256=h,phase='PLANNED',test_locked=True))
            budget.append(dict(dataset=name,variant=v,runs=len(SEEDS),optimizer_updates=steps*50*len(SEEDS),
                               active_parameters=counts.get((name,v),'NOT_PROFILED'),prototype_passes=46*len(SEEDS) if v in VAR and VAR[v][3] in ('adaptive','geometry') else 0))
    contrib=[dict(contribution=c,contrast=x,interpretation=y) for c,x,y in [
        ('Residual','A1-A0; A6-R1','Residual path conditional on retained compression in R1'),
        ('Bilinear','A2-A1; A6-R2','Projected quadratic descriptor'),('Contrastive','A3-A2; A6-R3','SupCon auxiliary objective'),
        ('Multihead','A4-A3','Joint effect of additional heads and supervision'),('Geometry','A6-R4','Prototype disagreement beyond learned logits'),
        ('Learned fusion','A6-R5; A6-R6','Learned logits and adaptive versus uniform'),('Brier','A6-A5','Brier objective'),
        ('Auxiliary supervision','A6-R7','Head NLL'),('Efficiency','A6 vs B1-B4','Measured accuracy/cost trade-off')]]
    gates += [dict(check='Patient independence',status='LIMITATION',detail='Not verified; image-level scope only'),
              dict(check='Full training implementation',status='PENDING',detail='Verify actual sampler, full prototype cache, baseline adapters, GPU and checkpoints in Phase11 pilot'),
              dict(check='Final protocol approval',status='PENDING',detail='Author review required; no automatic authorization')]
    verdict='BLOCKED' if any(x['status']=='BLOCKED' for x in gates) else 'PROTOCOL_DRAFT_READY'
    writec(out/'01_phase07_equation_mapping.csv',[dict(id=i,component=c,phase07=p,phase10=q,decision=d) for i,c,p,q,d in MAP])
    writec(out/'02_implementation_equivalence.csv',checks)
    writej(out/'03_final_architecture.json',arch)
    writec(out/'04_contribution_mapping.csv',contrib)
    writec(out/'05_ablation_configurations.csv',ab)
    writec(out/'06_competing_architectures.csv',[dict(id=k,definition=v,implementation='PENDING_PHASE11') for k,v in BASE.items()])
    writej(out/'07_training_protocol.json',train); writej(out/'08_evaluation_protocol.json',evaluation)
    writec(out/'09_experiment_matrix.csv',matrix); writec(out/'10_computational_budget.csv',budget)
    writec(out/'11_readiness_checks.csv',gates)
    s=dict(status=verdict,checks_passed=sum(x['status']=='PASS' for x in checks),checks_total=len(checks),
           planned_runs=len(matrix),optimizer_updates=sum(x['optimizer_updates'] for x in budget),
           source_sha256=sha(Path(__file__)),phase07_source=str(p7),phase09b=str(p9),phase10=str(p10),
           full_training_authorized=False,test_scoring_performed=False,patient_independence_verified=False)
    writej(out/'12_summary.json',s)
    (out/'13_Phase10B_Report.md').write_text(f'# Phase 10B\n\n{verdict}\n\n{len(matrix)} planned runs. Phase07 is authoritative; native 64 adaptation is explicit. No test scoring or full training. Baselines and full training engine pending pilot.\n',encoding='utf-8')
    print(json.dumps(s,indent=2)); print(out)
    return int(verdict=='BLOCKED')

if __name__=='__main__': raise SystemExit(main())
