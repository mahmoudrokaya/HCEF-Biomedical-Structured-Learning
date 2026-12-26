"""Biomedical HCE-F development only. Run from Experiments/Code."""
import os, argparse, hashlib, importlib.util, math, time, zipfile, traceback
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
cli=argparse.ArgumentParser()
cli.add_argument("--root",type=Path,default=Path(__file__).resolve().parent.parent)
cli.add_argument("--fixture",action="store_true")
cli.add_argument("--resume",help="Existing refinement run directory name")
args=cli.parse_args()
root=args.root.resolve()
code=root/"Code"
base=root/"outputs"
fake=args.fixture
def check(ok,msg):
    if not ok: raise ValueError(msg)
def load(name,expected=None):
    path=code/(name+".py")
    if expected:
        check(hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==expected,name)
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
a=load("11A_Biomedical_Training_Pilot","52964398292d2ecfa851d78c1a1b143663471500bb6acccfe334dd39ff1b9c28")
H='52964398292d2ecfa851d78c1a1b143663471500bb6acccfe334dd39ff1b9c28'
P='52505d6d59d6b5f3c70c2981dd662eb0dec8ecef1add1c2a3fc74034bcc57ca8'
N='b2d567e1dbc6ecd616b9458dd3af85c311174c600e719ddbbc8b6cc38f73f196'
PLAN={'pneumoniamnist':['B2','A6','B1','B4'],'organamnist':['A6','B4'],'pathmnist':['A6']}
GRID=[0,.25,.5,1,2,4,8,16]
FILES=['last','best_validation']
def discover():
    expected={(n,v,i) for n,vs in PLAN.items() for v in vs for i in range(1,21)}
    for f in sorted((base/'Phase11C').glob('*/summary.json'),reverse=True):
        q=f.parent
        try:
            s=a.readj(f)
            if s['mode']!=mode: continue
            c=a.readj(q/'config.json')
            pc=c['pilot_config']
            check(s['status'] in (['SYNTHETIC_ONLY'] if synthetic else ['REVIEW_READY','REVIEW_REQUIRED'])
                  and s['errors']==0 and s['diagnostic_epochs']==140 and not a.readc(q/'errors.csv')
                  and s['test_scoring_performed'] is False and s['full_training_authorized'] is False,'status')
            check(c['mode']==mode and c['plan']==PLAN and c['pilot']=='20261217T143035_594086Z'
                  and pc['seed']==481 and pc['warmup']==5,'configuration')
            if not synthetic:
                check(pc['mode']=='BIOMEDICAL_PILOT' and pc['source_sha256']==H and
                      pc['phase10b_summary_sha256']==P and pc['normalization_sha256']==N
                      and pc['test_scoring_performed'] is False,'provenance')
            rows=a.readc(q/'epochs.csv')
            index={(r['dataset'],r['variant'],int(r['epoch'])):r for r in rows}
            check(len(rows)==140 and set(index)==expected,'coverage')
            for n,vs in PLAN.items():
                for v in vs:
                    folder=q/n/v
                    for file in FILES:
                        check((folder/(file+'.pt')).stat().st_size>0,'empty checkpoint')
                    hist=a.readj(folder/'history.json')
                    check(len(hist)==20,'history')
                    for i,r in enumerate(hist,1):
                        row=index[n,v,i]
                        check(r['epoch']==i and r['dataset']==n and r['variant']==v and r['seed']==481
                              and r['auc']==float(row['auc']) and r['macro_f1']==float(row['macro_f1'])
                              and r['beta']==int(v in ('A6','B4') and i>5),'history mismatch')
            return q,c
        except Exception as ex:
            R['skipped'].append(dict(run=q.name,reason=str(ex)))
    raise ValueError('No complete matching Phase11C execution')

def parts(m,x,v):
    if v=='A6':
        cache=[]
        hook=m.adapt.register_forward_hook(lambda mod,inputs,z:cache.append(z))
        try: o=m(x,beta=1.)
        finally: hook.remove()
        p,h,q,w,r,js=o
        logits=cache[0]
    else:
        o=m(x)
        p,h,q,w=o['p'],o['heads'],o['z'],o['weights']
        r=(q@m.prototypes.T/b10.CFG['prototype_temperature']).softmax(1)
        js=b10.js(h,r[:,None,:])/math.log(2)
        logits=t.zeros_like(js)
    return p,h,q,w,r,js,logits,o


t,np=a.t,a.np
a.seed_all(481,2)
d=t.device("cpu" if fake else "cuda")
check(fake or t.cuda.is_available(),"CUDA required for biomedical run")
pb=a.load_module(code/"10B_Architecture_Protocol_Finalization.py",a.H10B,"pb")
b=a.load_module(code/"10_HCEF_Architecture_Implementation.py",a.H10,"b10")
ref=pb.load_ref(code/"07_Validate_Mathematics_verified.py")
b10,synthetic,mode=b,fake,"synthetic" if fake else "diagnostic20"
p9=base/"Phase09B"/a.RUN09B
parent=base/"Contribution_Refinement"
rid=args.resume or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
check(Path(rid).name==rid and rid not in (".",".."),"Invalid run name")
out=parent/rid
if args.resume: check((out/"config.json").is_file(),"Unknown run")
else: out.mkdir(parents=True)
print("Run",rid,flush=True)
R=defaultdict(list)
keys=["auc","accuracy","macro_f1","balanced_accuracy","nll","brier","ece"]
stop=7 if fake else 12
arms=["R4","A6","Gate"]
def read(path):
    return t.load(path,map_location="cpu",weights_only=True)
def lineage():
    run,cfg=discover()
    if not fake:
        check(run.name=="20261217T191617_162866Z" and a.sha(p9/"06_training_normalization.json")==N
              and a.sha(base/"Phase10B"/a.RUN10B/"12_summary.json")==P,"Upstream mismatch")
    for f in sorted((base/"Phase11D").glob("*/summary.json"),reverse=True):
        s=a.readj(f)
        if s.get("phase11c")!=run.name or s.get("status")!=("SYNTHETIC_ONLY" if fake else "MECHANISM_REVIEW_READY"): continue
        check(s["config"]==cfg and all(s[x] is False for x in
              ["test_scoring_performed","training_performed","full_training_authorized"]),"11D provenance")
        rows=a.readc(f.parent/"replay.csv")
        idx={(r["dataset"],r["model"],r["checkpoint"]):r for r in rows}
        expected={(n,v,l) for n,vs in PLAN.items() for v in vs if v in ("A6","B4") for l in FILES}
        check(set(idx)==expected and len(rows)==10,"Replay coverage")
        for (n,v,l),r in idx.items():
            check(a.sha(run/n/v/(l+".pt"))==r["sha256"],"Checkpoint hash "+n+v+l)
        return run,f.parent,idx
    raise ValueError("No matching completed Phase11D")
def entropy(p):
    return (-(p*p.clamp_min(1e-30).log()).sum(1,keepdim=True)/math.log(p.size(1))).clamp(0,1)
def gate(p,r):
    return p+.25*entropy(p)*(r-p)
def candidates(h,r,J,L):
    def mix(z): return (z.softmax(1).unsqueeze(2)*h).sum(1)
    p=mix(L-J)
    z=J-J.mean(1,keepdim=True)
    g=z/(z.square().mean(1,keepdim=True)+1e-6).sqrt()
    u=entropy(mix(L))
    return dict(native=p,centered=mix(L-z),off=mix(L),uniform=h.mean(1),
                temp4=mix(L/4),temp16=mix(L/16),normalized=mix(L-g),
                conditional=mix(L-u*g),temp4norm=mix(L/4-g),temp4cond=mix(L/4-u*g),
                direct=p+.25*(r-p),Gate=gate(p,r),prototype=r)
def compare(tag,y,p,q):
    k=p.shape[1]
    met=a.metrics(y.numpy(),p.numpy(),k)
    i,j=p.argmax(1),q.argmax(1)
    good,bad=(i==y)&(j!=y),(i!=y)&(j==y)
    for c in range(k):
        mask=y==c
        R["classes"].append(dict(tag,cls=c,n=int(mask.sum()),fixed=int(good[mask].sum()),
            harmed=int(bad[mask].sum()),recall=met["sensitivity"][c],specificity=met["specificity"][c]))
    return dict(tag,changed=int((i!=j).sum()),fixed=int(good.sum()),harmed=int(bad.sum()),
                tv=float((p-q).abs().sum(1).mean()/2),**{k:met[k] for k in keys})
def probe(m,ds,k,bs,tag):
    train=a.Indexed(ds["train"])
    ids=a.balanced(train,k,bs,3,481,20)
    params=list(x for x in m.parameters() if x.requires_grad)
    for i,(x,y,_) in enumerate(a.DataLoader(train,batch_sampler=ids)):
        p,h,q,w,r,J,L,o=parts(m,x.to(d),"A6")
        for name,v in candidates(h,r,J,L).items():
            loss=m.objective((v,*o[1:]),y.to(d))
            gs=t.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
            g=t.cat([(t.zeros_like(x) if z is None else z).flatten() for x,z in zip(params,gs)])
            check(t.isfinite(g).all(),"Gradient")
            if name=="native": baseline=g
            R["gradients"].append(dict(tag,batch=i,candidate=name,norm=float(g.norm()),
                cosine=float(t.nn.functional.cosine_similarity(g,baseline,dim=0)),
                relative=float((g-baseline).norm()/baseline.norm().clamp_min(1e-12))))
    with t.no_grad():
        for name,fn in [("native",lambda:m(x.to(d),beta=1)[0]),
                        ("Gate",lambda:predict(m,x.to(d),"Gate",1)[0])]:
            times=[]
            for j in range(13):
                a.sync(d)
                start=time.perf_counter()
                fn()
                a.sync(d)
                if j>=3: times.append((time.perf_counter()-start)*1000)
            R["timing"].append(dict(tag,candidate=name,batch=bs,median_ms=float(np.median(times))))
def predict(m,x,arm,beta):
    o=m(x,beta=beta)
    return (gate(o[0],o[4]),*o[1:]) if arm=="Gate" and beta else o
def frozen(n,v,label,row,ds,ch,k,bs):
    m=a.make_model(pb,b,ref,v,ch,k).to(d)
    ck=read(run/n/v/(label+".pt"))
    check(ck["epoch"]==int(row["epoch"]),"Epoch")
    m.load_state_dict(ck["model"])
    m.eval()
    if fake and row["bank_origin"]=="synthetic_training_refresh":
        a.refresh(pb,ref,m,v,a.Indexed(ds["train"]),k,bs,d)
    tag=dict(dataset=n,model=v,checkpoint=label,epoch=ck["epoch"])
    chunks=[]
    with t.no_grad():
        for x,y in a.DataLoader(ds["val"],batch_size=bs):
            p,h,_,_,r,J,L,_=parts(m,x.to(d),v)
            chunks.append([y,p.cpu(),h.cpu(),r.cpu(),J.cpu(),L.cpu()])
    y,p,h,r,J,L=[t.cat(z) for z in zip(*chunks)]
    actual=p if float(row["saved_beta"]) else (h*L.softmax(1)[:,:,None]).sum(1)
    met=a.metrics(y.numpy(),actual.numpy(),k)
    err=max(abs(met[z]-float(row[z])) for z in keys)
    check(err<1e-5,"Replay mismatch "+str(tag))
    R["replay"].append(dict(tag,max_error=err,sha256=row["sha256"]))
    if v!="A6": return
    C=candidates(h,r,J,L)
    for j in ("native","centered"):
        t.testing.assert_close(C[j],p,atol=2e-6,rtol=1e-5)
    # Oracle outcomes are computed after inference and never enter routing.
    ok=p.argmax(1)==y
    oracle=(h.argmax(2)==y[:,None]).any(1)
    proto=r.argmax(1)==y
    R["oracle"].append(dict(tag,n=len(y),head_ceiling=float(oracle.float().mean()),
        head_opportunities=int((~ok&oracle).sum()),prototype_opportunities=int((~ok&proto).sum()),
        proto_disagreement=int((r.argmax(1)!=p.argmax(1)).sum()),
        combined_ceiling=float((ok|oracle|proto).float().mean())))
    for name,z in C.items():
        R["frozen"].append(compare(dict(tag,candidate=name,stage="frozen"),y,z,p))
    for i,j in combinations(C,2):
        R["redundancy"].append(dict(tag,left=i,right=j,max_abs=float((C[i]-C[j]).abs().max()),
            changed=int((C[i].argmax(1)!=C[j].argmax(1)).sum())))
    probe(m,ds,k,bs,tag)
def train(n,ds,ch,k,bs):
    trainset=a.Indexed(ds["train"])
    steps=1 if fake else math.ceil(len(trainset)/bs)
    predictions={}
    folder=out/n
    folder.mkdir(exist_ok=True)
    # Warmup is identical through epoch five. Each branch inherits Adam and scheduler state.
    for arm in ["shared"]+arms:
        v="R4" if arm=="R4" else "A6"
        a.seed_all(481,2)
        m=a.make_model(pb,b,ref,v,ch,k).to(d)
        opt=t.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
        sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,50*steps)
        path=folder/(arm+".pt")
        source=path if path.exists() else folder/"shared.pt"
        hist=[]
        end=5 if arm=="shared" else stop
        if source.exists():
            ck=read(source)
            check(ck["sig"]==sig and ck["arm"]==source.stem and ck["dataset"]==n,"Recovery")
            m.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            if source==path: hist=ck["history"]
            if v=="R4":
                m.bank.zero_()
                m.bank_ready.fill_(False)
        start=1 if arm=="shared" else 6
        # All arms restart each epoch with the same sampler and dropout RNG.
        for epoch in range(start+len(hist),end+1):
            a.seed_all(481+epoch,2)
            ids=a.balanced(trainset,k,bs,steps,481,epoch)
            actual=np.array([[trainset.records[j][0] for j in batch] for batch in ids],dtype="<i8")
            digest=hashlib.sha256(actual.tobytes()).hexdigest()
            beta=int(epoch>5 and v=="A6")
            m.train()
            total=0.
            begin=time.perf_counter()
            for x,y,_ in a.DataLoader(trainset,batch_sampler=ids):
                opt.zero_grad(set_to_none=True)
                o=predict(m,x.to(d),arm,beta)
                loss=m.objective(o,y.to(d))
                check(t.isfinite(loss),"Training loss")
                loss.backward()
                grads=[p.grad for p in m.parameters() if p.requires_grad]
                check(all(g is not None for g in grads) and t.isfinite(t.stack([g.norm() for g in grads])).all(),"Training gradient")
                opt.step()
                sched.step()
                total+=float(loss.detach())
            if v=="A6" and epoch>=5: a.refresh(pb,ref,m,v,trainset,k,bs,d)
            a.sync(d)
            hist.append(dict(dataset=n,arm=arm,epoch=epoch,steps=steps,loss=total/steps,
                beta=beta,ids_sha256=digest,seconds=time.perf_counter()-begin))
            a.save(path,dict(sig=sig,arm=arm,dataset=n,model=a.cpu_state(m),opt=opt.state_dict(),
                             sched=sched.state_dict(),history=hist))
            print(n,arm,epoch,round(total/steps,5),flush=True)
        check([z["epoch"] for z in hist]==list(range(start,end+1)),"History")
        R["training"].extend(hist)
        if arm=="shared": continue
        m.eval()
        with t.no_grad():
            pairs=[(y,predict(m,x.to(d),arm,int(v=="A6"))[0].cpu())
                   for x,y in a.DataLoader(ds["val"],batch_size=bs)]
        y,p=[t.cat(z) for z in zip(*pairs)]
        if predictions: check(t.equal(Y,y),"Validation order")
        Y=y
        predictions[arm]=p
    for epoch in range(6,stop+1):
        hashes=[r["ids_sha256"] for r in R["training"] if r["dataset"]==n and r["epoch"]==epoch]
        check(len(hashes)==3 and len(set(hashes))==1,"Unmatched schedules")
    for name,z in predictions.items():
        R["validation"].append(compare(dict(dataset=n,candidate=name,stage="trained",epoch=stop),Y,z,predictions["A6"]))
    for left,right in [("A6","R4"),("Gate","A6"),("Gate","R4")]:
        l,r=[next(x for x in R["validation"] if x["dataset"]==n and x["candidate"]==j) for j in (left,right)]
        u,w=[predictions[j].argmax(1)==Y for j in (left,right)]
        R["decision"].append(dict(dataset=n,contrast=left+" minus "+right,fixed=int((u&~w).sum()),
              harmed=int((~u&w).sum()),**{z:l[z]-r[z] for z in keys}))
def finish():
    for contrast in sorted(set(x["contrast"] for x in R["decision"])):
        rows=[r for r in R["decision"] if r["contrast"]==contrast]
        check(len(rows)==3,"Datasets")
        for key in keys:
            scale=-1 if key in ("nll","brier","ece") else 1
            vals=[z[key] for z in rows]
            R["consistency"].append(dict(contrast=contrast,metric=key,mean_delta=sum(vals)/3,
                 favorable=sum(x*scale>0 for x in vals),ties=vals.count(0),adverse=sum(x*scale<0 for x in vals)))
    check(len(R["validation"])==9 and len(R["replay"])==10 and len(R["frozen"])==78
          and len(R["gradients"])==234 and len(R["decision"])==9,"Incomplete")
summary=dict(status="BLOCKED",synthetic=fake,test_scoring_performed=False,full_training_authorized=False,
             automatic_selection=False,patient_independence_verified=False)
try:
    run,prior,replay=lineage()
    sig=dict(phase11c=run.name,phase11d=prior.name,replay=a.sha(prior/"replay.csv"),
        script=a.sha(Path(__file__)),torch=str(t.__version__),
        device="cpu" if fake else t.cuda.get_device_name(),fixture=fake,seed=481,stop=stop,
        schedule=50,warmup=5,gate_max=.25,arms=arms)
    if args.resume and a.readj(out/"config.json")!=sig:
        raise SystemExit("Resume configuration mismatch. Original run preserved.")
    else: a.writej(out/"config.json",sig)
    cache=out/"frozen.json"
    for stage in ["frozen","training"]:
        if stage=="frozen" and cache.exists():
            saved=a.readj(cache)
            check(saved["sig"]==sig and len(saved["reports"]["replay"])==10,"Recovery cache")
            R.update(saved["reports"])
            continue
        for n,vs in PLAN.items():
            sp=b.SPEC[n]
            ch,k=sp[:2]
            bs=2*k if fake else 64
            ds=b.synthetic(ch,k,2,481,out,n) if fake else b.open_data(root/"data"/n/(n+"_64.npz"),sp,*b.manifest(p9,n,sp))
            check(set(ds)=={"train","val"} and all(ds[s].split==s for s in ds),"Split guard")
            if stage=="frozen":
                for v in vs:
                    if v in ("A6","B4"):
                        for l in FILES:
                            print(n,v,l,flush=True)
                            frozen(n,v,l,replay[n,v,l],ds,ch,k,bs)
            else: train(n,ds,ch,k,bs)
            del ds
        if stage=="frozen": a.writej(cache,dict(sig=sig,reports=R))
    finish()
    summary["status"]="SYNTHETIC_ONLY" if fake else "CONTRIBUTION_REVIEW_READY"
except Exception:
    summary["error"]=traceback.format_exc()
    print(summary["error"])
summary["rows"]={k:len(v) for k,v in R.items()}
files=[]
for name,rows in R.items():
    file=out/(name+".csv")
    a.writec(file,rows)
    files.append(file)
a.writej(out/"summary.json",summary)
archive=out/"Contribution_Review.zip"
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    for file in files+[out/"summary.json",out/"config.json"]:
        if file.exists(): z.write(file,file.name)
with zipfile.ZipFile(archive) as z: check(z.testzip() is None,"CRC")
print(summary["status"],archive)
raise SystemExit(int(summary["status"]=="BLOCKED"))
