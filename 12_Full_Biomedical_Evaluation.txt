"""HCE-F Package 2. Train and validate only. Python 3.10+.
Run python 12_Full_Biomedical_Evaluation.py from Experiments/Code.
Repeat the command to resume. --fixture is isolated and uses synthetic data.
"""
import os, argparse, hashlib, importlib.util, json, math, time, traceback, zipfile
from pathlib import Path
from datetime import datetime, timezone
from statistics import mean, stdev
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument("--root",type=Path,default=Path(__file__).resolve().parent.parent)
cli.add_argument("--fixture",action="store_true")
cli.add_argument("--plan-only",action="store_true")
args=cli.parse_args()
fake=args.fixture
root=args.root.resolve()
code=root/"Code"
base=root/"outputs"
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
t,np=a.t,a.np
pb=a.load_module(code/"10B_Architecture_Protocol_Finalization.py",a.H10B,"pb")
b=a.load_module(code/"10_HCEF_Architecture_Implementation.py",a.H10,"b10")
ref=pb.load_ref(code/"07_Validate_Mathematics_verified.py")
p9=base/"Phase09B"/a.RUN09B
models="A6 R4 R6 R1 R2 R3 A5 A0 B4 B1 B2 B3".split()
seeds=[481] if fake else pb.SEEDS
epochs=6 if fake else 50
device=t.device("cpu" if fake else "cuda")
metrics="auc macro_f1 balanced_accuracy accuracy macro_ap nll brier ece".split()
review="455363ff91e217d15e247807b2faa4bc80e55c724fffd2fe1758e95c92c7d2d6"
def provenance():
    if fake: return "fixture"
    check(a.sha(p9/"06_training_normalization.json")==N and
          a.sha(base/"Phase10B"/a.RUN10B/"12_summary.json")==P,"Upstream records changed")
    for z in sorted((base/"Contribution_Refinement").glob("*/Contribution_Review.zip"),reverse=True):
        if a.sha(z)==review:
            with zipfile.ZipFile(z) as f:
                s=json.loads(f.read("summary.json"))
                check(f.testzip() is None and s["status"]=="CONTRIBUTION_REVIEW_READY" and
                      s["test_scoring_performed"] is False and not s["synthetic"],"Review status")
            return z.parent.name
    raise ValueError("Expected the original reviewed Contribution_Review.zip in outputs/Contribution_Refinement/<run>/")
def stamp(): return datetime.now(timezone.utc).isoformat()
def read(p): return t.load(p,map_location="cpu",weights_only=True)
def atomic_np(path,**kw):
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as f: np.savez_compressed(f,**kw)
    os.replace(tmp,path)
def data(n):
    sp=b.SPEC[n]
    if fake: ds=b.synthetic(*sp[:2],2,481,out,n)
    else: ds=b.open_data(root/"data"/n/(n+"_64.npz"),sp,*b.manifest(p9,n,sp))
    check(set(ds)=={"train","val"} and all(ds[s].split==s for s in ds),"Split mismatch")
    return a.Indexed(ds["train"]),a.Indexed(ds["val"])
def schedule(folder,train,k,batch,steps,seed,e):
    ids=a.balanced(train,k,batch,steps,seed,e)
    actual=np.array([[train.records[i][0] for i in row] for row in ids],dtype="<i8")
    f=folder/("ids_%02d.npz"%e)
    if f.exists():
        with np.load(f,allow_pickle=False) as saved:
            check(np.array_equal(saved["indices"],actual),"Training IDs changed")
    else: atomic_np(f,indices=actual)
    return ids,hashlib.sha256(actual.tobytes()).hexdigest()
@t.no_grad()
def evaluate(m,v,val,k,batch,beta,condition="clean"):
    check(val.split=="val","Validation only")
    m.eval()
    rng=t.Generator().manual_seed(90210)
    preds,labels,idx=[],[],[]
    elapsed=0.
    for x,y,i in a.DataLoader(val,batch_size=batch,shuffle=False):
        if condition=="noise": x=x+.1*t.randn(x.shape,generator=rng)
        if condition=="contrast": x=x*.8
        x=x.to(device)
        a.sync(device)
        start=time.perf_counter()
        if v in pb.VAR: p=m(x,beta=beta)[0]
        elif v=="B4":
            ready=bool(m.ready)
            if not beta: m.ready.fill_(False)
            try: p=m(x)["p"]
            finally: m.ready.fill_(ready)
        else: p=m(x).softmax(1)
        a.sync(device)
        elapsed+=time.perf_counter()-start
        preds.append(p.cpu())
        labels.append(y)
        idx.append(i)
    y,p,i=[t.cat(x).numpy() for x in (labels,preds,idx)]
    check(list(zip(i.tolist(),y.tolist()))==list(map(tuple,val.records)),"Validation order")
    return a.metrics(y,p,k),dict(y=y,p=p,indices=i),1000*elapsed/len(y)
def job(row,train,val):
    n,v,seed=row["dataset"],row["variant"],row["seed"]
    ch,k=b.SPEC[n][:2]
    batch,steps=row["batch"],row["steps"]
    folder=out/n/str(seed)/v
    folder.mkdir(parents=True,exist_ok=True)
    done=folder/"completed.json"
    last,best,history,preds=[folder/x for x in ("last.pt","best.pt","epochs.json","val.npz")]
    sig=dict(row,protocol=protocol)
    if done.exists():
        result=a.readj(done)
        check(result["sig"]==sig and all(a.sha(folder/f)==h for f,h in result["files"].items()),"Completed files changed")
        return result
    a.seed_all(seed,2)
    m=a.make_model(pb,b,ref,v,ch,k).to(device)
    params=[p for p in m.parameters() if p.requires_grad]
    opt=t.optim.AdamW(params,lr=.001,weight_decay=.0001)
    sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs*steps)
    hist=[]
    winner=None
    if last.exists():
        ck=read(last)
        check(ck["sig"]==sig,"Resume mismatch")
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["scheduler"])
        hist,winner=ck["history"],ck["winner"]
        check(len(hist)==ck["epoch"] and sched.last_epoch==len(hist)*steps,"Resume position")
        del ck
    for e in range(len(hist)+1,epochs+1):
        # Independent epoch RNG prevents prototype passes from shifting later epochs.
        a.seed_all(seed*1000+e,2)
        ids,digest=schedule(folder.parent,train,k,batch,steps,seed,e)
        beta=int(e>5 and a.uses_bank(pb,v))
        m.train()
        if not fake: t.cuda.reset_peak_memory_stats(device)
        a.sync(device)
        start=time.perf_counter()
        total=t.zeros((),device=device)
        for x,y,_ in a.DataLoader(train,batch_sampler=ids):
            opt.zero_grad(set_to_none=True)
            p,loss=a.forward(pb,b,m,v,x.to(device),y.to(device),beta)
            loss.backward()
            grads=[q.grad for q in params]
            check(all(g is not None for g in grads),"Missing gradient")
            finite=t.isfinite(t.stack([g.norm() for g in grads])).all()
            check(bool(finite & t.isfinite(loss) & t.isfinite(p).all()),"Nonfinite step")
            opt.step()
            sched.step()
            total+=loss.detach()
        a.sync(device)
        seconds=time.perf_counter()-start
        count=0
        if e>=5 and a.uses_bank(pb,v):
            count=a.refresh(pb,ref,m,v,train,k,batch,device)
            check(count==len(train),"Bank coverage")
        met,_,lat=evaluate(m,v,val,k,batch,beta)
        if winner is None or met["auc"]>winner["metrics"]["auc"]:
            winner=dict(epoch=e,beta=beta,metrics=met,model=a.cpu_state(m))
        hist.append(dict(epoch=e,beta=beta,ids_sha256=digest,prototype_n=count,
            loss=float(total)/steps,lr=opt.param_groups[0]["lr"],training_seconds=seconds,
            seconds=time.perf_counter()-start,ms_per_image=lat,
            peak_bytes=0 if fake else t.cuda.max_memory_allocated(device),**met))
        a.save(last,dict(sig=sig,epoch=e,model=a.cpu_state(m),opt=opt.state_dict(),
                         scheduler=sched.state_dict(),history=hist,winner=winner))
        a.writej(history,hist)
        print(n,seed,v,e,"AUC",round(met["auc"],6),"best",winner["epoch"],flush=True)
    a.writej(history,hist)
    check(len(hist)==epochs and winner["epoch"]==max(hist,key=lambda x:x["auc"])["epoch"],"Selection")
    a.save(best,dict(sig=sig,**winner))
    chosen=read(best)
    m.load_state_dict(chosen["model"])
    tests=[]
    for cond in ["clean","noise","contrast"]:
        met,arr,lat=evaluate(m,v,val,k,batch,chosen["beta"],cond)
        if cond=="clean":
            check(all(abs(met[z]-chosen["metrics"][z])<1e-6 for z in metrics),"Replay drift")
            atomic_np(preds,**arr)
        tests.append(dict(condition=cond,ms_per_image=lat,**met))
    result=dict(sig=sig,files={f.name:a.sha(f) for f in (best,history,preds)},
                epoch=chosen["epoch"],beta=chosen["beta"],parameters=sum(p.numel() for p in params),
                evaluations=tests,seconds=sum(x["seconds"] for x in hist),
                peak_bytes=max(x["peak_bytes"] for x in hist))
    a.writej(done,result)
    # Discard only this job's temporary optimizer state after committing the selected model.
    last.unlink()
    return result
def report():
    grouped=[]
    contrasts=[]
    for n in pb.DATA:
        for v in models:
            rows=[r for r in scores if r["dataset"]==n and r["variant"]==v and r["condition"]=="clean"]
            if not rows: continue
            stats={}
            for key in metrics:
                x=[r[key] for r in rows]
                stats[key+"_mean"]=mean(x)
                stats[key+"_sd"]=stdev(x) if len(x)>1 else None
            grouped.append(dict(dataset=n,variant=v,seeds=len(rows),**stats))
            if v=="A6": continue
            for r in rows:
                z=next(i for i in scores if i["dataset"]==n and i["seed"]==r["seed"] and
                       i["condition"]=="clean" and i["variant"]=="A6")
                contrasts.append(dict(dataset=n,seed=r["seed"],against=v,
                    **{key:z[key]-r[key] for key in metrics}))
    for name,rows in dict(validation=scores,aggregates=grouped,A6_minus=contrasts,locked_models=locks,epochs=logs).items():
        a.writec(out/(name+".csv"),rows)
    a.writej(out/"summary.json",summary)
    zipname=out/"Full_Evaluation_Review.zip"
    with zipfile.ZipFile(zipname.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():
            if f.suffix in (".json",".csv"): z.write(f,f.name)
    os.replace(zipname.with_suffix(".tmp"),zipname)
    with zipfile.ZipFile(zipname) as z: check(z.testzip() is None,"Archive")
    print(summary["status"],zipname)
plan=[]
for n in ("pneumoniamnist","organamnist","pathmnist"):
    for seed in seeds:
        for v in models if not fake or n=="pneumoniamnist" else ["A6"]:
            plan.append(dict(dataset=n,seed=seed,variant=v,batch=2*b.SPEC[n][1] if fake else 64,
                steps=1 if fake else math.ceil(pb.DATA[n][2]/64),epochs=epochs))
updates=sum(x["steps"]*epochs for x in plan)
print(len(plan),"jobs",updates,"optimizer updates",flush=True)
if args.plan_only: raise SystemExit(0)
check(fake or t.cuda.is_available(),"CUDA required")
cfg=dict(parent=provenance(),review=None if fake else review,synthetic=fake,source=a.sha(Path(__file__)),
         torch=str(t.__version__),torchvision=str(a.torchvision.__version__),gpu="cpu" if fake else t.cuda.get_device_name(),
         reference=pb.R07,pilot=H,architecture=a.H10,protocol_source=a.H10B,
         plan=plan,primary="validation macro OVR AUC, binary positive class AUC, earliest tie",
         main_contrast="A6 minus R4",robustness="validation only, normalized noise SD 0.1 or contrast factor 0.8",
         test_locked=True,patient_independence_verified=False)
protocol=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
out=base/"Phase12"/(("fixture_" if fake else "full_")+protocol[:12])
out.mkdir(parents=True,exist_ok=True)
print(out,flush=True)
if (out/"config.json").exists(): check(a.readj(out/"config.json")==cfg,"Protocol mismatch")
a.writej(out/"config.json",cfg)
a.writec(out/"plan.csv",plan)
summary=dict(status="RUNNING",planned=len(plan),completed=0,optimizer_updates_planned=updates,
             test_scoring_performed=False,synthetic=fake,protocol=protocol)
scores,locks,logs=[],[],[]
current=None
try:
    for i,row in enumerate(plan,1):
        n=row["dataset"]
        if current!=n:
            train=val=None
            train,val=data(n)
            current=n
        print("Job",i,"of",len(plan),row,flush=True)
        result=job(row,train,val)
        relative=Path(n)/str(row["seed"])/row["variant"]
        locks.append(dict(row,folder=relative.as_posix(),epoch=result["epoch"],beta=result["beta"],
                    parameters=result["parameters"],seconds=result["seconds"],peak_bytes=result["peak_bytes"],
                    **result["files"]))
        logs.extend(dict(row,**r) for r in a.readj(out/relative/"epochs.json"))
        scores.extend(dict(row,selected_epoch=result["epoch"],**r) for r in result["evaluations"])
        summary.update(completed=i,updated=stamp())
        a.writej(out/"summary.json",summary)
    hashes={}
    for r in logs:
        k=r["dataset"],r["seed"],r["epoch"]
        check(hashes.setdefault(k,r["ids_sha256"])==r["ids_sha256"],"Pairing failure")
    check(len(logs)==len(plan)*epochs and len(scores)==3*len(plan),"Coverage")
    summary["status"]="SYNTHETIC_ONLY" if fake else "VALIDATION_COMPLETE_TEST_LOCKED"
except BaseException:
    summary.update(status="INTERRUPTED",error=traceback.format_exc())
    raise
finally: report()
