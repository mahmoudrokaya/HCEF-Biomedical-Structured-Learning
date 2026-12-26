"""HCE-F Package 3: fixed-checkpoint test inference and publication reports.
No training, parameter fitting, prototype refresh or architecture changes.
Run from Experiments/Code. Repeat the command to resume.
"""
import argparse, csv, hashlib, importlib.util, io, itertools, json, math, os, time, zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve, auc as curve_auc

APPROVED = "07aba369d4629d14fefb187ba75136dd82e67d73044999cb7de20b989c72588a"
PROTOCOL = "9d9b663678c5be0a0a4e66955718a164bf1e5fb7dbc1cfe862563d9d4e3f009e"
NORM = "b2d567e1dbc6ecd616b9458dd3af85c311174c600e719ddbbc8b6cc38f73f196"
P10B = "52505d6d59d6b5f3c70c2981dd662eb0dec8ecef1add1c2a3fc74034bcc57ca8"
SOURCE = {
    "11A_Biomedical_Training_Pilot.py": "52964398292d2ecfa851d78c1a1b143663471500bb6acccfe334dd39ff1b9c28",
    "10_HCEF_Architecture_Implementation.py": "e1421f77724734bf4bba53cdb54de9bceeea02701ddcc29c9e9e26453316c082",
    "10B_Architecture_Protocol_Finalization.py": "3e59273dd4d12740b543e93c3a033ca0ccc9e22a33929bee779750e21abaa34b",
    "07_Validate_Mathematics_verified.py": "5e9c9d1035889571f5643a575a11035ebda7cd851b0dfb50677c99cf3e968ae9",
}
NAMES = ["pathmnist", "organamnist", "pneumoniamnist"]
MODELS = "A6 R4 R6 R1 R2 R3 A5 A0 B4 B1 B2 B3".split()
SEEDS = list(range(481,486))
MET = "auc accuracy balanced_accuracy macro_f1 macro_ap nll brier ece".split()
def need(ok, message):
    if not ok: raise RuntimeError(message)
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()
def source_hash(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
def readj(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def writej(path,obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,path)
def writec(path,rows):
    rows=list(rows)
    tmp=path.with_suffix(path.suffix+".tmp")
    fields=list(dict.fromkeys(k for r in rows for k in r)) or ["status"]
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,path)
def readc(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
def load(path,name):
    need(source_hash(path)==SOURCE[path.name],"Source mismatch: "+str(path))
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def key(r):
    return r["dataset"],int(r["seed"]),r["variant"]
def npz(path,**data):
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as f: np.savez_compressed(f,**data)
    os.replace(tmp,path)
def closemet(a,b,tol=1e-6):
    return all(abs(float(a[x])-float(b[x]))<=tol for x in MET)
def audit_archive(archive, fixture=False):
    if not fixture: need(sha(archive)==APPROVED,"Different Phase12 archive")
    with zipfile.ZipFile(archive) as z:
        need(z.testzip() is None,"Archive CRC")
        cfg=json.loads(z.read("config.json"))
        s=json.loads(z.read("summary.json"))
        plan,locks,epochs,val=[readc(z.read(f+".csv")) for f in
            ("plan","locked_models","epochs","validation")]
    expected={(n,sd,v) for n in NAMES for sd in SEEDS for v in MODELS}
    if fixture: expected={key(r) for r in plan}
    protocol=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    need(s["protocol"]==protocol and (fixture or protocol==PROTOCOL),"Protocol mismatch")
    need(s["status"]==("SYNTHETIC_ONLY" if fixture else "VALIDATION_COMPLETE_TEST_LOCKED")
         and s["test_scoring_performed"] is False and cfg["test_locked"] is True
         and cfg["synthetic"]==s["synthetic"]==fixture,"Phase12 incomplete")
    need(len(plan)==len(locks)==len(expected)==s["planned"]==s["completed"]
         and set(map(key,plan))==set(map(key,locks))==expected,"Job coverage")
    pm={key(r):r for r in plan}
    need({key(r) for r in cfg["plan"]}==expected and len(cfg["plan"])==len(expected),"Config coverage")
    for r in cfg["plan"]:
        need(all(int(pm[key(r)][x])==int(r[x]) for x in ("batch","steps","epochs")),"Plan drift")
    histories=defaultdict(list); schedules=defaultdict(set)
    for r in epochs:
        histories[key(r)].append(r)
        schedules[(r["dataset"],r["seed"],r["epoch"])].add(r["ids_sha256"])
    need(all(len(v)==1 for v in schedules.values()),"Training sample mismatch")
    need(set(histories)==expected,"Epoch coverage")
    vv={(key(r),r["condition"]):r for r in val}
    need(len(val)==len(vv)==3*len(expected) and
         set(vv)=={(j,c) for j in expected for c in ("clean","noise","contrast")},"Validation coverage")
    for r in locks:
        j=key(r); n,sd,v=j; h=histories[j]
        count=int(pm[j]["epochs"])
        need(all(int(r[x])==int(pm[j][x]) for x in ("batch","steps","epochs")),"Lock plan drift")
        need(sorted(int(e["epoch"]) for e in h)==list(range(1,count+1)),"Incomplete epoch history")
        w=min(h,key=lambda e:(-float(e["auc"]),int(e["epoch"])))
        need(w["epoch"]==r["epoch"]==vv[j,"clean"]["selected_epoch"] and
             w["beta"]==r["beta"] and closemet(w,vv[j,"clean"]),"Selection mismatch")
        need(r["folder"]==f"{n}/{sd}/{v}","Unexpected checkpoint location")
    return cfg,protocol,locks,epochs,val

def preflight(phase,locks,cfg):
    # Every selected checkpoint and validation artifact must match the reviewed lock.
    for r in locks:
        folder=phase/r["folder"]
        for f in ("best.pt","epochs.json","val.npz"):
            need(sha(folder/f)==r[f],"Locked file changed: "+str(folder/f))
    print("All locked files verified.",flush=True)

class Images(Dataset):
    def __init__(self,images,records,m,sd):
        self.images,self.records=images,records
        self.m=torch.tensor(m,dtype=torch.float32)[:,None,None]
        self.sd=torch.tensor(sd,dtype=torch.float32)[:,None,None]
    def __len__(self): return len(self.records)
    def __getitem__(self,j):
        i,y=self.records[j]; x=self.images[i]
        if x.ndim==2: x=x[...,None]
        x=torch.from_numpy(x.copy()).permute(2,0,1).float()/255
        return (x-self.m)/self.sd,y,i

def dataset(root,b,n,records,m,sd,split):
    ch,k=b.SPEC[n][:2]
    with np.load(root/"data"/n/(n+"_64.npz"),allow_pickle=False) as f:
        x,y=f[split+"_images"],f[split+"_labels"].reshape(-1)
    shape=((64,64),(64,64,1)) if ch==1 else ((64,64,3),)
    need(x.dtype==np.uint8 and x.shape[1:] in shape and len(x)==len(y),"Image format")
    need(all(0<=i<len(x) and int(y[i])==c for i,c in records),"Manifest labels/indices")
    need(set(c for _,c in records)==set(range(k)),"Missing class")
    return Images(x,records,m,sd)

def predict(model,pb,v,x,beta):
    if v in pb.VAR: return model(x,beta=beta)[0]
    if v=="B4":
        # Exact Phase12 inference behavior, including warmup. Restore original flag.
        old=bool(model.ready)
        if not beta: model.ready.fill_(False)
        try: return model(x)["p"]
        finally: model.ready.fill_(old)
    return model(x).softmax(1)
def build_locked(a,b,pb,ref,phase,r,cfg,protocol,device):
    n,seed,v=key(r); ch,k=b.SPEC[n][:2]
    folder=phase/r["folder"]
    ck=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    sig=dict(dataset=n,seed=seed,variant=v,protocol=protocol,
             **{x:int(r[x]) for x in ("batch","steps","epochs")})
    need(ck["sig"]==sig and int(ck["epoch"])==int(r["epoch"]) and
         float(ck["beta"])==float(r["beta"]),"Checkpoint metadata mismatch")
    model=a.make_model(pb,b,ref,v,ch,k)
    model.load_state_dict(ck["model"],strict=True)
    need(sum(p.numel() for p in model.parameters() if p.requires_grad)==int(r["parameters"]),"Parameter mismatch")
    model.eval().to(device)
    need(not any(m.training for m in model.modules()),"Evaluation mode")
    return model,ck
@torch.inference_mode()
def infer(model,pb,v,ds,batch,beta,device):
    yy,pp,ii=[],[],[]
    elapsed=0.
    for x,y,i in DataLoader(ds,batch_size=batch,shuffle=False,num_workers=0):
        x=x.to(device)
        if device.type=="cuda": torch.cuda.synchronize(device)
        begin=time.perf_counter()
        p=predict(model,pb,v,x,beta)
        if device.type=="cuda": torch.cuda.synchronize(device)
        elapsed+=time.perf_counter()-begin
        pp.append(p.cpu().numpy()); yy.append(y.numpy()); ii.append(i.numpy())
    return dict(y=np.concatenate(yy),p=np.concatenate(pp),indices=np.concatenate(ii),
                ms_per_image=np.asarray(1000*elapsed/len(ds)))
def same_state(model,ck):
    need(all(torch.equal(x.detach().cpu(),ck["model"][name]) for name,x in
             model.state_dict().items()),"Model state changed during inference")
def checked_prediction(a,data,records,k):
    y,p,i=data["y"],data["p"],data["indices"]
    need(list(zip(i.tolist(),y.tolist()))==list(map(tuple,records)),"Prediction membership mismatch")
    return a.metrics(y,p,k)
def one(a,b,pb,ref,phase,r,cfg,protocol,ds,out,device,valrow):
    n,seed,v=key(r); k=b.SPEC[n][1]
    folder=out/"predictions"/n/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/(v+".npz")
    receipt=folder/(v+".json")
    token=hashlib.sha256(json.dumps(dict(lock=r,protocol=protocol),sort_keys=True).encode()).hexdigest()
    if file.exists():
        with np.load(file,allow_pickle=False) as f: result={x:f[x] for x in f.files}
        need(str(result["token"].item())==token,"Cached prediction mismatch")
        if receipt.exists(): need(readj(receipt)["sha256"]==sha(file),"Prediction cache changed")
    else:
        model,ck=build_locked(a,b,pb,ref,phase,r,cfg,protocol,device)
        need(closemet(ck["metrics"],valrow),"Checkpoint validation metrics mismatch")
        result=infer(model,pb,v,ds,int(r["batch"]),float(r["beta"]),device)
        same_state(model,ck)
        checked_prediction(a,result,ds.records,k)
        result["token"]=np.asarray(token)
        npz(file,**result)
        del model,ck
    met=checked_prediction(a,result,ds.records,k)
    digest=sha(file)
    writej(receipt,dict(sha256=digest,token=token))
    return dict(dataset=n,seed=seed,variant=v,epoch=int(r["epoch"]),
                beta=float(r["beta"]),checkpoint_sha256=r["best.pt"],prediction_sha256=digest,
                parameters=int(r["parameters"]),training_seconds=float(r["seconds"]),
                peak_training_bytes=int(r["peak_bytes"]),test_ms_per_image=float(result["ms_per_image"]),**met),result

def summarize(rows):
    out=[]
    for n,v in sorted({(r["dataset"],r["variant"]) for r in rows}):
        g=[r for r in rows if (r["dataset"],r["variant"])==(n,v)]
        s=dict(dataset=n,variant=v,seeds=len(g),parameters=g[0]["parameters"])
        for k in MET+["training_seconds","test_ms_per_image","peak_training_bytes"]:
            x=[float(r[k]) for r in g]
            s[k+"_mean"]=mean(x);s[k+"_sd"]=stdev(x) if len(x)>1 else None
        out.append(s)
    return out
def signflip(delta):
    d=np.asarray(delta,dtype=float)
    obs=abs(d.mean())
    values=[abs(np.mean(d*np.asarray(s))) for s in itertools.product((-1,1),repeat=len(d))]
    return sum(x>=obs-1e-15 for x in values)/len(values)
def holm(rows):
    order=sorted(range(len(rows)),key=lambda i:rows[i]["p_raw"]); last=0.
    for j,i in enumerate(order):
        last=min(1.,max(last,(len(order)-j)*rows[i]["p_raw"]))
        rows[i]["p_holm"]=last
def paired(rows):
    ix={key(r):r for r in rows}; ds=[]; stats=[]
    for n in NAMES:
        for v in MODELS[1:]:
            seeds=sorted(sd for nn,sd,vv in ix if nn==n and vv==v and (n,sd,"A6") in ix)
            if not seeds: continue
            diff=[dict(dataset=n,variant=v,seed=sd,**{m:ix[n,sd,"A6"][m]-ix[n,sd,v][m] for m in MET}) for sd in seeds]
            ds.extend(diff)
            for m in MET:
                z=[r[m] for r in diff]
                stats.append(dict(dataset=n,against=v,metric=m,n=len(z),
                     family="primary" if v=="R4" and m=="auc" else "secondary",
                     delta_mean=mean(z),delta_sd=stdev(z) if len(z)>1 else None,
                     minimum=min(z),maximum=max(z),p_raw=signflip(z)))
    for f in ("primary","secondary"): holm([r for r in stats if r["family"]==f])
    return ds,stats

def robustness(val):
    rows=[]
    for n in NAMES:
        for v in MODELS:
            g=[r for r in val if r["dataset"]==n and r["variant"]==v]
            if not g: continue
            clean={r["seed"]:r for r in g if r["condition"]=="clean"}
            for cond in ("noise","contrast"):
                x=[r for r in g if r["condition"]==cond]
                rows.append(dict(dataset=n,variant=v,condition=cond,seeds=len(x),
                     **{m+"_mean_delta":mean(float(r[m])-float(clean[r["seed"]][m]) for r in x) for m in MET}))
    return rows
def savefig(fig,folder,name):
    fig.savefig(folder/(name+".png"),dpi=300,bbox_inches="tight")
    fig.savefig(folder/(name+".pdf"),bbox_inches="tight")
    plt.close(fig)
def figures(agg,contrasts,rows,rob,calibration,epochs,folder):
    for metric,label in (("auc","ROC-AUC"),("macro_f1","Macro-F1"),("nll","Negative log-likelihood")):
        fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
        for n,ax in zip(NAMES,axes):
            m={r["variant"]:r for r in agg if r["dataset"]==n}
            vs=[v for v in MODELS if v in m]
            ax.barh(vs,[m[v][metric+"_mean"] for v in vs],
                    xerr=[m[v][metric+"_sd"] or 0 for v in vs],
                    color=["#1b6680" if v=="A6" else "#9baab3" for v in vs],capsize=2)
            ax.invert_yaxis();ax.set_title(n);ax.set_xlabel(label+" (mean ± SD)")
            if metric!="nll": ax.set_xlim(0,1.05)
        savefig(fig,folder,"test_"+metric)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for n,ax in zip(NAMES,axes):
        for r in agg:
            if r["dataset"]!=n: continue
            ax.scatter(r["parameters"],r["macro_f1_mean"],color="#1b6680" if r["variant"]=="A6" else "#a0a0a0")
            ax.annotate(r["variant"],(r["parameters"],r["macro_f1_mean"]),fontsize=7)
        ax.set_xscale("log");ax.set_title(n);ax.set_xlabel("Trainable parameters");ax.set_ylabel("Test macro-F1")
    savefig(fig,folder,"efficiency")
    # Show paired differences with an honest zero reference and seed variability.
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for n,ax in zip(NAMES,axes):
        v=[r for r in contrasts if r["dataset"]==n and r["metric"]=="macro_f1"]
        ax.axvline(0,color="gray",linewidth=1)
        for j,r in enumerate(v):
            ax.errorbar(r["delta_mean"]*100,j,xerr=(r["delta_sd"] or 0)*100,
                        fmt="o",color="#1b6680",capsize=2)
        ax.set_yticks(range(len(v)),[r["against"] for r in v])
        ax.invert_yaxis();ax.set_title(n);ax.set_xlabel("A6 minus comparator (F1 percentage points)")
    savefig(fig,folder,"paired_macro_f1")
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for n,ax in zip(NAMES,axes):
        ax.plot([0,1],[0,1],"--",color="gray",linewidth=1)
        for v in ("A6","R4","B1","B4"):
            c=[r for r in calibration if r["dataset"]==n and r["variant"]==v
               and r["seed"]==481 and r["count"]>0]
            if c: ax.plot([r["mean_confidence"] for r in c],
                          [r["fraction_correct"] for r in c],marker="o",label=v)
        ax.set(xlim=(0,1),ylim=(0,1),title=n,xlabel="Mean confidence",
               ylabel="Observed accuracy")
        ax.legend(fontsize=8)
    savefig(fig,folder,"test_reliability_seed481")
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for n,ax in zip(NAMES,axes):
        for v in ("A6","R4","B1","B2","B3","B4"):
            g=[r for r in epochs if r["dataset"]==n and r["variant"]==v]
            if g:
                e=sorted({int(r["epoch"]) for r in g})
                y=[mean(float(r["auc"]) for r in g if int(r["epoch"])==j) for j in e]
                ax.plot(e,y,label=v)
        ax.set(xlabel="Epoch",ylabel="Mean validation ROC-AUC",title=n);ax.legend(fontsize=7)
    savefig(fig,folder,"validation_convergence")
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for n,ax in zip(NAMES,axes):
        vs=[v for v in MODELS if any(r["dataset"]==n and r["variant"]==v for r in rob)]
        ax.axhline(0,color="gray",linewidth=1)
        for j,cond in enumerate(("noise","contrast")):
            delta={r["variant"]:r["macro_f1_mean_delta"]*100 for r in rob if r["dataset"]==n and r["condition"]==cond}
            ax.bar(np.arange(len(vs))+(j-.5)*.36,[delta[v] for v in vs],width=.36,label=cond)
        ax.set_xticks(range(len(vs)),vs,rotation=60)
        ax.set(xlabel="Configuration",ylabel="Validation macro-F1 change (pp)",title=n);ax.legend(fontsize=8)
    savefig(fig,folder,"validation_robustness")
    for n in NAMES:
        r=next((i for i in rows if i["dataset"]==n and i["variant"]=="A6" and i["seed"]==481),None)
        if not r: continue
        cm=np.asarray(r["confusion"],dtype=float)
        fig,ax=plt.subplots(figsize=(5,4),layout="constrained")
        img=ax.imshow(cm/cm.sum(1,keepdims=True),vmin=0,vmax=1,cmap="Blues")
        for i,j in np.ndindex(cm.shape):
            ax.text(j,i,str(int(cm[i,j])),ha="center",va="center",fontsize=7,
                    color="white" if cm[i,j]/cm[i].sum()>.5 else "black")
        ax.set_xticks(range(len(cm)));ax.set_yticks(range(len(cm)))
        ax.set_xlabel("Predicted class");ax.set_ylabel("True class");ax.set_title(n+" A6, seed 481")
        fig.colorbar(img,ax=ax,label="Row-normalized proportion")
        savefig(fig,folder,n+"_confusion")
def roc_plot(n,results,folder):
    fig,ax=plt.subplots(figsize=(5.8,5),layout="constrained")
    ax.plot([0,1],[0,1],"--",linewidth=1,color="gray")
    for v in ("A6","R4","B1","B3","B4"):
        if (481,v) not in results: continue
        r=results[481,v]; y,p=r["y"],r["p"]
        grid=np.linspace(0,1,1001)
        fprs=[];aucs=[]
        for c in ([1] if p.shape[1]==2 else range(p.shape[1])):
            x,z,_=roc_curve(y==c,p[:,c])
            fprs.append(np.interp(grid,x,z));aucs.append(curve_auc(x,z))
        ax.plot(grid,np.mean(fprs,axis=0),label=f"{v} ({mean(aucs):.4f})")
    ax.set(xlabel="False positive rate",ylabel="True positive rate",title=n+" | seed 481",
           xlim=(0,1),ylim=(0,1.01));ax.legend(fontsize=8,loc="lower right")
    savefig(fig,folder,n+"_roc")
@torch.inference_mode()
def explain(a,b,pb,ref,phase,r,cfg,protocol,ds,device,out):
    # Fixed first validation image of each class. No outcome-based sample selection.
    n,seed,v=key(r); k=b.SPEC[n][1]
    model,ck=build_locked(a,b,pb,ref,phase,r,cfg,protocol,device)
    fig,axes=plt.subplots(2,k,figsize=(2*k,4),squeeze=False,layout="constrained")
    report=[]
    for c in range(k):
        j=next(i for i,(_,y) in enumerate(ds.records) if y==c)
        x,y,idx=ds[j]; base=x.unsqueeze(0).to(device)
        p=predict(model,pb,v,base,float(r["beta"]))[0]; pred=int(p.argmax())
        blocks=base.repeat(16,1,1,1)
        for q in range(16):
            i,j=divmod(q,4);blocks[q,:,16*i:16*(i+1),16*j:16*(j+1)]=0
        delta=(p[pred]-predict(model,pb,v,blocks,float(r["beta"]))[:,pred]).cpu().numpy().reshape(4,4)
        raw=ds.images[idx]
        axes[0,c].imshow(raw.squeeze(),cmap="gray" if raw.ndim==2 or raw.shape[-1]==1 else None)
        axes[0,c].set_title(f"True {c}, pred {pred}",fontsize=8)
        lim=max(float(abs(delta).max()),1e-6)
        im=axes[1,c].imshow(delta,cmap="coolwarm",vmin=-lim,vmax=lim)
        axes[1,c].set_title(f"Max |Δp| {lim:.3g}",fontsize=8)
        fig.colorbar(im,ax=axes[1,c],fraction=.05)
        for ax in axes[:,c]: ax.axis("off")
        report.append(dict(dataset=n,seed=seed,split="val",image_index=idx,true_class=c,
                           predicted_class=pred,predicted_probability=float(p[pred]),
                           patch_probability_changes=delta.tolist()))
    savefig(fig,out,n+"_occlusion")
    same_state(model,ck)
    return report

def package(root,phase,archive,a,b,pb,ref,device,audit_only=False,fixture=False,fixture_records=None):
    cfg,protocol,locks,epochs,val=audit_archive(archive,fixture)
    preflight(phase,locks,cfg)
    sources={}
    if fixture: sources=fixture_records
    else:
        p9=root/"outputs"/"Phase09B"/a.RUN09B
        need(sha(p9/"06_training_normalization.json")==NORM and sha(
             root/"outputs"/"Phase10B"/a.RUN10B/"12_summary.json")==P10B,"Upstream provenance")
        for n in NAMES:
            sp=b.SPEC[n]
            need(sha(root/"data"/n/(n+"_64.npz"))==sp[-1],"Dataset changed: "+n)
            sources[n]=b.manifest(p9,n,sp)
    # The stored validation predictions are replayed before any test image is materialized.
    vi={(key(r),r["condition"]):r for r in val}
    for r in locks:
        n,sd,v=key(r); rec,_,_=sources[n]
        with np.load(phase/r["folder"]/"val.npz",allow_pickle=False) as f:
            met=checked_prediction(a,f,rec["val"],b.SPEC[n][1])
        need(closemet(met,vi[key(r),"clean"]),"Stored validation predictions mismatch")
    print("Preflight passed. "+str(len(locks))+" selected checkpoints frozen.",flush=True)
    if audit_only: return
    out=root/"outputs"/"Phase13"/("fixture_" if fixture else "final_"+protocol[:12])
    out.mkdir(parents=True,exist_ok=True)
    figs=out/"figures";figs.mkdir(exist_ok=True)
    manifest=dict(protocol=protocol,phase12_archive_sha256=sha(archive),source_sha256=sha(Path(__file__)),
                  torch=str(torch.__version__),torchvision=str(a.torchvision.__version__),
                  device=str(device),gpu=torch.cuda.get_device_name() if device.type=="cuda" else "CPU",
                  training_performed=False,architecture_changed=False,patient_independence_verified=False,
                  statistical_scope="Exploratory paired seed sign-flip on fixed image split; no patient-level inference",
                  bootstrap="No image-independent confidence intervals assumed; seed SD reported",
                  test_policy="All validation-selected checkpoints; no tuning, calibration fitting or selection using test",
                  qualitative="Validation only; seed 481 A6; first image of each class; 16x16 normalized-mean occlusions",
                  fixture=fixture)
    if (out/"run.json").exists(): need(readj(out/"run.json")==manifest,"Existing final run configuration differs")
    else: writej(out/"run.json",manifest)
    rows=[]; calibration=[]; explanations=[]; classes=[]; paired_images=[]
    for n in NAMES:
        rec,m,sd=sources[n]
        ds=dataset(root,b,n,rec["test"],m,sd,"test")
        subset=[r for r in locks if r["dataset"]==n]
        results={}
        for r in subset:
            sd0,v=key(r)[1:]
            met,res=one(a,b,pb,ref,phase,r,cfg,protocol,ds,out,device,vi[key(r),"clean"])
            rows.append(met); results[sd0,v]=res
            y,p=res["y"],res["p"]; pred=p.argmax(1); confidence=p.max(1)
            for i in range(b.SPEC[n][1]):
                classes.append(dict(dataset=n,seed=sd0,variant=v,cls=i,
                    support=int((y==i).sum()),sensitivity=met["sensitivity"][i],specificity=met["specificity"][i]))
            bins=np.minimum((confidence*15).astype(int),14)
            for i in range(15):
                mask=bins==i
                calibration.append(dict(dataset=n,seed=sd0,variant=v,bin=i,count=int(mask.sum()),
                     mean_confidence=float(confidence[mask].mean()) if mask.any() else None,
                     fraction_correct=float((pred[mask]==y[mask]).mean()) if mask.any() else None))
            print(n,sd0,v,"completed",len(rows),"/",len(locks),flush=True)
            writej(out/"progress.json",dict(completed=len(rows),planned=len(locks),training=False))
        for (sd0,v),res in results.items():
            if v=="A6" or (sd0,"A6") not in results: continue
            p=results[sd0,"A6"]["p"]; q=res["p"];y=res["y"]
            ca=p.argmax(1)==y;cb=q.argmax(1)==y
            paired_images.append(dict(dataset=n,seed=sd0,against=v,
                 A6_only_correct=int((ca&~cb).sum()),comparator_only_correct=int((~ca&cb).sum()),
                 both_correct=int((ca&cb).sum()),both_wrong=int((~ca&~cb).sum())))
        roc_plot(n,results,figs)
        del results,ds
        # No test images or labels are used for explanation selection.
        r=next((r for r in subset if r["variant"]=="A6" and int(r["seed"])==481),None)
        if r:
            ds=dataset(root,b,n,rec["val"],m,sd,"val")
            explanations.extend(explain(a,b,pb,ref,phase,r,cfg,protocol,ds,device,figs))
            del ds
    need(len(rows)==len(locks) and set(map(key,rows))==set(map(key,locks)),"Incomplete final inference")
    agg=summarize(rows); diff,tests=paired(rows); rob=robustness(val)
    records=dict(test_runs=rows,test_aggregates=agg,paired_seed_differences=diff,
       paired_signflip=tests,paired_prediction_outcomes=paired_images,per_class=classes,
       calibration_bins=calibration,validation_robustness=rob,validation_explanations=explanations,
       checkpoint_locks=locks)
    for f,r in records.items(): writec(out/(f+".csv"),r)
    figures(agg,tests,rows,rob,calibration,epochs,figs)
    writej(out/"summary.json",dict(status="SYNTHETIC_ONLY" if fixture else "FINAL_EVALUATION_COMPLETE",
        checkpoints=len(rows),test_images_per_dataset={n:len(sources[n][0]["test"]) for n in NAMES},
        training_performed=False,architecture_changed=False,test_tuning_performed=False,
        patient_independence_verified=False,rows={n:len(r) for n,r in records.items()}))
    (out/"README.txt").write_text(
        "All test results use the exact validation-selected Phase12 checkpoints. "
        "No model training, architecture change, hyperparameter selection or calibration fitting.\n"
        "ROC-AUC is macro one-vs-rest for multiclass and positive-class for binary. "
        "Macro-F1 is argmax-based, and calibration uses 15 bins.\n"
        "All paired differences are A6 minus comparator. The primary multiplicity family is "
        "the three A6 minus R4 AUC contrasts. The remaining contrasts form one exploratory family. "
        "Exact two-sided seed sign flips are descriptive exploratory tests conditional on the fixed image split. "
        "With five seeds the smallest unadjusted two-sided p-value is 0.0625. "
        "There is no patient-level independence evidence, so no patient-level confidence intervals are reported. "
        "SD reflects variation across training seeds, not a confidence interval.\n"
        "Validation robustness is reused from Phase12; no added test perturbations. Qualitative "
        "occlusions are fixed seed-481 A6 validation examples; each map records changes in "
        "predicted-class probability when a patch is replaced by the normalized training mean. "
        "Occlusion sensitivity is descriptive and does not establish lesion localization.\n"
        "Per-seed test prediction arrays are retained locally, excluded from this review ZIP. "
        "Figures are for analysis and manuscript preparation, not evidence of clinical generalization.\n",
        encoding="utf-8")
    archive_out=out/"Final_Biomedical_Review.zip"
    tmp=archive_out.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.glob("*")):
            if f.suffix in (".csv",".json",".txt"): z.write(f,f.name)
        for f in sorted(figs.glob("*")):
            if f.suffix in (".png",".pdf"): z.write(f,f.relative_to(out).as_posix())
    os.replace(tmp,archive_out)
    with zipfile.ZipFile(archive_out) as z: need(z.testzip() is None,"Review CRC")
    print(readj(out/"summary.json")["status"],archive_out,flush=True)
    return out
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--phase12",type=Path)
    ap.add_argument("--audit-only",action="store_true")
    args=ap.parse_args()
    root=args.root.resolve()
    phase=args.phase12.resolve() if args.phase12 else root/"outputs"/"Phase12"/("full_"+PROTOCOL[:12])
    archive=phase/"Full_Evaluation_Review.zip"
    code=root/"Code"
    a=load(code/"11A_Biomedical_Training_Pilot.py","pilot")
    b=load(code/"10_HCEF_Architecture_Implementation.py","architecture")
    pb=load(code/"10B_Architecture_Protocol_Finalization.py","protocol")
    ref=load(code/"07_Validate_Mathematics_verified.py","reference")
    a.seed_all(481,2)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    package(root,phase,archive,a,b,pb,ref,device,args.audit_only)
if __name__=="__main__": main()
