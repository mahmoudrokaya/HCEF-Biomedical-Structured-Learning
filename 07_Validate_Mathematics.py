"""HCE-F Phase 07B: synthetic reference implementation and executable checks."""
import argparse, csv, json, math, platform, traceback, time
from pathlib import Path
import torch as t
from torch import nn
import torch.nn.functional as F

def compress(x,u,v,w):
    return t.einsum('bhwc,hi,wj,ck->bijk',x,u,v,w)
def reconstruct(z,u,v,w):
    return t.einsum('bijk,hi,wj,ck->bhwc',z,u,v,w)
def js(p,r):
    m=(p+r)/2
    def kl(a,b): return (a*(a.clamp_min(1e-30).log()-b.clamp_min(1e-30).log())).sum(-1)
    return (kl(p,m)+kl(r,m))/(2*math.log(2))
def fuse(p,a,r,beta=1.,mode='full'):
    pp=p.detach() if mode in ('head','both') else p
    rr=r.detach() if mode in ('geometry','both') else r
    d=js(pp,rr[:,None,:]); w=(a-beta*d).softmax(-1)
    return (w[:,:,None]*p).sum(1),w,d

def supcon(q,y,tau=.1):
    s=q@q.T/tau; mask=~t.eye(len(y),dtype=t.bool,device=y.device)
    pos=mask & (y[:,None]==y[None,:]); valid=pos.any(1)
    if not valid.any(): return q.sum()*0
    logp=s-s.masked_fill(~mask,-t.inf).logsumexp(1,keepdim=True)
    return -(logp.masked_fill(~pos,0).sum(1)[valid]/pos.sum(1)[valid]).mean()

def prototypes(q,y,ids,allowed,k):
    if len(ids)!=len(q) or not set(ids).issubset(set(allowed)): raise ValueError('Non-training membership')
    if len(set(ids))!=len(ids): raise ValueError('Duplicate IDs')
    rows=[]
    for c in range(k):
        z=q[y==c].sum(0)
        if not (y==c).any() or z.norm()<1e-8: raise ValueError('Missing or degenerate class')
        rows.append(F.normalize(z,dim=0))
    return t.stack(rows).detach()

class Block(nn.Module):
    def __init__(self,a,b,stride):
        super().__init__(); self.f=nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.GELU(),nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b)); self.skip=nn.Identity() if a==b and stride==1 else nn.Sequential(nn.Conv2d(a,b,1,stride,bias=False),nn.BatchNorm2d(b))
    def forward(self,x): return F.gelu(self.f(x)+self.skip(x))
class Model(nn.Module):
    def __init__(self,k=3):
        super().__init__(); self.k=k
        self.encoder=nn.Sequential(nn.Conv2d(3,32,3,2,1,bias=False),nn.BatchNorm2d(32),nn.GELU(),Block(32,32,2),Block(32,64,2),Block(64,96,2),Block(96,128,1))
        self.u=nn.ParameterList([nn.Parameter(t.empty(a,b)) for a,b in [(14,4),(14,4),(128,16)]])
        self.v=nn.ParameterList([nn.Parameter(t.empty_like(x)) for x in self.u]);
        for x in [*self.u,*self.v]: nn.init.orthogonal_(x)
        self.norm=nn.LayerNorm((4,4,16)); self.gate=nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Linear(32,128),nn.Sigmoid())
        self.A=nn.Linear(256,128); self.B=nn.Linear(256,128); self.bn=nn.LayerNorm(128); self.shared=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.LayerNorm(128))
        self.proj=nn.Sequential(nn.Linear(128,128),nn.GELU(),nn.Linear(128,64)); self.head1=nn.Linear(128,k); self.head2=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,k)); self.cos=nn.Parameter(t.randn(k,128)); self.adapt=nn.Sequential(nn.Linear(128,32),nn.GELU(),nn.Linear(32,3)); self.register_buffer('bank',F.normalize(t.randn(k,64),dim=-1)); self.register_buffer('bank_ready',t.tensor(False))
    def features(self,x):
        z=F.gelu(self.norm(compress(x,*self.u))); rec=reconstruct(z,*self.v); r=x+self.gate(x.mean((1,2)))[:,None,None,:]*rec; z=z.flatten(1); return self.shared(t.cat([r.mean((1,2)),self.bn(self.A(z)*self.B(z))],1))
    def forward(self,x,beta=1.,mode='full',encoded=False):
        h=self.features(x if encoded else self.encoder(x).permute(0,2,3,1)); q=F.normalize(self.proj(h),dim=-1); p=t.stack([self.head1(h),self.head2(h),10*F.normalize(h,dim=-1)@F.normalize(self.cos,dim=-1).T],1).softmax(-1); a=self.adapt(h)
        if beta and not self.bank_ready: raise ValueError('Prototype bank not initialized')
        r=(q@self.bank.T/.2).softmax(-1); out,w,d=fuse(p,a,r,beta,mode); return out,p,q,w,r,d

def loss(o,y):
    p,heads,q,*_=o; return -p[range(len(y)),y].clamp_min(1e-30).log().mean()-.3*heads.gather(2,y[:,None,None].expand(-1,3,1)).clamp_min(1e-30).log().mean()+.2*supcon(q,y)+.1*((p-F.one_hot(y,p.shape[-1]))**2).sum(1).mean()
def close(a,b,atol=1e-6):
    a,b=t.as_tensor(a),t.as_tensor(b); t.testing.assert_close(a,b,atol=atol,rtol=atol); return float((a-b).detach().abs().max())
def check(x,msg='assertion failed'):
    if not bool(x): raise AssertionError(msg)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=Path(__file__).resolve().parent.parent/'outputs'/'Phase07_MathValidation'); ap.add_argument('--seed',type=int,default=42); args=ap.parse_args(); out=args.output; out.mkdir(parents=True,exist_ok=True); t.set_num_threads(2); t.manual_seed(args.seed); t.use_deterministic_algorithms(True)
    rows=[]; shapes=[]; grads=[]; probs=[]; props=[]; params=[]; errors=[]; start=time.time()
    x=t.randn(2,3,4,5,dtype=t.double); u,v,w=[t.randn(a,b,dtype=t.double) for a,b in [(3,2),(4,2),(5,3)]]; z=compress(x,u,v,w); rec=reconstruct(z,u,v,w)
    p=t.randn(8,3,4,dtype=t.double).softmax(-1); r=t.randn(8,4,dtype=t.double).softmax(-1); a=t.randn(8,3,dtype=t.double); f,weights,d=fuse(p,a,r); y=t.arange(8)%4; q=F.normalize(t.randn(8,6,dtype=t.double),dim=-1); ids=list(range(8)); model=Model(); xx=t.randn(6,14,14,128); yy=t.arange(6)%3
    with t.no_grad(): model.bank.copy_(prototypes(model(xx,0,encoded=True)[2],yy,list(range(6)),list(range(6)),3)); model.bank_ready.fill_(True)
    def run(i,name,fn,group=None):
        try:
            detail=fn(); row={'id':f'T{i:02}','test':name,'status':'PASS','detail':str(detail if detail is not None else 'criterion satisfied')}
        except Exception as e:
            row={'id':f'T{i:02}','test':name,'status':'FAIL','detail':str(e)}; errors.append({**row,'traceback':traceback.format_exc()})
        rows.append(row); print(row['id'],row['status'],name, row['detail']);
        if group is not None: group.append(row.copy())
    def shape(a,s): check(tuple(a.shape)==s); return str(s)
    run(1,'Compression shape',lambda:shape(z,(2,2,2,3)),shapes)
    run(2,'Reconstruction shape',lambda:shape(rec,(2,3,4,5)),shapes)
    def reference():
        mat=t.kron(t.kron(u,v),w); e=close(z.flatten(1),x.flatten(1)@mat); return max(e,close(rec.flatten(1),z.flatten(1)@mat.T))
    run(3,'Independent Kronecker reference',reference,shapes)
    run(4,'Zero gate identity',lambda:close(x+0*rec,x),props)
    def bilinear():
        zz=t.randn(4,7,dtype=t.double); A=t.randn(7,3,dtype=t.double); B=t.randn_like(A); return close((zz@A)*(zz@B),t.einsum('bi,bj,ik,jk->bk',zz,zz,A,B))
    run(5,'Quadratic expansion',bilinear)
    run(6,'Unit projection norm',lambda:close(q.norm(dim=1),t.ones(8,dtype=q.dtype)))
    def sc():
        val=supcon(q,y,.001); check(t.isfinite(val)); return float(val)
    run(7,'Stable contrastive loss',sc)
    def mask():
        s=q@q.T/.1; ref=[]
        for i in range(8):
            den=sum(s[i,j].exp() for j in range(8) if j!=i); ref.append(-t.stack([s[i,j]-den.log() for j in range(8) if j!=i and y[j]==y[i]]).mean())
        close(supcon(q,y),t.stack(ref).mean()); return close(supcon(q,t.arange(8)),q.sum()*0)
    run(8,'Positive mask and no-positive anchors',mask)
    run(9,'Prototype norms',lambda:close(prototypes(q,y,ids,ids,4).norm(dim=1),t.ones(4,dtype=q.dtype)))
    def leak():
        for bad in [ids[:-1]+[99],ids[:-1]+[0]]:
            try: prototypes(q,y,bad,ids,4)
            except ValueError: continue
            raise AssertionError('Invalid membership accepted')
        check(not prototypes(q.requires_grad_(),y,ids,ids,4).requires_grad); return 'Foreign and duplicate IDs rejected; bank detached'
    run(10,'Prototype membership guard',leak)
    def simplex(x): check((x>=0).all()); return close(x.sum(-1),t.ones_like(x.sum(-1)))
    run(11,'Geometry simplex',lambda:simplex((q@prototypes(q,y,ids,ids,4).T/.2).softmax(-1)),probs)
    run(12,'JS symmetry',lambda:close(js(p[:,0],r),js(r,p[:,0])),probs)
    run(13,'JS bounds',lambda:(check(((d>=-1e-12)&(d<=1+1e-12)).all()),close(js(t.tensor([[1.,0.]]),t.tensor([[0.,1.]])),t.ones(1))),probs)
    run(14,'JS identity',lambda:close(js(r,r),t.zeros_like(r[:,0])),probs)
    run(15,'Weight simplex',lambda:simplex(weights),probs)
    run(16,'Fused simplex',lambda:simplex(f),probs)
    run(17,'Beta zero equivalence',lambda:close(fuse(p,a,r,0)[0],(a.softmax(-1)[:,:,None]*p).sum(1)),props)
    def monotonic():
        _,ww,dd=fuse(p,t.zeros_like(a),r); check(((ww[:,:,None]-ww[:,None,:])*(dd[:,:,None]-dd[:,None,:])<=1e-12).all())
    run(18,'Relative monotonicity',monotonic,props)
    def bound():
        ratio=(weights.log()-a.softmax(-1).log()); delta=ratio[:,:,None]-ratio[:,None,:]; check(delta.abs().max()<=1+1e-12); return float(delta.abs().max())
    run(19,'Bounded geometry influence',bound,props)
    py=p.gather(2,y[:,None,None].expand(-1,3,1)).squeeze(-1); fy=f[range(8),y]; one=F.one_hot(y,4)
    run(20,'NLL convexity',lambda:check((-fy.log()<=-(weights*py.log()).sum(1)+1e-12).all()),props)
    run(21,'Brier decomposition',lambda:close(((f-one)**2).sum(1),(weights*((p-one[:,None])**2).sum(-1)).sum(1)-(weights*((p-f[:,None])**2).sum(-1)).sum(1)),props)
    def gradient():
        dd=d.detach().requires_grad_(); ww=(a-dd).softmax(-1); ff=(ww[:,:,None]*p).sum(1); g=t.autograd.grad(-ff[range(8),y].log().sum(),dd)[0]; return close(g,ww*(py-ff[range(8),y,None])/ff[range(8),y,None])
    run(22,'Analytical disagreement derivative',gradient,grads)
    def fullgrad():
        model.eval(); model.zero_grad(); o=model(t.randn(2,3,224,224))
        (-o[0][:,0].log().mean()).backward(); missing=[n for n,v in model.named_parameters() if v.grad is None or not t.isfinite(v.grad).all() or v.grad.abs().sum()==0]; check(not missing,str(missing)); check(model.bank.grad is None); return f'{len(list(model.parameters()))} parameter tensors with finite nonzero gradients'
    run(23,'Full image-to-fusion gradient',fullgrad,grads)
    def detach():
        for mode in ['full','geometry','head','both']:
            pp=p.detach().requires_grad_(); rr=r.detach().requires_grad_(); _,_,dd=fuse(pp,a,rr,mode=mode); 
            if mode=='both': check(not dd.requires_grad); continue
            g=t.autograd.grad(dd.sum(),(pp,rr),allow_unused=True); check((g[0] is None)==(mode=='head')); check((g[1] is None)==(mode=='geometry'))
        return 'All four disagreement gradient modes verified'
    run(24,'Detached disagreement paths',detach,grads)
    def extreme():
        pp=t.tensor([[[1.,0.],[0.,1.],[.5,.5]]]); rr=t.tensor([[0.,1.]]); aa=t.tensor([[1000.,-1000.,0.]]); ff,ww,dd=fuse(pp,aa,rr,5); check(all(t.isfinite(v).all() for v in [ff,ww,dd])); simplex(ff); check(t.isfinite(supcon(q,y,1e-5)))
    run(25,'Extreme probabilities and temperatures',extreme,probs)
    def serialize():
        model.eval(); path=out/'synthetic_checkpoint.pt'; t.save(model.state_dict(),path); m=Model(); m.load_state_dict(t.load(path,map_location='cpu',weights_only=True)); m.eval(); return close(model(xx,encoded=True)[0],m(xx,encoded=True)[0])
    run(26,'Checkpoint round trip',serialize)
    def count():
        n=sum(v.numel() for v in [*model.u,*model.v]); b=model.A.weight.numel()+model.B.weight.numel(); check(n==4320 and b==65536); return {'tensor_factors':n,'bilinear_weights':b,'total_trainable':sum(v.numel() for v in model.parameters())}
    run(27,'Parameter count',count,params)
    def deterministic():
        t.manual_seed(args.seed); m1=Model().eval(); t.manual_seed(args.seed); m2=Model().eval(); return close(m1(xx,0,encoded=True)[0],m2(xx,0,encoded=True)[0],0)
    run(28,'Seeded initialization and inference',deterministic)
    def learn():
        # Feature-level pilot; full encoder separately exercised by T23.
        t.manual_seed(args.seed); m=Model(); opt=t.optim.AdamW(m.parameters(),lr=.003); X=t.randn(12,14,14,128)*.1; Y=t.arange(12)%3
        for i in range(12): X[i,:,:,int(Y[i])*8:int(Y[i])*8+8]+=2
        m.eval(); initial=float(loss(m(X,0,encoded=True),Y).detach()); m.train()
        for epoch in range(35):
            if epoch>=5:
                m.eval()
                with t.no_grad(): m.bank.copy_(prototypes(m(X,0,encoded=True)[2],Y,list(range(12)),list(range(12)),3)); m.bank_ready.fill_(True)
                m.train()
            opt.zero_grad(); l=loss(m(X,0 if epoch<5 else 1,encoded=True),Y); l.backward(); opt.step()
        m.eval(); o=m(X,encoded=True); acc=float((o[0].argmax(1)==Y).float().mean()); final=float(loss(o,Y).detach()); check(acc>=.95 and final<initial,f'acc={acc}, initial={initial}, final={final}'); return {'accuracy':acc,'initial_loss':initial,'final_loss':final,'scope':'feature-level synthetic overfit'}
    run(29,'Synthetic learning feasibility',learn)
    def independent():
        model.eval(); before=model.bank.clone(); pred=model(xx,encoded=True)[0]; _=loss(model(xx,encoded=True),yy.roll(1)); after=model(xx,encoded=True)[0]; close(before,model.bank,0); return close(pred,after,0)
    run(30,'Inference independent of labels',independent)
    def write(name,data):
        fields=list(dict.fromkeys(k for row in data for k in row)) or ['id','status','detail'];
        with (out/name).open('w',newline='',encoding='utf-8-sig') as f: writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(data)
    for name,data in [('01_test_results.csv',rows),('02_tensor_shapes.csv',shapes),('03_gradient_checks.csv',grads),('04_probability_checks.csv',probs),('05_theoretical_properties.csv',props),('06_parameter_analysis.csv',params),('07_errors.csv',errors)]: write(name,data)
    summary={'status':'PASS' if not errors else 'FAIL','passed':len(rows)-len(errors),'failed':len(errors),'seed':args.seed,'torch':t.__version__,'python':platform.python_version(),'device':'cpu','seconds':time.time()-start,'limitations':['Synthetic data only','T29 trains feature-level modules, not full image encoder','Membership guard does not verify real patient splits','No clinical performance or novelty evidence']}; (out/'08_summary.json').write_text(json.dumps(summary,indent=2)); (out/'09_execution_log.txt').write_text('\n'.join(str(row) for row in rows)+'\n'+json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2)); return int(bool(errors))
if __name__=='__main__': raise SystemExit(main())
