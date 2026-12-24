"""Reproduce the main experiment and summarize the paired trials."""
import os
for var in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"]:
    os.environ[var]="1"
import numpy as np
import csv, time, sys
from pathlib import Path
from itertools import product
from time import perf_counter as clock

N=80
T=300
M=["Adam","Malla_H","Azar_H","Malla_Q","Xavier25","Momentum"]
cost=dict(zip(M,[0,91,91,25,25,0]))
grid=np.array(list(product(range(-2,3), repeat=2)),float)
def save(name,rows):
    with open(name+".csv","w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def moons(r,n):
    a=r.uniform(0,np.pi,n)
    y=np.repeat([0.,1.],n//2)
    x=np.c_[np.cos(a),np.sin(a)]*(1-2*y[:,None])+y[:,None]*[1,.5]
    x+=r.normal(0,.20,x.shape)
    return x,y

def setup(seed):
    r=np.random.default_rng(10000+seed)
    x,y=moons(r,160)
    v,w=moons(r,800)
    mu,s=x.mean(0),x.std(0)
    return ((x-mu)/s,y),((v-mu)/s,w)

def xavier(r):
    return np.r_[r.uniform(-np.sqrt(.6),np.sqrt(.6),16),np.zeros(8),
                 r.uniform(-np.sqrt(6/9),np.sqrt(6/9),8),0.]
def net(p,data,grad=True):
    x,y=data
    h=np.tanh(x@p[:16].reshape(2,8)+p[16:24])
    z=h@p[24:32]+p[-1]
    loss=np.logaddexp(0,(1-2*y)*z).mean()
    if not grad:
        return loss,((z>=0)==y).mean()
    d=(1/(1+np.exp(-z))-y)/len(x)
    a=d[:,None]*p[24:32]*(1-h*h)
    return loss,np.concatenate(((x.T@a).ravel(),a.sum(0),h.T@d,[d.sum()]))

def plane(p,data):
    eps=1e-4
    H=np.array([(net(p+e,data)[1]-net(p-e,data)[1])/(2*eps) for e in eps*np.eye(33)])
    assert abs(H-H.T).max()<1e-6
    val,V=np.linalg.eigh((H+H.T)/2)
    k=np.argsort(abs(val))[-2:][::-1]
    scale=1/np.sqrt(abs(val[k])+1e-3)
    scale*=.5/np.sqrt(np.mean(scale**2))
    return V[:,k].T*scale[:,None],val[k]

def start(m,seed,p,data):
    if m in ("Adam","Momentum"):
        return p.copy(),-1
    r=np.random.default_rng(20000+seed)
    if m=="Xavier25":
        pts=np.vstack([p]+[xavier(r) for _ in range(24)])
    elif m=="Malla_Q":
        q=np.linalg.qr(r.normal(size=(33,2)))[0]
        pts=p+grid@q.T*.5
    else:
        basis,_=plane(p,data)
        uv=grid if m=="Malla_H" else np.vstack(([0,0],r.uniform(-2,2,(24,2))))
        pts=p+uv@basis
    loss=[net(pt,data,False)[0] for pt in pts]
    idx=int(np.argmin(loss))
    return pts[idx].copy(),idx

def train(p,data,m,checks):
    b=c=0.
    out={}
    for i in range(1,T+1):
        loss,g=net(p,data)
        if m=="Momentum":
            b=.9*b+g
            p=p-.05*b
        else:
            b=.9*b+.1*g
            c=.999*c+.001*g*g
            p=p-.03*(b/(1-.9**i))/(np.sqrt(c/(1-.999**i))+1e-8)
        if i in checks:
            out[i]=p.copy()
    return p,out

def test_grad():
    data,_=setup(999)
    p=xavier(np.random.default_rng(9))
    g=net(p,data)[1]
    gd=np.array([(net(p+e,data,False)[0]-net(p-e,data,False)[0])/2e-6 for e in 1e-6*np.eye(33)])
    print("Gradient error",abs(g-gd).max())
    assert abs(g-gd).max()<1e-7
    train(p,data,"Adam",{T})
    start("Malla_H",999,p,data)

def run():
    test_grad()
    rows,mesh=[],[]
    checks=set(range(0,T+1,10))|{T-a for a in cost.values()}
    for seed in range(N):
        data,test=setup(seed)
        p=xavier(np.random.default_rng(seed))
        for m in np.random.default_rng(30000+seed).permutation(M):
            t=clock()
            u,idx=start(m,seed,p,data)
            t1=clock()
            final,path=train(u,data,m,checks)
            t2=clock()
            for i,v in sorted({0:u,**path}.items()):
                loss,acc=net(v,data,False)
                tl,ta=net(v,test,False)
                rows.append(dict(seed=seed,method=m,step=i,passes=i+cost[m],train=loss,
                    train_acc=acc,test=tl,test_acc=ta,idx=idx,init_ms=(t1-t)*1000,train300_ms=(t2-t1)*1000))
        if seed%10==9: print(seed+1,flush=True)
    save("trayectorias",rows)
    # Exhaustively train all 25 nodes in the first 20 replicates. Test data never selects the start.
    for seed in range(20):
        data,test=setup(seed)
        p=xavier(np.random.default_rng(seed))
        B,lam=plane(p,data)
        for j,(a,b) in enumerate(grid):
            u=p+np.array([a,b])@B
            final,_=train(u,data,"Adam",set())
            tl,ta=net(final,test,False)
            mesh.append(dict(seed=seed,idx=j,a=a,b=b,lambda1=lam[0],lambda2=lam[1],
                 h1=np.linalg.norm(B[0]),h2=np.linalg.norm(B[1]),initial=net(u,data,False)[0],
                 train=net(final,data,False)[0],test=tl,test_acc=ta))
    save("nodos",mesh)
    print(sys.version,np.__version__)

def read(name):
    with open(name+".csv",encoding="utf-8") as f:
        return [{k:v if k=="method" else float(v) for k,v in row.items()} for row in csv.DictReader(f)]
def vec(rows,m,i,key):
    return np.array([a[key] for a in rows if a["method"]==m and a["step"]==i])
def ci(v):
    return np.quantile(np.random.default_rng(847).choice(v,(20000,len(v))).mean(1),[.025,.975])
def summary():
    rows=read("trayectorias")
    out=[]
    for m in M:
        for i in [0,10,50,100,T-cost[m],T]:
            f=lambda key:vec(rows,m,i,key)
            d=f("test")-vec(rows,"Adam",T if i==T-cost[m] else i,"test")
            lo,hi=ci(d)
            out.append(dict(method=m,step=i,passes=i+cost[m],train=f("train").mean(),
                test=f("test").mean(),acc=f("test_acc").mean(),sd=f("test").std(ddof=1),
                delta=d.mean(),lo=lo,hi=hi,wins=(d<0).sum(),
                ms300=np.median(f("init_ms")+f("train300_ms")),init_ms=np.median(f("init_ms"))))
            if i in [0,50,T-cost[m],T]: print(*[round(x,6) if not isinstance(x,str) else x for x in out[-1].values()])
            if i==T and cost[m]==0: break
    save("resumen",out)
    a=read("nodos")
    initial,final=[np.array([x[k] for x in a]).reshape(20,25) for k in ["initial","train"]]
    rank=lambda x:x.argsort(axis=1).argsort(axis=1)
    rho=np.array([np.corrcoef(x,y)[0,1] for x,y in zip(rank(initial),rank(final))])
    ranks=rank(final)[np.arange(20),initial.argmin(1)]+1
    assert np.allclose(final[np.arange(20),initial.argmin(1)],vec(rows,"Malla_H",T,"train")[:20])
    assert np.allclose(final[:,12],vec(rows,"Adam",T,"train")[:20])
    print("rho",rho.mean(),np.median(rho),"rangos",ranks,np.median(ranks))
    for k in ["train","test","test_acc"]:
        for m in ["Adam","Azar_H","Malla_Q","Xavier25"]:
            d=vec(rows,"Malla_H",T,k)-vec(rows,m,T,k)
            print(k,m,d.mean(),ci(d),(d<0).sum(),(d==0).sum())
if __name__=="__main__":
    if "--summary-only" not in sys.argv: run()
    summary()
