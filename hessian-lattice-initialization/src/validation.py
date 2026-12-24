"""Exploratory validation-based checkpoint selection; run after experiment.py."""
from experiment import *
r=read("trayectorias")
out=[]
for seed in range(N):
    data,test=setup(seed)
    raw,_=moons(np.random.default_rng(10000+seed),160)
    x,y=moons(np.random.default_rng(40000+seed),160)
    val=((x-raw.mean(0))/raw.std(0),y)
    p=xavier(np.random.default_rng(seed))
    for m in M:
        u,_=start(m,seed,p,data)
        _,path=train(u,data,m,set(range(10,301,10))|{300-cost[m]})
        assert abs(net(path[300],data,False)[0]-vec(r,m,300,"train")[seed])<1e-9
        for rule in ["updates","passes"]:
            stop=T if rule=="updates" else T-cost[m]
            candidates=sorted(t for t in path if (t%10==0 and t<=stop) or t==stop)
            pick=min(candidates,key=lambda t:net(path[t],val,False)[0])
            tl,ta=net(path[pick],test,False)
            out.append(dict(seed=seed,method=m,rule=rule,step=pick,valid=net(path[pick],val,False)[0],
                train=net(path[pick],data,False)[0],test=tl,test_acc=ta))
save("validacion",out)
for rule in ["updates","passes"]:
    for m in M:
        def get(a,k):return np.array([e[k] for e in out if e['rule']==rule and e['method']==a])
        d=get(m,'test')-get('Adam','test')
        print(rule,m,np.median(get(m,'step')),get(m,'test').mean(),get(m,'test_acc').mean(),d.mean(),ci(d))
