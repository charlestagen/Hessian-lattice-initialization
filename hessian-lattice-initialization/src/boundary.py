"""Exploratory boundary-coverage control; run after experiment.py."""
from experiment import *
r=read('trayectorias')
out=[]
for seed in range(N):
    data,test=setup(seed)
    p=xavier(np.random.default_rng(seed))
    B,_=plane(p,data)
    rng=np.random.default_rng(50000+seed)
    uv=[[0.,0.]]
    for radius in [1.,2.]:
        for _ in range(int(8*radius)):
            z=rng.uniform(-radius,radius,2)
            z[rng.integers(2)]=rng.choice([-radius,radius])
            uv.append(z)
    pts=p+np.array(uv)@B
    losses=[net(u,data,False)[0] for u in pts]
    j=np.argmin(losses)
    _,path=train(pts[j],data,"Adam",{209,300})
    for i,u in {0:pts[j],**path}.items():
        loss,acc=net(u,test,False)
        out.append(dict(seed=seed,method='Borde',step=i,train=net(u,data,False)[0],
                        test=loss,test_acc=acc,a=uv[j][0],b=uv[j][1]))
save("borde",out)
for i in [0,209,300]:
    for key in ['train','test']:
        z=vec(out,'Borde',i,key)
        d=vec(r,'Malla_H',i,key)-z
        print(i,key,z.mean(),d.mean(),ci(d))
