"""Compute tables and reproducible, cross-platform figures from an experiment's CSVs."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["Adam","Malla_H","Azar_H","Malla_Q","Xavier25","Momentum"]
LABELS = {"Adam":"Xavier + Adam","Malla_H":"Hessian lattice + Adam","Azar_H":"Hessian random + Adam",
          "Malla_Q":"Random-plane lattice + Adam","Xavier25":"Best of 25 Xavier + Adam","Momentum":"Xavier + momentum"}
COSTS = dict(zip(METHODS,[0,91,91,25,25,0]))
COLORS = dict(zip(METHODS,["#2166ac","#00876c","#dd8d29","#8e5ea2","#af4269","#777777"]))

def read(directory, name):
    with (directory/(name+".csv")).open(encoding="utf-8", newline="") as f:
        return [{k:(v if k in ("method","rule") else float(v)) for k,v in row.items()} for row in csv.DictReader(f)]

def vector(rows, method, step, field):
    selected=sorted((r for r in rows if r["method"]==method and r["step"]==step),key=lambda r:r["seed"])
    if len(selected)!=80 or [r["seed"] for r in selected]!=list(range(80)):
        raise ValueError(f"Unexpected seeds for {method}, step {step}")
    return np.array([r[field] for r in selected])

def ci(d):
    return np.quantile(np.random.default_rng(847).choice(d,(20000,len(d))).mean(axis=1),[.025,.975])

def comparison(rows, step_rule):
    table=[]
    for method in METHODS:
        step=300-COSTS[method] if step_rule=="equal_forward_passes" else 300
        tr=vector(rows,method,step,"train")
        te=vector(rows,method,step,"test")
        da=tr-vector(rows,"Adam",300,"train")
        dt=te-vector(rows,"Adam",300,"test")
        table.append(dict(method=method,updates=step,forward_passes=step+COSTS[method],
          train_loss=float(tr.mean()),test_loss=float(te.mean()),test_accuracy=float(vector(rows,method,step,"test_acc").mean()),
          train_delta=float(da.mean()),train_ci=ci(da).tolist(),test_delta=float(dt.mean()),test_ci=ci(dt).tolist(),
          median_full_300_update_runtime_ms=float(np.median(vector(rows,method,step,"init_ms")+vector(rows,method,step,"train300_ms")))))
    return table

def savefig(fig, output, name):
    fig.savefig(output/(name+".png"),dpi=170,bbox_inches="tight",facecolor="white")
    fig.savefig(output/(name+".svg"),bbox_inches="tight",facecolor="white")
    plt.close(fig)

def figures(data, output):
    output.mkdir(parents=True,exist_ok=True)
    rows=read(data,"trayectorias"); nodes=read(data,"nodos"); validation=read(data,"validacion"); border=read(data,"borde")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.23,"figure.dpi":120})
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharex=True)
    steps=np.arange(0,301,10)
    for ax,field,label in zip(axes,["train","test"],["Training loss","Test loss"]):
        for method in METHODS:
            mean=[vector(rows,method,s,field).mean() for s in steps]
            ax.plot(steps,mean,label=LABELS[method],color=COLORS[method],lw=2 if method in ("Adam","Malla_H") else 1.2)
        ax.set(xlabel="Optimizer updates",ylabel="Mean binary cross-entropy",title=label,ylim=(0,.8))
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=3,frameon=False)
    fig.suptitle("Learning curves | 80 paired replicates",fontweight="bold")
    fig.tight_layout(rect=(0,.13,1,.93))
    savefig(fig,output,"learning_curves")
    fig,axes=plt.subplots(1,2,figsize=(10,4.3))
    mesh=[r for r in nodes if r["seed"]==0]
    for ax,field,title in zip(axes,["initial","train"],["Initial loss","Loss after 300 Adam updates"]):
        arr=np.full((5,5),np.nan)
        for r in mesh: arr[int(r["b"])+2,int(r["a"])+2]=r[field]
        im=ax.imshow(arr,origin="lower",cmap="viridis",extent=(-2.5,2.5,-2.5,2.5))
        for b in range(5):
            for a in range(5):
                color="white" if (arr[b,a]-np.min(arr))/(np.ptp(arr)+1e-15)<.6 else "#17232c"
                ax.text(a-2,b-2,f"{arr[b,a]:.3f}",ha="center",va="center",color=color,fontsize=8)
        b,a=np.unravel_index(np.argmin(arr),arr.shape)
        ax.add_patch(plt.Rectangle((a-2.5,b-2.5),1,1,fill=False,edgecolor="#ff643e",lw=2.5))
        ax.set(title=title,xlabel="Lattice coordinate a",ylabel="Lattice coordinate b",xticks=range(-2,3),yticks=range(-2,3))
        ax.grid(False);fig.colorbar(im,ax=ax,shrink=.82)
    fig.suptitle("Hessian-plane geometry | seed 0",fontweight="bold")
    fig.tight_layout()
    savefig(fig,output,"hessian_plane")
    update=comparison(rows,"equal_updates"); budget=comparison(rows,"equal_forward_passes")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    for ax,table,title in zip(axes,[update,budget],["300 optimizer updates","300 forward passes"]):
        for i,r in enumerate(table):
            if i==0 or r["method"]=="Momentum":continue
            y=i-1
            for name,offset,marker in [("train",-.12,"o"),("test",.12,"s")]:
                d=r[name+"_delta"];lo,hi=r[name+"_ci"]
                ax.errorbar(d,y+offset,xerr=[[d-lo],[hi-d]],fmt=marker,color="#00876c" if name=="train" else "#d1495b",capsize=3,label=name.title() if i==1 else None)
        ax.axvline(0,color="#555",ls="--",lw=1)
        ax.set(title=title,xlabel="Mean loss difference vs Xavier + Adam",yticks=range(4),yticklabels=[LABELS[m] for m in METHODS[1:-1]])
        ax.set_xlim(-.022,.022)
        ax.set_xticks([-.02,-.01,0,.01,.02])
    axes[0].invert_yaxis()
    fig.suptitle("Paired loss differences | 95% bootstrap intervals (Adam variants)",fontweight="bold")
    handles, labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.09,1,.94))
    savefig(fig,output,"paired_comparisons")
    # Validation selection is retrospective, not an estimate of measured runtime savings.
    fig,ax=plt.subplots(figsize=(9.5,4.8))
    baseline=np.array([r["test"] for r in validation if r["method"]=="Adam" and r["rule"]=="updates"])
    vals=[]
    for i,m in enumerate(METHODS):
        subset=sorted((r for r in validation if r["method"]==m and r["rule"]=="updates"),key=lambda r:r["seed"])
        test=np.array([r["test"] for r in subset])
        steps_sel=np.array([r["step"] for r in subset])
        lo,hi=ci(test-baseline)
        if m!="Momentum":
            ax.scatter(np.median(steps_sel),test.mean(),color=COLORS[m],s=70,label=LABELS[m])
        vals.append(dict(method=m,median_selected_update=float(np.median(steps_sel)),test_loss=float(test.mean()),test_delta=float((test-baseline).mean()),test_ci=[float(lo),float(hi)]))
    ax.set(xlabel="Median validation-selected update",ylabel="Mean held-out test loss",title="Validation-selected checkpoints | Adam variants")
    ax.legend(frameon=False,fontsize=8,loc="upper right")
    fig.tight_layout()
    savefig(fig,output,"validation_checkpoints")
    ranks=[]; test_ranks=[]; winner_ranks=[]; boundary_wins=[]
    for seed in range(20):
        subset=sorted((r for r in nodes if r["seed"]==seed),key=lambda r:r["idx"])
        initial=np.array([r["initial"] for r in subset])
        train=np.array([r["train"] for r in subset])
        test=np.array([r["test"] for r in subset])
        rank=lambda x: x.argsort().argsort()
        ranks.append(np.corrcoef(rank(initial),rank(train))[0,1])
        test_ranks.append(np.corrcoef(rank(initial),rank(test))[0,1])
        winner_ranks.append(int(rank(train)[initial.argmin()]+1))
    for seed in range(80):
        row=next(r for r in rows if r["method"]=="Malla_H" and r["seed"]==seed and r["step"]==0)
        a,b=divmod(int(row["idx"]),5)
        boundary_wins.append(max(abs(a-2),abs(b-2))==2)
    border_train=vector(border,"Borde",300,"train")
    d=vector(rows,"Malla_H",300,"train")-border_train
    metrics=dict(equal_updates=update,equal_forward_passes=budget,validation=vals,
                 node_rank=dict(mean_spearman_training=float(np.mean(ranks)),mean_spearman_test=float(np.mean(test_ranks)),initial_winner_final_rank_1=int(sum(r==1 for r in winner_ranks)),trials=20),
                 boundary=dict(outer_node_winners=int(sum(boundary_wins)),trials=80,perimeter_mean_train_loss=float(border_train.mean()),hessian_minus_perimeter_train_delta=float(d.mean()),ci=ci(d).tolist()))
    (output/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(f"Generated four charts and metrics in {output}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();figures(a.data,a.output)
