"""Compare rerun losses against archived outputs; timings and axis orientation are excluded."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np

def indexed(path, keys):
    with path.open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    result={tuple(r[k] for k in keys):r for r in rows}
    if len(result)!=len(rows):raise ValueError(f"Duplicate keys in {path.name}")
    return result

def compare(archived, rerun, strict=False):
    specs=[
        ("trayectorias.csv",["seed","method","step"],["train","test","train_acc","test_acc"]),
        ("validacion.csv",["seed","method","rule"],["train","test","valid","test_acc"]),
        ("borde.csv",["seed","method","step"],["train","test","test_acc"]),
    ]
    result={"note":"Timing, lattice-node indices and eigenvector signs are not checked. Sign-sensitive random controls may differ across numerical libraries.",
            "absolute_tolerance":1e-8,"files":{}}
    for name,keys,fields in specs:
        a,b=indexed(archived/name,keys),indexed(rerun/name,keys)
        if a.keys()!=b.keys():raise ValueError(f"Keys differ for {name}")
        methods=sorted({k[1] for k in a})
        report={}
        for m in methods:
            matched=[k for k in a if k[1]==m]
            differences={f:float(max(abs(float(a[k][f])-float(b[k][f])) for k in matched)) for f in fields}
            agrees=all(v<=1e-8 for v in differences.values())
            report[m]={"matched_rows":len(matched),"max_absolute_difference":differences,"within_tolerance":agrees}
            if not agrees and (strict or m in ("Adam","Malla_H","Xavier25","Momentum")):
                raise AssertionError(f"{name}, {m}: numerical mismatch {differences}")
        result["files"][name]=report
    # Lattice coordinates can reflect across either axis. Compare sorted node-loss multisets.
    a,b=indexed(archived/"nodos.csv",["seed","idx"]),indexed(rerun/"nodos.csv",["seed","idx"])
    if a.keys()!=b.keys():raise ValueError("Node keys differ")
    node_diff={}
    for field in ("initial","train","test"):
        node_diff[field]=max(float(np.max(np.abs(
            np.sort([float(r[field]) for k,r in a.items() if k[0]==str(seed)])-
            np.sort([float(r[field]) for k,r in b.items() if k[0]==str(seed)])))) for seed in range(20))
    if max(node_diff.values())>1e-8:
        raise AssertionError(f"Node-loss multiset mismatch: {node_diff}")
    result["node_loss_multisets_max_difference"]=node_diff
    result["all_compared_values_within_tolerance"]=all(m["within_tolerance"] for file in result["files"].values() for m in file.values())
    (rerun/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archived",type=Path);p.add_argument("rerun",type=Path);p.add_argument("--strict",action="store_true")
    args=p.parse_args();compare(args.archived,args.rerun,args.strict)
