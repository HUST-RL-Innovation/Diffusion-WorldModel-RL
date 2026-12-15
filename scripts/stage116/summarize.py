"""Paired validation and statistics. No simulator or torch required."""
from collections import defaultdict
from pathlib import Path
import csv
import gzip
import json
import sys
import numpy as np

TIMING = "BB LL UU LU UL LB BL L0 U0 L80 U80 L200 U200 UL1 LU1".split()
GATES = list("GPMRJ")
SEEDS = [46,47,48]
N = 144
TASKS = {"walker":330000,"hopper":340000}


def load_rows(path, mode, task, base):
    paths = sorted((path/"raw").glob(f"{mode}_{task}_*.jsonl.gz"))
    assert len(paths)==36
    records = {}
    for src in paths:
        with gzip.open(src,"rt") as f:
            rows = [json.loads(line) for line in f]
        assert len(rows)==12
        for row in rows:
            k = (row["reset"],row["seed"])
            assert k not in records and row["task"]==task
            assert set(row["results"])==set(TIMING if mode=="timing" else GATES)
            records[k] = row
    assert set(records)=={(r,s) for r in range(base,base+N) for s in SEEDS}
    return records


def audit(x,y,cal):
    r,s,t0 = x["reset"],x["seed"],x["start"]
    assert t0==y["start"]==int(np.random.default_rng([114,r]).integers(5,25))
    assert x["first"]==y["first"]
    a = {**x["results"],**y["results"]}
    assert len({row["prefix"] for row in a.values()})==1
    first_seen = len(a["BB"]["rewards"])>t0
    assert first_seen==(x["first"] is not None)
    end = t0+80
    rng = np.random.default_rng([116,s,r,1]).random(1000)
    ranks = np.random.default_rng([s,r,114]).integers(32,size=1000)%4
    for name,v in a.items():
        w = v["rewards"]
        assert v["term"] or v["trunc"]
        assert 0<len(w)<=1000 and (not v["trunc"] or len(w)==1000) and np.isfinite(w).all()
        assert w[:t0]==a["BB"]["rewards"][:t0]
        if name in GATES:
            assert [e[0] for e in v["events"]]==list(range(t0,len(w),5))
            for t,chosen,m,c,err,radius,delta,u,j in v["events"]:
                assert 0<=err<=1e-5 and radius>=0 and rng[t]==u and 0<=c<=7
                assert (c>=4)==(delta>0) and j in "BSL"
                want = {"G":m>0 and c>=4,"P":m>0,"M":m>cal["threshold"],"R":m>0 and u<cal["rate"]}
                assert chosen==(j if name=="J" else ("L" if want[name] else "B"))
        else:
            if name in ("UL1","LU1"):
                choices = [(t,name[int(t>t0)]) for t in range(t0,len(w),5)]
            elif name[1].isdigit():
                k = t0+int(name[1:])
                choices = [(k,name[0])] if k<len(w) else []
                assert w[:k]==a["BB"]["rewards"][:k]
            else:
                choices = [(t,name[int(t>=end)]) for t in range(t0,len(w),5) if name[int(t>=end)]!="B"]
                assert w[:end]==a[name[0]*2]["rewards"][:end]
            assert choices==[(e[0],e[1]) for e in v["events"]]
            for t,mode,best,rank,pick,token in v["events"]:
                assert 0<=best<=3 and rank==ranks[t] and pick==(rank if mode=="U" else best)
                if t==t0:
                    assert token==x["first"][:16]
    for offset in [0,80,200]:
        l,u = [a[f"{c}{offset}"]["events"] for c in "LU"]
        if l or u:
            assert l[0][2:4]==u[0][2:4] and l[0][5]==u[0][5]
    for names in ("LL LU LB","UU UL","LL L0 LU1","UU U0 UL1"):
        k = end if "0" not in names else t0+5
        assert len({tuple(a[name]["rewards"][:k]) for name in names.split()})==1
    if first_seen:
        assert len({tuple(a[name]["events"][0][2:]) for name in GATES})==1
    return a


def metrics(a,start):
    w = {name:np.array(x["rewards"]) for name,x in a.items()}
    total = {name:x.sum() for name,x in w.items()}
    d = {}
    def put(k,v,fam="exploratory"):
        d[fam,k]=v
    for name,z in w.items():
        put(name,total[name],"return")
        put(name,len(z),"length")
        put(name,int(a[name]["trunc"]),"truncation")
        put(name,len(a[name]["events"]),"events")
    def window(name,offset=0):
        z = w[name][start+offset:start+offset+80]
        return z@(0.99**np.arange(len(z)))
    for c in ("U","B"):
        q = c+c
        diff = total["LL"]-total[q]
        early1 = total["L"+c]-total[q]
        early2 = total["LL"]-total[c+"L"]
        late1 = total[c+"L"]-total[q]
        late2 = total["LL"]-total["L"+c]
        early,late = (early1+early2)/2,(late1+late2)/2
        assert abs(early+late-diff)<1e-7
        put("LL-"+q,diff,"timing")
        suffix = "_vs_"+c
        for label,val in (("early",early),("late",late)):
            put(label+suffix,val,"timing" if c=="U" else "exploratory")
        put("interaction"+suffix,early2-early1)
        put("early_only"+suffix,early1)
        put("late_only"+suffix,late1)
        put("early_given_late_L"+suffix,early2)
        put("late_given_early_L"+suffix,late2)
        put("window_LL-"+q,window("LL")-window(q))
    one = total["L0"]-total["U0"]
    put("L0-U0",one,"timing")
    put("repetition_minus_single",total["LL"]-total["UU"]-one,"timing")
    for j in (0,80,200):
        l,u = f"L{j}",f"U{j}"
        put(f"reached_{j}",int(len(w["BB"])>start+j))
        put("window_"+l+"-"+u,window(l,j)-window(u,j))
        if j:
            put(l+"-"+u,total[l]-total[u])
    put("first_then_L",total["LL"]-total["UL1"])
    put("first_then_U",total["LU1"]-total["UU"])
    put("first_L_vs_B",total["L0"]-total["BB"])
    put("first_U_vs_B",total["U0"]-total["BB"])
    put("UU-BB",total["UU"]-total["BB"])
    for other in ["BB","LL","P","M","R","J"]:
        put("G-"+other,total["G"]-total[other],"gate")
    for other in "PMRJ":
        for ref in ("BB","LL"):
            put(other+"-"+ref,total[other]-total[ref])
    for left,right in [("LL","UU"),("LL","BB"),("UU","BB"),("L0","U0"),("G","LL"),
                       ("G","BB"),("P","BB"),("J","BB"),("G","M"),("G","R")]:
        k = min(len(w[left]),len(w[right]))
        common = (w[left][:k]-w[right][:k]).sum()
        tail = w[left][k:].sum()-w[right][k:].sum()
        assert abs(common+tail-total[left]+total[right])<1e-7
        pair = left+"-"+right
        put("common_"+pair,common,"components")
        put("tail_"+pair,tail,"components")
        put("steps_"+pair,len(w[left])-len(w[right]),"components")
        put("win_"+pair,float(total[left]>total[right]),"components")
    return d


def save(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:f"{v:.8f}" if isinstance(v,(float,np.floating)) else v for k,v in row.items()})


def analyze(root,out):
    if not __debug__:
        raise RuntimeError("Do not disable integrity checks")
    out.mkdir(parents=True,exist_ok=True)
    report,rate,blocks = [],[],[]
    for task,base in TASKS.items():
        cals = {}
        for s in SEEDS:
            c = json.loads((root/"cal"/f"{task}_s{s}.json").read_text())
            assert len(set(row[0] for row in c["rows"]))==c["n"]==1024
            assert sum(m>0 for i,m,b,e in c["rows"])==c["p"]
            assert sum(m>0 and b>=4 for i,m,b,e in c["rows"])==c["g"]
            assert sum(m>c["threshold"] for i,m,b,e in c["rows"])==c["g"]
            assert c["rate"]==c["g"]/c["p"] and c["threshold"]>=0
            cals[s]=c
        a,b = [load_rows(root,mode,task,base) for mode in ("timing","gate")]
        samples,events = [],defaultdict(list)
        for r,s in sorted(a):
            x,y = a[r,s],b[r,s]
            arms = audit(x,y,cals[s])
            d = metrics(arms,x["start"])
            for arm in GATES:
                events[s,arm].extend(arms[arm]["events"])
            if not samples:
                keys = list(d)
            assert list(d)==keys
            samples.append(list(d.values()))
            row = dict(task=task,reset=r,seed=s,start=x["start"])
            row.update({fam+"__"+k:v for (fam,k),v in d.items()})
            blocks.append(row)
        for (seed,arm),rows in sorted(events.items()):
            c = cals[seed]
            n = len(rows)
            rate.append(dict(task=task,seed=seed,arm=arm,validation_G=c["g"]/1024,validation_P=c["p"]/1024,
                  threshold=c["threshold"],thinning=c["rate"],opportunities=n,
                  execute_L=sum(e[1]=="L" for e in rows)/n,execute_S=sum(e[1]=="S" for e in rows)/n,
                  execute_B=sum(e[1]=="B" for e in rows)/n,
                  G_M_disagree=sum((e[2]>0 and e[3]>=4)!=(e[2]>c["threshold"]) for e in rows)/n,
                  max_radius_error=f"{max(e[4] for e in rows):.9g}"))
        z = np.array(samples).reshape(N,len(SEEDS),len(keys))
        assert np.isfinite(z).all()
        weights = np.random.default_rng([116,base,2026]).multinomial(N,np.full(N,1/N),size=20000)/N
        means = z.mean(0)
        dist = weights @ z.mean(1)
        a95,lo,hi,b95 = np.quantile(dist,[.025/12,.025,.975,1-.025/12],axis=0)
        for j,(fam,k) in enumerate(keys):
            adjusted = fam in ("timing","gate")
            report.append(dict(task=task,family=fam,contrast=k,estimate=means[:,j].mean(),lo=lo[j],hi=hi[j],
              family_lo=a95[j] if adjusted else "",family_hi=b95[j] if adjusted else "",
              s46=means[0,j],s47=means[1,j],s48=means[2,j]))
        print(f"{task}: {len(samples)} paired blocks x 20 methods, {len(keys)} estimates")
        del x,y,a,b,arms,events
    for f in ("timing","gate"):
        assert sum(row["family"]==f for row in report)==12
    save(out/"estimates.csv",report)
    save(out/"rates.csv",rate)
    save(out/"blocks.csv",blocks)


if __name__=="__main__":
    analyze(Path(sys.argv[1]),Path(sys.argv[2]))
