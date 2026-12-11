"""Checks for novelty.py: (1) how often a re-extracted card (different batch order and size)
lands in the same group, and how far that moves each set's novelty; (2) each method minus
untouched, same model, with a 95% bootstrap interval. Paths fixed to the r438 run."""
import json,sys,numpy as np
from sklearn.cluster import KMeans
R="experiments/r438-plotcards/output/r438-plotcards/"; ST="experiments/r438-plotcards/state/plotcards/"
E=np.load(R+"emb.npz"); IX=json.load(open(ST+"index.json")); pos={k:n for n,k in enumerate(E["ids"])}
SL=["PLACE","ACTIVITY","PROBLEM","ENDING"]; N=40
sets={k:v[:N] for k,v in IX["sets"].items() if len(v)>=N}
rt=list(E["retest_ids"]); rp=[pos[i] for i in rt]
def nov(lab):
    n=len(lab[SL[0]]); o=np.zeros(n)
    for s in SL:
        g=lab[s]; o+=-np.log2(((g[:,None]==g[None,:]).sum(1))/n)
    return o/len(SL)
rng=np.random.default_rng(0)
for k in (20,40,80):
    V={s:KMeans(k,n_init=4,random_state=0).fit(E[s]) for s in SL}
    same=[np.mean(V[s].predict(E[s][rp])==V[s].predict(E["retest_"+s])) for s in SL]
    print(f"k={k} retest same group per slot:",dict(zip(SL,np.round(same,3))))
    # effect of batch on set novelty: swap retest cards into their sets
    sh=[]
    for key,ids in sets.items():
        idx=[pos[i] for i in ids]; lab={s:V[s].predict(E[s][idx]) for s in SL}
        lab2={s:lab[s].copy() for s in SL}; ch=0
        for j,i in enumerate(ids):
            if i in rt:
                q=rt.index(i); ch+=1
                for s in SL: lab2[s][j]=V[s].predict(E["retest_"+s][q:q+1])[0]
        if ch: sh.append((nov(lab2).mean()-nov(lab).mean(), ch))
    print(f"   set novelty shift from batch-order cards: max |{max(abs(a) for a,_ in sh):.3f}| bits over {len(sh)} sets")
    for mo in ("Qwen3-8B","Granite-4.2-8B","Qwen3-1.7B"):
        base=nov({s:V[s].predict(E[s][[pos[i] for i in sets[mo+'|BASELINE']]]) for s in SL})
        row=[]
        for key in sorted(sets):
            if not key.startswith(mo+"|") or key.endswith("BASELINE"): continue
            x=nov({s:V[s].predict(E[s][[pos[i] for i in sets[key]]]) for s in SL})
            d=x.mean()-base.mean(); bs=[rng.choice(x,N).mean()-rng.choice(base,N).mean() for _ in range(2000)]
            lo,hi=np.percentile(bs,[2.5,97.5]); row.append(f"{key.split('|')[1][:22]} {d:+.2f} [{lo:+.2f},{hi:+.2f}]")
        print("  ",mo,"vs untouched:"); [print("      ",r) for r in row]
