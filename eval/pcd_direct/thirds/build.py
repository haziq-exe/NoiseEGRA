"""Start / middle / end variety: split stories into thirds by sentence, compare pairs third by third.

Sets: untouched and PCD (variety first, priority 0.2) on Qwen3-8B, Granite-4.2-8B, Qwen3-1.7B.
40 pairs per set, every story used at most twice, all sets mixed in every batch.
"""
import csv,glob,re,json,random,sys,itertools
out=sys.argv[1]+'/'
RUNS={'r432-pcdqkv-qwen8b':'Qwen3-8B','r431-pcdqkv-granite8b':'Granite-4.2-8B','r430-pcdqkv-qwen17b':'Qwen3-1.7B'}
TAGS={'BASELINE':'untouched','HIDDENpcdkvpcdsdivs0p2s32':'PCD'}
NP=40; NB=8
def thirds(s):
    S=[x for x in re.split(r'(?<=[.!?…”"])\s+',s.strip()) if x]
    n=len(S); a=round(n/3); b=round(2*n/3)
    return [' '.join(S[:a]),' '.join(S[a:b]),' '.join(S[b:])] if n>=3 else None
rng=random.Random(433); items=[]
for r,m in RUNS.items():
    for t,name in TAGS.items():
        f=glob.glob(f'experiments/{r}/output/**/*__{t}.csv',recursive=True)[0]
        R=[thirds(x['story']) for x in csv.DictReader(open(f))]; ok=[i for i,x in enumerate(R) if x and all(len(p.split())>=12 for p in x)]
        prs=list(itertools.combinations(ok,2)); rng.shuffle(prs); use={}; pick=[]
        for p in prs:
            if len(pick)<NP and use.get(p[0],0)<2 and use.get(p[1],0)<2: pick.append(p); use[p[0]]=use.get(p[0],0)+1; use[p[1]]=use.get(p[1],0)+1
        for i,j in pick:
            if rng.random()<.5: i,j=j,i
            items.append(dict(model=m,method=name,i=i,j=j,a=R[i],b=R[j]))
rng.shuffle(items); key=[]
for b in range(NB):
    L=items[b::NB]
    with open(out+f'th{b:02d}.txt','w') as h:
        for k,x in enumerate(L):
            h.write(f"=== PAIR {k} ===\n")
            for part,lab in zip(range(3),('START','MIDDLE','END')):
                h.write(f"--- {lab}, story 1 ---\n{x['a'][part]}\n--- {lab}, story 2 ---\n{x['b'][part]}\n")
            h.write("\n")
            key.append(dict(model=x['model'],method=x['method'],i=x['i'],j=x['j'],batch=b,n=k))
json.dump(key,open(out+'key.json','w')); print(len(key),'pairs in',NB,'batches')
