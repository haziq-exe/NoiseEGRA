"""Blind batches: untouched vs headline PCD vs the three LoRA fine-tuning baselines
(Diversified DPO, DivPO, GEM; runs r436 Qwen3-8B and r437 Granite-4.2-8B).

Same design as eval/pcd_direct/build.py: per set, 60 story pairs for the plot check
(each story in as few pairs as possible), every story once for quality; each batch
mixes all five sets so quality can be centred per batch.
usage: build.py MODEL OUTDIR
"""
import csv,re,json,random,sys,itertools,glob
model,out=sys.argv[1],sys.argv[2].rstrip('/')+'/'
SRC={'Qwen3-8B':('r432-pcdqkv-qwen8b','r436-ft-qwen8b'),'Granite-4.2-8B':('r431-pcdqkv-granite8b','r437-ft-granite8b')}
old,new=SRC[model]
def one(p): g=glob.glob(p,recursive=True); assert len(g)==1,(p,g); return g[0]
SETS={'untouched':one(f'experiments/{old}/output/**/{model}__BASELINE.csv'),
      'pcd':one(f'experiments/{old}/output/**/{model}__HIDDENpcdkvpcdsdivs0p2s32.csv')}
for m in ('ddpo','divpo','gem'): SETS[m]=one(f'experiments/{new}/output/**/eval_{m}/**/{model}__BASELINE.csv')
PAIRS=60; NB=7; QPER=50
def bad(s):
    na=sum(ord(c)>0x24F and not 0x2000<=ord(c)<=0x2BFF and ord(c)<0x1F000 for c in s)
    return bool('think>' in s or na>=2 or re.search(r'the user|[.,]{2}[.,]*,|\.,',s,re.I) or len(s.split())<60)
rng=random.Random(436); P=[];Q=[];sets=[]; PB=[[] for _ in range(NB)]; allq=[]
for t,f in SETS.items():
    R=[x['story'] for x in csv.DictReader(open(f))]; N=len(R)
    B=[bad(s) for s in R]; sets.append(dict(tag=t,file=f,n=N,bad=sum(B)))
    prs=[p for p in itertools.combinations(range(N),2) if not B[p[0]] and not B[p[1]]]; rng.shuffle(prs)
    use=[0]*N; pick=[]; cap=1
    while len(pick)<PAIRS:
        for p in prs:
            if len(pick)<PAIRS and p not in pick and use[p[0]]<cap and use[p[1]]<cap:
                pick.append(p); use[p[0]]+=1; use[p[1]]+=1
        cap+=1
    for n,(i,j) in enumerate(pick): PB[n%NB].append(dict(tag=t,i=i,j=j,s1=R[i],s2=R[j]))
    allq+=[dict(tag=t,i=i,bad=B[i],story=R[i]) for i in range(N)]
for b,L in enumerate(PB):
    rng.shuffle(L)
    with open(out+f'plot{b:02d}.txt','w') as h:
        for k,p in enumerate(L):
            h.write(f"=== PAIR {k} ===\n--- Story 1 ---\n{p.pop('s1')}\n--- Story 2 ---\n{p.pop('s2')}\n\n"); p.update(batch=b,n=k); P.append(p)
rng.shuffle(allq); nq=max(1,round(len(allq)/QPER))
for g in range(nq):
    with open(out+f'qual{g:02d}.txt','w') as h:
        for k,q in enumerate(allq[g::nq]):
            q['sid']=f'S{g:02d}{k:02d}0000'; h.write(f"=== {q['sid']} ===\n{q.pop('story')}\n\n"); Q.append(q)
json.dump(dict(model=model,settings=sets,plot=P,quality=Q),open(out+'key.json','w'))
print(*sets,sep='\n'); print('pairs',len(P),'plot batches',NB,'stories',len(Q),'quality batches',nq)
