"""Blind batches for the direct per-story PCD runs (r430-r432).

Plot: within each model, every batch holds equal numbers of pairs from each setting.
Quality: within each model, every batch holds equal numbers of stories from each setting.
"""
import csv,glob,re,json,random,sys,itertools
out=sys.argv[1]+'/'
RUNS={'r430-pcdqkv-qwen17b':12,'r431-pcdqkv-granite8b':10,'r432-pcdqkv-qwen8b':10}  # plot batches per model
PAIRS=60; QPER=56
def bad(s):
    na=sum(ord(c)>0x24F and not 0x2000<=ord(c)<=0x2BFF and ord(c)<0x1F000 for c in s)
    return bool('think>' in s or na>=2 or re.search(r'the user|[.,]{2}[.,]*,|\.,',s,re.I) or len(s.split())<60)
rng=random.Random(430); P=[];Q=[];sets=[]; pb=0; qb=0
for r,NB in RUNS.items():
    PB=[[] for _ in range(NB)]; allq=[]
    for f in sorted(glob.glob(f'experiments/{r}/output/**/*.csv',recursive=True)):
        if 'live_scores' in f: continue
        R=[x['story'] for x in csv.DictReader(open(f))]; t=f.split('__',1)[1][:-4]; N=len(R)
        B=[bad(s) for s in R]; sets.append(dict(run=r,tag=t,n=N,bad=sum(B)))
        prs=[p for p in itertools.combinations(range(N),2) if not B[p[0]] and not B[p[1]]]; rng.shuffle(prs)
        use=[0]*N; pick=[]; cap=1
        while len(pick)<PAIRS:
            for p in prs:
                if len(pick)<PAIRS and p not in pick and use[p[0]]<cap and use[p[1]]<cap:
                    pick.append(p); use[p[0]]+=1; use[p[1]]+=1
            cap+=1
        for n,(i,j) in enumerate(pick): PB[n%NB].append(dict(run=r,tag=t,i=i,j=j,s1=R[i],s2=R[j]))
        allq+=[dict(run=r,tag=t,i=i,bad=B[i],story=R[i]) for i in range(N)]
    for L in PB:
        rng.shuffle(L)
        with open(out+f'plot{pb:02d}.txt','w') as h:
            for k,p in enumerate(L):
                h.write(f"=== PAIR {k} ===\n--- Story 1 ---\n{p.pop('s1')}\n--- Story 2 ---\n{p.pop('s2')}\n\n"); p.update(batch=pb,n=k); P.append(p)
        pb+=1
    rng.shuffle(allq); nq=max(1,round(len(allq)/QPER))
    for g in range(nq):
        L=allq[g::nq]
        with open(out+f'qual{qb:02d}.txt','w') as h:
            for k,q in enumerate(L):
                q['sid']=f'S{qb:02d}{k:02d}0000'; h.write(f"=== {q['sid']} ===\n{q.pop('story')}\n\n"); Q.append(q)
        qb+=1
json.dump(dict(settings=sets,plot=P,quality=Q),open(out+'key.json','w'))
print(*sets,sep='\n'); print('pairs',len(P),'plot batches',pb,'stories',len(Q),'quality batches',qb)
