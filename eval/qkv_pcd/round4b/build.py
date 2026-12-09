import csv,glob,re,json,random,sys,itertools
sys.path.insert(0,sys.argv[1]); out=sys.argv[2]+'/'; runs=sys.argv[3:]
def bad(s):
    na=sum(ord(c)>0x24F and not 0x2000<=ord(c)<=0x2BFF and ord(c)<0x1F000 for c in s)
    return bool('think>' in s or na>=2 or re.search(r'the user|[.,]{2}[.,]*,|\.,',s,re.I) or len(s.split())<60)
rng=random.Random(77); P=[];Q=[];sets=[]
for r in runs:
    for f in sorted(glob.glob(f'experiments/{r}/output/{r}/*/*ORTHO*.csv')):
        R=[x['story'] for x in csv.DictReader(open(f))]; m=re.search('att(.*?)f32',f); t=m.group(1) if m else 'none'
        B=[bad(s) for s in R]; keep=sum(B)<=0.3*len(R)
        if t=="none" and r.endswith("-b"): continue
        sets.append(dict(run=r,tag=t,n=len(R),bad=sum(B),scored=keep))
        if not keep: continue
        for i,s in enumerate(R): Q.append(dict(run=r,tag=t,i=i,bad=B[i],story=s))
        prs=[p for p in itertools.combinations(range(len(R)),2) if not B[p[0]] and not B[p[1]]]
        random.Random(9).shuffle(prs)
        for i,j in prs[:20]: P.append(dict(run=r,tag=t,i=i,j=j,s1=R[i],s2=R[j]))
rng.shuffle(P); rng.shuffle(Q)
for n,p in enumerate(P):
    b,k=divmod(n,60); p.update(batch=b,n=k)
    open(out+f'plot{b:02d}.txt','a' if k else 'w').write(f"=== PAIR {k} ===\n--- Story 1 ---\n{p.pop('s1')}\n--- Story 2 ---\n{p.pop('s2')}\n\n")
for n,q in enumerate(Q):
    b,k=divmod(n,25); q['sid']=f'S{b:02d}{k:02d}0000'
    open(out+f'qual{b:02d}.txt','a' if k else 'w').write(f"=== {q['sid']} ===\n{q.pop('story')}\n\n")
json.dump(dict(settings=sets,plot=P,quality=Q),open(out+'key.json','w'))
for r in runs: print(r,sum(s['scored'] for s in sets if s['run']==r),'of',sum(s['run']==r for s in sets))
print(len(P),'pairs',-(-len(P)//60),'batches;',len(Q),'stories',-(-len(Q)//25),'batches')
