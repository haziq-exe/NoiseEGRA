"""Blind batches for the confirmation run: every batch holds equal numbers from each setting."""
import csv,glob,re,json,random,sys,itertools
out=sys.argv[1]+'/'; r='r429-qkv4b-confirm'; NB=15; PER=12; QB=20; QPER=5
def bad(s):
    na=sum(ord(c)>0x24F and not 0x2000<=ord(c)<=0x2BFF and ord(c)<0x1F000 for c in s)
    return bool('think>' in s or na>=2 or re.search(r'the user|[.,]{2}[.,]*,|\.,',s,re.I) or len(s.split())<60)
rng=random.Random(429); PB=[[] for _ in range(NB)]; SB=[[] for _ in range(QB)]; sets=[]
for f in sorted(glob.glob(f'experiments/{r}/output/{r}/*/*ORTHO*.csv')):
    R=[x['story'] for x in csv.DictReader(open(f))]; m=re.search('att(.*)f32__',f); t=m.group(1) if m else 'none'
    B=[bad(s) for s in R]; sets.append(dict(tag=t,n=len(R),unique=len(set(R)),bad=sum(B)))
    assert len(R)==100
    prs=[p for p in itertools.combinations(range(100),2) if not B[p[0]] and not B[p[1]]]
    rng.shuffle(prs)
    # take pairs that use every story about equally often
    use=[0]*100; pick=[]; cap=1
    while len(pick)<NB*PER:
        for p in prs:
            if len(pick)<NB*PER and p not in pick and use[p[0]]<cap and use[p[1]]<cap:
                pick.append(p); use[p[0]]+=1; use[p[1]]+=1
        cap+=1
    rng.shuffle(pick)
    for n,(i,j) in enumerate(pick): PB[n%NB].append(dict(tag=t,i=i,j=j,s1=R[i],s2=R[j]))
    o=list(range(100)); rng.shuffle(o)
    for n,i in enumerate(o): SB[n%QB].append(dict(tag=t,i=i,bad=B[i],story=R[i]))
P=[];Q=[]
for b,L in enumerate(PB):
    rng.shuffle(L)
    with open(out+f'plot{b:02d}.txt','w') as h:
        for k,p in enumerate(L):
            h.write(f"=== PAIR {k} ===\n--- Story 1 ---\n{p.pop('s1')}\n--- Story 2 ---\n{p.pop('s2')}\n\n"); p.update(batch=b,n=k); P.append(p)
for b,L in enumerate(SB):
    rng.shuffle(L)
    with open(out+f'qual{b:02d}.txt','w') as h:
        for k,q in enumerate(L):
            q['sid']=f'S{b:02d}{k:02d}0000'; h.write(f"=== {q['sid']} ===\n{q.pop('story')}\n\n"); Q.append(q)
json.dump(dict(settings=sets,plot=P,quality=Q),open(out+'key.json','w'))
print(*sets,sep='\n'); print(len(P),len(Q))
