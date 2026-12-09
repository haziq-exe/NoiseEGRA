import json,re,collections,statistics as st,zlib,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
E=str(HERE.parents[1]/'experiments')+'/'
def load(d):
    K=json.load(open(d+'/key.json'));R=json.load(open(d+'/replies.json'));A={};Q={};who={}
    for n,t in R.items():
        if n.startswith('plot'):
            for k,a in re.findall(r'^\s*(\d+)\s*:\s*([YN]{4})',t,re.M):A[int(n[4:]),int(k)]=a
        else:
            for s,v in re.findall(r'(S\d{8})\s*:\s*(\d+)',t):Q[s]=int(v);who[s]=n
    return K,A,Q,who
def fm(v):
    x=[float(y) for y in v.split(',')]
    return 'L'+format(zlib.crc32(','.join(f'{y:g}' for y in x).encode())&0xFFFFFF,'06x') if len(x)>1 else f'{x[0]:g}'.replace('.','p')
def rules(runs):
    V={}
    for r in runs:
        for sec in open(E+r+'/log.txt').read().split('=== point ')[1:]:
            h=sec.split('\n')[0].split(': ',1)[1]; sp=[x.split(':') for x in h.split()] if h.strip()!='no noise' else []
            t=''.join(w+fm(v) for w,v in sp) or 'none'; t=(t+'f32').split('f32')[0]; assert (r,t) not in V; m=re.search(r'push held at 2.5\s+(\d+)\s+([\d.]+)',sec)
            kn={w:[0.0]*8 for w in 'qkv'}
            for w,v in sp:
                x=[float(y) for y in v.split(',')]; kn[w]=x if len(x)>1 else x*8
            V[r,t]=(float(m.group(2)) if m else None,kn)
    return V
def table(d):
    K,A,Q,who=load(d); runs=sorted({s['run'] for s in K['settings']}); V=rules(runs)
    P=collections.defaultdict(list);U=collections.defaultdict(list)
    bm=collections.defaultdict(list);wm=collections.defaultdict(list)
    for p in K['plot']: bm[p['batch']].append(A[p['batch'],p['n']].count('Y'))
    for q in K['quality']: wm[who[q['sid']]].append(Q[q['sid']])
    gp=st.mean(x for v in bm.values() for x in v); gq=st.mean(x for v in wm.values() for x in v)
    for p in K['plot']: P[p['run'],p['tag']].append(A[p['batch'],p['n']].count('Y')-st.mean(bm[p['batch']])+gp)
    for q in K['quality']: U[q['run'],q['tag']].append(Q[q['sid']]-st.mean(wm[who[q['sid']]])+gq)
    out=[]
    for s in K['settings']:
        k=(s['run'],s['tag']); ru,kn=V[k]
        out.append(dict(run=s['run'],tag=s['tag'],knobs=kn,rules=ru,bad=s['bad']/s['n'],n=s['n'],scored=s['scored'],plot=st.mean(P[k]) if k in P else None,n_pairs=len(P.get(k,[])),quality=st.mean(U[k]) if k in U else None))
    return out,K,A,Q,who,bm,wm
if __name__=='__main__':
    out,K,A,Q,who,bm,wm=table(sys.argv[1])
    print('pairs missing',sum((p['batch'],p['n']) not in A for p in K['plot']),'ratings',len(Q),'of',len(K['quality']))
    print('batch plot means',[round(st.mean(v),2) for k,v in sorted(bm.items())])
    tag=collections.defaultdict(list)
    for q in K['quality']: tag[q['run'],q['tag']].append((who[q['sid']],Q[q['sid']]))
    for w in sorted(wm):
        a=[];b=[];la=[];lb=[]
        for n,q in enumerate([q for q in K['quality'] if who[q['sid']]==w]):
            o=[v for ww,v in tag[q['run'],q['tag']] if ww!=w]; a.append(Q[q['sid']]);b.append(st.mean(o))
        print(w,'mean',round(st.mean(a),2),'corr with other raters\' setting mean',round(st.correlation(a,b),2),'last25',(round(st.correlation(a[50:],b[50:]),2) if len(a)>51 else '-'))
    json.dump(out,open('table.json','w'))
    S=[o for o in out if o['scored']]
    for o in sorted(S,key=lambda o:-o['quality']): print(o['run'][:4],o['tag'][:26],'|',{w:round(st.mean(o['knobs'][w]),2) for w in 'qkv'},'| shared',round(o['plot'],2),'| q',round(o['quality'],2),'| rules',o['rules'],'| bad',round(o['bad'],2))
