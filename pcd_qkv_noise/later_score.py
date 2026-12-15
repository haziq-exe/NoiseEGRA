"""Run later-token generation and independently score previews and outcomes on Kaggle."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from forecast_generation import OPENINGS,save
from later_generation import key,usable


def layout(folder,name):
    texts={}
    def add(s):
        t=' '.join(s.split()) or '[empty]'
        return texts.setdefault(t,len(texts))
    groups=[]
    read=lambda f: json.loads((folder/f).read_text())
    for i,op in enumerate(OPENINGS):
        obj=read(f'prompt{i}.json')
        assert obj['opening']==op
        history=usable(obj)
        tails=read(f'history{i}.json')
        tags=[key(i,a,b) for a in range(2) for b in (None,0,1)]
        if name=='BGE':
            tags.append('hidden')
        for tag in tags:
            hidden=tag=='hidden'
            if hidden:
                data=read(f'hidden{i}.json')
                pos=64
                rows=data['stories']
            else:
                data=read('branch-'+tag+'.json')
                pos=data['pos']
                if name=='BGE':
                    rows=data['outcomes']
                else:
                    rows=[data['previews'][k] for chosen in data['selected'] for k in chosen]
            for h in ([0] if hidden else [0,1]):
                start=10*h
                prior=history[start:start+10]
                matched=tails[str(pos)][start:start+10]
                g=dict(tag=tag,prompt=i,history=h,pos=pos)
                def pairs(q,p):
                    ref=[add(s) for s in p]
                    return [[add(t)]+ref for t in q]
                if name=='BGE':
                    for view in ['body','late','ending','suffix','suffix_late','first100']:
                        def transform(r,tail):
                            s=tail if view.startswith('suffix') else r['text']
                            words=s.split()
                            if view in ('late','suffix_late'):
                                return ' '.join(words[len(words)//3:])
                            if view=='ending':
                                return ' '.join(words[len(words)//2:])
                            if view=='first100':
                                return ' '.join(words[:100])
                            return s
                        g[view]=pairs([transform(r,r['after64' if hidden else 'suffix']) for r in rows],
                                      [transform(r,s) for r,s in zip(prior,matched)])
                else:
                    g['rows']=pairs([op+' '+r['text'] for r in rows],[op+' '+r['text'] for r in prior])
                    if name=='Qwen':
                        g['suffix']=pairs([r['suffix'] for r in rows],matched)
                        g['short']=pairs([r['suffix'] for r in rows],[r['short'] for r in prior])
                groups.append(g)
    return texts,groups


def worker(rank,folder):
    import torch
    import torch.nn.functional as F
    from score_matched import restored,NarrativeEncoder,MODELS
    from fit_verified import design,embed,score
    from narrative_novelty import _novelty
    from types import SimpleNamespace
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device=f'cuda:{rank}'
    for name in (['Qwen','BGE'] if rank==0 else ['Film plots']):
        path=folder/(name.split()[0]+'-later.json')
        if path.exists():
            continue
        texts,groups=layout(folder,name)
        print(name,len(texts),'inputs',flush=True)
        enc=NarrativeEncoder(name,device)
        with torch.no_grad():
            if name=='Film plots':
                head=restored(folder,1,device)['events']
                bank=embed(enc,SimpleNamespace(ids=texts))
            else:
                vec=F.normalize(enc.encode(list(texts),batch_size=16).float(),dim=-1)
            if name=='Qwen':
                from narrative_adapter import encode_features
                views,_=encode_features(enc,list(texts))
            for g in groups:
                def cosine(k):
                    idx=torch.tensor(g.pop(k),device=device)
                    return (vec[idx[:,:1]]*vec[idx[:,1:]]).sum(-1)
                if name=='BGE':
                    sims={k:cosine(k) for k in ('body','late','ending','suffix','suffix_late','first100')}
                    sims['both']=(sims['body']+sims['late'])/2
                    sims['after']=(sims['suffix']+sims['suffix_late'])/2
                elif name=='Qwen':
                    # For the two original forecasts, reuse the exact preprocessed
                    # texts below. No embedding of a suffix uses the supplied sentence.
                    idx=torch.tensor(g.pop('rows'),device=device)
                    x=views[idx]
                    dots=(x[:,:1]*x[:,1:]).sum(-1)
                    sims=dict(original=dots[:,:,:2].mean(-1),body=dots[:,:,2],
                              suffix=cosine('suffix'),short=cosine('short'))
                else:
                    d=design(bank,g.pop('rows'))
                    sims=dict(events=score('events',d,head=head),film_body=d['body'])
                assert all(torch.isfinite(v).all() and v.size(1)==10 for v in sims.values())
                g['scores']={m:_novelty(v,.05).view(-1,4).tolist() for m,v in sims.items()}
        save(path,dict(model=MODELS[name],groups=groups))
        print(name,'finished',len(groups),'panels',flush=True)
        del enc


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--score-only',action='store_true')
    args=parser.parse_args()
    if not args.score_only:
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('later_generation.py')),
                        '--out',str(args.out)],check=True)
    import torch
    assert torch.cuda.device_count()==2
    torch.multiprocessing.spawn(worker,args=(args.out,),nprocs=2,join=True)
