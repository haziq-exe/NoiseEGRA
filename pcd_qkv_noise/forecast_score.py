"""Score the saved opening panels. Run generation and scoring in separate GPU processes."""
from pathlib import Path
import argparse
import sys
import subprocess
import json
from forecast_generation import OPENINGS, select_previews, save


def panel(obj):
    hist=[r for r in obj['history'] if not r['issues']][:20]
    assert len(hist)==20
    candidates=[]
    previews=[]
    futures=[]
    for i,c in enumerate(obj['candidates']):
        keep=select_previews(obj['preview'],c['id'])
        if len(keep)!=4:
            continue
        candidates.append(c)
        previews.extend(obj['preview'][j] for j in keep)
        fresh=obj['future'][4*i:4*i+4]
        assert all(r['ids'][0]==c['id'] for r in fresh)
        futures.extend(fresh)
    assert len(candidates)>=2
    assert all(len(set(r['seed'] for r in left)&set(r['seed'] for r in right))==0
               for left,right in [(hist,previews),(hist,futures),(previews,futures)])
    return hist, candidates, previews, futures


def build(folder, kind):
    texts={}
    def add(s):
        s=' '.join(s.split())
        assert s
        return texts.setdefault(s,len(texts))
    groups=[]
    for i,op in enumerate(OPENINGS):
        obj=json.loads((folder/f'prompt{i}.json').read_text())
        assert op==obj['opening']
        hist,c,short,fresh=panel(obj)
        for start in [0,10]:
            bank=hist[start:start+10]
            for cut in (['text'] if kind=='BGE' else ['text','short']):
                group=dict(prompt=i,history=start//10,cut=cut,candidates=[v['id'] for v in c])
                if kind=='BGE':
                    # Evaluate every outcome, including any low-quality generations.
                    for view in ['body','late','first100','ending']:
                        def transform(s):
                            w=s.split()
                            return {'body':s,'late':' '.join(w[len(w)//3:]),
                                    'first100':' '.join(w[:100]),'ending':' '.join(w[len(w)//2:])}[view]
                        h=[add(transform(r['text'] or '[empty]')) for r in bank]
                        group[view]=[[add(transform(r['text'] or '[empty]'))]+h for r in fresh]
                else:
                    h=[add(op+' '+r[cut]) for r in bank]
                    group['rows']=[[add(op+' '+r['text'])]+h for r in short]
                groups.append(group)
    return texts,groups


def worker(i,folder):
    import torch
    from score_matched import restored, NarrativeEncoder, MODELS, WEIGHTS
    from fit_verified import design, embed, score
    from narrative_novelty import _novelty
    import torch.nn.functional as F
    torch.cuda.set_device(i)
    torch.set_num_threads(1)
    device=f'cuda:{i}'
    names=['Qwen','Film plots','BGE']
    for j in ([0,2] if i==0 else [1]):
        name=names[j]
        texts,groups=build(folder,name)
        enc=NarrativeEncoder(name,device)
        print('Encoding',name,len(texts),'unique inputs',flush=True)
        with torch.no_grad():
            if name=='BGE':
                vectors=F.normalize(enc.encode(list(texts),verbose=True).float(),dim=-1)
            else:
                head=restored(folder,j,device)['events']
                # Use the exact preprocessing and view order used for fitting.
                from types import SimpleNamespace
                bank=embed(enc,SimpleNamespace(ids=texts))
                vectors=bank[0]
            for g in groups:
                if name=='BGE':
                    sims={}
                    for view in ['body','late','first100','ending']:
                        idx=torch.tensor(g.pop(view),device=device)
                        sims[view]=(vectors[idx[:,:1]]*vectors[idx[:,1:]]).sum(-1)
                    sims['both']=(sims['body']+sims['late'])/2
                else:
                    d=design(bank,g.pop('rows'))
                    sims={m:score(m,d,head=head) for m in ['original','body','events']}
                g['scores']={m:_novelty(s,.05).reshape(-1,4).tolist() for m,s in sims.items()}
                assert all(s.shape==(4*len(g['candidates']),10) and torch.isfinite(s).all() for s in sims.values())
            torch.save(dict(texts=texts,vectors=vectors.cpu()),folder/f'vectors{j}.pt')
        save(folder/f'forecast_scores{j}.json',dict(model=MODELS[name],groups=groups,
             checkpoint=WEIGHTS[j] if j<2 else None))
        print('Finished',name,'last encoding batch set at token limit',enc.at_limit,flush=True)
        del enc


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--score-only',action='store_true')
    args=p.parse_args()
    if not args.score_only:
        subprocess.run([sys.executable,'-u',str(Path(__file__).with_name('forecast_generation.py')),
                        '--out',str(args.out)],check=True)
    import torch
    if torch.cuda.device_count()<2:
        raise RuntimeError('Requires Kaggle with dual GPUs')
    torch.multiprocessing.spawn(worker,args=(args.out,),nprocs=2,join=True)
