"""Score blind comparisons on Kaggle. No training, thresholds or access to the key."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_verified import (Adapter, Corpus, EventDistance, METHODS, MODELS, NAMES,
                          NarrativeEncoder, design, embed, predictions)

WEIGHTS = ('f88874b75b12b99939efcc35770feab0b392481665f775152d4b110db0ae7757',
           '55b8869b2647ec79dc153bd757773b1ca1a369ca7c71f1b91d2fad0957bc244d')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restored(folder,i,device):
    path = folder/f'verified{i}.pt'
    if sha(path)!=WEIGHTS[i]:
        raise ValueError('checkpoint differs from original study')
    weights = torch.load(path,map_location=device,weights_only=True)
    if weights['model'] != MODELS[NAMES[i]]:
        raise ValueError('incorrect encoder revision')
    heads = dict(projection=Adapter(1024,'global'),events=EventDistance())
    for k,h in heads.items():
        h.load_state_dict(weights[k],strict=True)
        h.to(device).requires_grad_(False).eval()
    heads['lexical_fit'] = weights['lexical_fit']
    return heads


@torch.no_grad()
def worker(i,folder):
    start = time.monotonic()
    torch.cuda.set_device(i)
    torch.set_num_threads(1)
    name = NAMES[i]
    data = json.loads((folder/'blind.json').read_text())
    corpus = Corpus()
    for row in data.values():
        corpus.triple('blind',*row)
    assert len(data)==64 and len(corpus.ids)==80
    device = f'cuda:{i}'
    heads = restored(folder,i,device)
    encoder = NarrativeEncoder(name,device)
    report = dict(encoder=name, model=MODELS[name], checkpoint=WEIGHTS[i],
                  blind=sha(folder/'blind.json'), ids=list(data), batches={})
    # The batch of 24 is primary. The smaller repeat measures numerical sensitivity.
    encode = encoder.encode
    for size in [24,7]:
        encoder.encode = lambda texts,verbose=False: encode(texts,batch_size=size,verbose=verbose)
        bank = embed(encoder,corpus)
        rows = corpus.tests['blind']
        scores = predictions(bank[0], design(bank,rows), heads)
        swapped = predictions(bank[0],design(bank,[[a,y,x] for a,x,y in rows]),heads)
        assert set(scores)==set(METHODS)
        for method,s in scores.items():
            assert s.shape==(64,2) and torch.isfinite(s).all()
            assert torch.allclose(s,swapped[method].flip(-1),atol=1e-6,rtol=0)
        report['batches'][size] = {m:s.tolist() for m,s in scores.items()}
    report['seconds'] = time.monotonic()-start
    (folder/f'blind_scores{i}.json').write_text(json.dumps(report,allow_nan=False))
    print(name,'finished both batch sizes and candidate order checks',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    out=p.parse_args().out
    if torch.cuda.device_count()<2:
        raise RuntimeError('two GPUs required')
    torch.multiprocessing.spawn(worker,args=(out,),nprocs=2,join=True)
