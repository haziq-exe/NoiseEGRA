"""Kaggle. Compare repetitions of the same isotropic prompt edit with new draws."""
from pathlib import Path
import argparse
import json
import sys
import subprocess
import time
from forecast_generation import MODEL, REVISION, OPENINGS, PROMPT, LIMIT, save, reasons

DIRECTIONS=16
REPEATS=6
STRENGTHS=(0,12,36)
WIDTH=8
LAYER=16
SEED=4480000
BATCH=12


def schedule(i):
    """An independent draw for each (prompt, direction, replicate). Pair only doses."""
    import random
    order=[]
    # Balance directions across batches and random streams. A different permutation
    # in each replicate avoids clustering one direction into a single batch.
    rng=random.Random(SEED+1000*i+1)
    for r in range(REPEATS):
        labels=list(range(DIRECTIONS))
        rng.shuffle(labels)
        order.extend((d,r) for d in labels)
    assert len(order)%BATCH==0
    return [order[j:j+BATCH] for j in range(0,len(order),BATCH)]


def read_prompt(folder,i):
    order={}
    for j,layout in enumerate(schedule(i)):
        data=json.loads((folder/f'stories-{i}-{j}.json').read_text())
        assert data['opening']==OPENINGS[i] and len(data['stories'])==BATCH*len(STRENGTHS)
        for k,row in enumerate(data['stories']):
            d,r=layout[k%BATCH]
            strength=STRENGTHS[k//BATCH]
            assert (row['direction'],row['repeat'],row['strength'])==(d,r,strength)
            assert row['ids'][:WIDTH]==data['fixed']
            assert (strength,d,r) not in order
            order[strength,d,r]=row
    rows=[order[key] for key in sorted(order)]
    assert len({tuple(row['ids'][:WIDTH]) for row in rows})==1
    return rows


def generate(folder):
    import torch
    from torch.nn.functional import normalize
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import transformers
    assert torch.cuda.device_count()==2
    torch.set_num_threads(1)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.float16,
            device_map='balanced',max_memory={0:'12GiB',1:'12GiB'},use_safetensors=True).eval()
    assert all(p.is_cuda for p in model.parameters())
    dev=model.get_input_embeddings().weight.device
    block=model.model.layers[LAYER]
    site=next(block.parameters()).device
    gen=torch.Generator(device=site).manual_seed(SEED)
    bank=normalize(torch.randn((DIRECTIONS,model.config.hidden_size),generator=gen,device=site),dim=-1)
    assert torch.allclose(bank.norm(dim=1),torch.ones(DIRECTIONS,device=site),atol=1e-5)
    path=folder/'directions.pt'
    if path.exists():
        assert torch.equal(bank,torch.load(path,weights_only=True,map_location=site))
    else:
        torch.save(bank.cpu(),path)
    metadata=dict(revision=REVISION,prompt=PROMPT,openings=list(OPENINGS),strengths=list(STRENGTHS),
        width=WIDTH,layer=LAYER,seed=SEED,dimension=bank.size(1),transformers=transformers.__version__,
        cosines=(bank@bank.T).tolist(),batch=BATCH,repeats=REPEATS)
    save(folder/'setup.json',metadata)
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    chat=tok.apply_chat_template([dict(role='user',content=PROMPT)],tokenize=False,
                                 add_generation_prompt=True,enable_thinking=False)
    def sample(logits,rng):
        assert torch.isfinite(logits).all()
        noise=torch.empty((BATCH,len(tok)),device=dev).exponential_(generator=rng).log_()
        return (logits.view(len(STRENGTHS),BATCH,-1)-noise[None]).argmax(-1).flatten()

    @torch.inference_mode()
    def common(prefix,seed):
        # Draw the same initial eight tokens once, with the clean model.
        rng=torch.Generator(device=dev).manual_seed(seed)
        fixed=[]
        for _ in range(WIDTH):
            logits=model(input_ids=torch.tensor([prefix+fixed],device=dev),use_cache=False,
                         logits_to_keep=1).logits[0,-1,:len(tok)].float().to(dev)
            token=int(torch.multinomial(logits.softmax(0),1,generator=rng))
            assert token not in stops
            fixed.append(token)
        return fixed

    @torch.inference_mode()
    def one_batch(prefix,fixed,layout,seed):
        n=len(layout)*len(STRENGTHS)
        rng=torch.Generator(device=dev).manual_seed(seed)
        offsets=torch.cat([bank[[d for d,_ in layout]]*s for s in STRENGTHS])
        seen=[]
        def hook(module,inputs,result):
            h=result[0] if isinstance(result,tuple) else result
            lo=len(prefix)-WIDTH
            hi=len(prefix)
            assert h.shape[:2]==(n,hi+len(fixed))
            z=h.clone()
            z[:,lo:hi]+=offsets[:,None,:].to(h)
            seen.append((z[:,lo:hi].float()-h[:,lo:hi].float()).norm(dim=-1).mean(-1).tolist())
            return (z,)+result[1:] if isinstance(result,tuple) else z
        x=torch.tensor([prefix+fixed]*n,device=dev)
        handle=block.register_forward_hook(hook)
        try:
            out=model(input_ids=x,use_cache=True,logits_to_keep=WIDTH+1)
        finally:
            handle.remove()
        assert len(seen)==1 and max(seen[0][:BATCH])==0 and min(seen[0][BATCH:])>11
        # Same supplied prefix for all rows. Measure change before generation
        # and after each of the eight fixed tokens, relative to paired clean rows.
        lp=out.logits[:,:,:len(tok)].to(dev,dtype=torch.float32).log_softmax(-1)
        kl=((lp-lp[:BATCH].repeat(3,1,1))*lp.exp()).sum(-1).tolist()
        del lp
        done=torch.zeros(n,device=dev,dtype=torch.bool)
        sampled=[]
        for j in range(LIMIT-WIDTH):
            logits=out.logits[:,-1,:len(tok)].float().to(dev).contiguous()
            z=sample(logits,rng)
            sampled.append(z)
            for t in stops:
                done|=z==t
            if done.all() or j+1==LIMIT-WIDTH:
                break
            out=model(input_ids=z[:,None],use_cache=True,past_key_values=out.past_key_values,logits_to_keep=1)
        stories=[]
        for k,ids in enumerate(torch.stack(sampled,1).tolist()):
            end=next((j for j,t in enumerate(ids) if t in stops),len(ids))
            ids=fixed+ids[:end]
            text=tok.decode(ids,skip_special_tokens=True).strip()
            if len(text.split())>300:
                text=' '.join(text.split()[:300])
            d,r=layout[k%BATCH]
            stories.append(dict(direction=d,repeat=r,strength=STRENGTHS[k//BATCH],ids=ids,
                      text=text,issues=reasons(text,False),kl=kl[k],measured_norm=seen[0][k],
                      stream=seed,row=k%BATCH))
        return stories

    for i,opening in enumerate(OPENINGS):
        prefix=tok.encode(chat+opening+'\n\n',add_special_tokens=False)
        seed=SEED+1000*i
        fixed=common(prefix,seed+2)
        for j,layout in enumerate(schedule(i)):
            out=folder/f'stories-{i}-{j}.json'
            if out.exists():
                continue
            start=time.monotonic()
            stories=one_batch(prefix,fixed,layout,seed+10+j)
            save(out,dict(opening=opening,prefix=prefix,fixed=fixed,stories=stories,
                          seconds=time.monotonic()-start))
            print('Opening',i+1,'batch',j+1,'flagged',sum(bool(r['issues']) for r in stories),
                  'seconds',round(time.monotonic()-start,1),flush=True)
        read_prompt(folder,i)


def views(text):
    w=text.split()
    return dict(ending=' '.join(w[-64:]),whole=text,late=' '.join(w[len(w)//3:]),
                opening=' '.join(w[:64]))


def worker(rank,folder):
    import torch
    from narrative_encoder import NarrativeEncoder,MODELS
    from torch.nn.functional import normalize
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    name=['BGE','Qwen'][rank]
    model=NarrativeEncoder(name,f'cuda:{rank}')
    rows=[read_prompt(folder,i) for i in range(len(OPENINGS))]
    data=[views(r['text']) for group in rows for r in group]
    scores={}
    with torch.inference_mode():
        for view in ('ending','whole','late','opening'):
            x=normalize(model.encode([d[view] for d in data],batch_size=24).float(),dim=-1)
            assert torch.isfinite(x).all()
            scores[view]=x.cpu()
            print(name,view,'limit',model.at_limit,flush=True)
    torch.save(dict(model=MODELS[name],vectors=scores),folder/f'{name}-vectors.pt')
    from repeat_statistics import compute
    result=compute(scores,rows,rank)
    save(folder/f'{name}-results.json',result)
    print(name,'analysis complete',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--phase',choices=['all','generation','evaluation'],default='all')
    args=ap.parse_args()
    if args.phase=='generation':
        generate(args.out)
    else:
        if args.phase=='all':
            subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--phase','generation',
                             '--out',str(args.out)],check=True)
        import torch
        assert torch.cuda.device_count()==2
        torch.multiprocessing.spawn(worker,args=(args.out,),nprocs=2,join=True)
