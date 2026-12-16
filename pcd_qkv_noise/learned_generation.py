"""Fit prompt edits on old trajectories. Test frozen edits on fresh story prompts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import torch
from torch.nn.functional import normalize
from persistent_influence import Experiment, RIDGE, WIDTH, NEAR, inputs
from forecast_generation import MODEL, REVISION, PROMPT, LIMIT, save, reasons, OPENINGS as OLD
from repeat_directions import views

OPENINGS=(
    'A red umbrella waits outside the door every sunny morning.',
    'The aquarium in the dentist’s office is full of tiny paper boats.',
    'A message appears on the scoreboard after everyone leaves the stadium.',
    'Halfway through the spelling contest, all the vowels disappear.',
    'The elevator opens onto a beach on the seventh floor.',
    'A photograph in the museum changes whenever someone sneezes.',
    'The moon is missing from every drawing in the art room.',
    'A train ticket falls out of a loaf of bread.',
    'A row of tiny doors runs along the base of the old oak tree.',
    'The school radio begins broadcasting tomorrow’s weather in a familiar voice.',
)
METHODS=('clean','random','movement','consistent','specific')
AXES=4
DIRECTIONS=2*AXES
REPEATS=7
BATCH=7
SEED=4500000
TARGET=.04
assert not set(OPENINGS)&set(OLD)


def objectives(h):
    # [prompt, projection, story, coordinate]. Use identical output
    # projections across prompts so the between-prompt term is unbiased.
    p,s,n,w=h.shape
    flat=h.reshape(-1,w)
    power=flat.T@flat/(p*s*n)
    means=h.mean(2)
    m=means.reshape(-1,w)
    second=m.T@m/(p*s)
    within=(n*second-power)/(n-1)
    pooled=means.mean(0)
    between=(p*pooled.T@pooled/s-second)/(p-1)
    return power,within,within-between


@torch.no_grad()
def solve(banks,k):
    near,hid=[torch.cat([b[key][None] for b in banks]) for key in ('near','hidden')]
    raw=torch.cat([t.flatten(0,2) for t in (near,hid)])
    q=torch.linalg.qr(raw.T.contiguous(),mode='reduced').Q
    g=(near@q).double().flatten(0,2)
    a=g.T@g/len(g)
    rho=RIDGE*torch.trace(a)/len(g)
    lower=torch.linalg.cholesky(a+rho*torch.eye(len(a),device=a.device,dtype=a.dtype))
    inv=torch.linalg.solve_triangular(lower,torch.eye(len(a),device=a.device,dtype=a.dtype),upper=False)
    result=[]
    for target in objectives((hid@q).double()):
        vals,vecs=torch.linalg.eigh(inv@target@inv.T)
        assert vals[-k]>0
        result.append(normalize((inv.T@vecs[:,-k:].flip(1)).float().T@q.T,dim=1))
    return torch.stack(result)


@torch.inference_mode()
def calibrate(exp,records,axes):
    # Mean over the original ten prompts and both signs. One unseen training
    # continuation per opening. Each axis has one frozen length for all new prompts.
    refs=[]
    for data in records:
        x,n=inputs(data,'cal',exp.dev)
        x=x[:1,:n+3]
        refs.append((x,n,exp.reference(x,n,True)[0]))
    v=axes.flatten(0,1)
    lengths=torch.full((len(v),),12.,device=v.device)
    def cost(lengths):
        outputs=[]
        for x,n,ref in refs:
            shifts=torch.cat([v*lengths[:,None],-v*lengths[:,None]])
            parts=[]
            for group in shifts.split(16):
                l,_,_=exp.run(x.expand(len(group),-1),n,group,NEAR,True)
                parts.append(exp.kl(l,ref).mean(1))
            outputs.append(torch.cat(parts).view(2,-1).mean(0))
        return torch.stack(outputs).mean(0).to(v.device)
    best=torch.full_like(lengths,float('inf'))
    radius=lengths
    for iteration in range(3):
        measured=cost(lengths)
        assert torch.isfinite(measured).all()
        keep=(measured-TARGET).abs()<(best-TARGET).abs()
        best=torch.where(keep,measured,best)
        radius=torch.where(keep,lengths,radius)
        lengths=(lengths*(TARGET/measured.clamp_min(1e-7)).sqrt()).clamp(.1,36)
        print('Calibration',iteration+1,best.view(-1,AXES).mean(1).tolist(),flush=True)
    return radius.view(-1,AXES),best.view(-1,AXES)


def fit(folder,exp):
    bankpath=folder/'bank.pt'
    if bankpath.exists():
        return torch.load(bankpath,map_location=exp.site,weights_only=True)
    data=json.loads((folder/'inputs.json').read_text())
    assert data['model']==MODEL and data['revision']==REVISION and len(data['data'])==10
    records=data['data']
    banks=[]
    for i,row in enumerate(records):
        path=folder/f'common{i}.pt'
        if not path.exists():
            g=exp.gradients(row,i)
            torch.save({key:g[key].cpu() for key in ('near','hidden')},path)
        banks.append(torch.load(path,map_location=exp.site,weights_only=True))
        print('Fitted gradients',i+1,flush=True)
    opt=solve(banks,AXES)
    rng=torch.Generator(device=exp.site).manual_seed(SEED)
    random=normalize(torch.randn(1,AXES,exp.width,device=exp.site,generator=rng),dim=-1)
    axes=torch.cat([random,opt])
    assert torch.isfinite(axes).all()
    radii,kl=calibrate(exp,records,axes)
    weighted=axes*radii[:,:,None]
    signed=torch.cat([weighted,-weighted],1)
    bank=torch.cat([torch.zeros_like(signed[:1]),signed])
    flat=axes.flatten(0,1)
    save(folder/'fit.json',dict(radii=radii.tolist(),cost=kl.tolist(),cosines=(flat@flat.T).tolist()))
    torch.save(bank.cpu(),bankpath)
    return bank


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
        assert data['opening']==OPENINGS[i] and len(data['stories'])==BATCH*len(METHODS)
        for k,row in enumerate(data['stories']):
            d,r=layout[k%BATCH]
            method=METHODS[k//BATCH]
            assert (row['direction'],row['repeat'],row['method'])==(d,r,method)
            assert row['ids'][:WIDTH]==data['fixed']
            assert (method,d,r) not in order
            order[method,d,r]=row
    rows=[order[m,d,t] for m in METHODS for d in range(DIRECTIONS) for t in range(REPEATS)]
    assert len({tuple(row['ids'][:WIDTH]) for row in rows})==1
    return rows


def quality(folder):
    from constraint_metrics_en import EnglishConstraintChecker, WHOLE_STORY_CONSTRAINTS as all_rules, WHOLE_STORY_SCORED as main
    checker=EnglishConstraintChecker(constraints=all_rules,present_ratio_threshold=.90,min_grade_level=3)
    print('Rule checks',checker.backend,flush=True)
    rows=[]
    for i in range(len(OPENINGS)):
        scores=[]
        for story in read_prompt(folder,i):
            out=checker.evaluate(story['text'])
            checks={k:out.checks[k] for k in all_rules}
            scores.append(dict(checks=checks,failures=sum(checks[k] is False for k in main),
                               passed=all(checks[k] for k in main),full=all(checks.values()),
                               grade=out.grade_level))
        rows.append(scores)
    save(folder/'rules.json',dict(backend=checker.backend,rows=rows))


def generate(folder):
    from transformers import AutoTokenizer
    import transformers
    exp=Experiment()
    exp.shared_probes=True
    model=exp.model
    dev=exp.dev
    block=exp.layer
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    bank=fit(folder,exp)
    assert bank.shape==(len(METHODS),DIRECTIONS,exp.width)
    torch.cuda.empty_cache()
    metadata=dict(revision=REVISION,prompt=PROMPT,openings=list(OPENINGS),methods=list(METHODS),
        width=WIDTH,layer=16,seed=SEED,dimension=bank.size(-1),transformers=transformers.__version__,
        batch=BATCH,repeats=REPEATS,target=TARGET)
    save(folder/'setup.json',metadata)
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos])|{tok.eos_token_id}
    chat=tok.apply_chat_template([dict(role='user',content=PROMPT)],tokenize=False,
                                 add_generation_prompt=True,enable_thinking=False)
    def sample(logits,rng):
        assert torch.isfinite(logits).all()
        noise=torch.empty((BATCH,len(tok)),device=dev).exponential_(generator=rng).log_()
        return (logits.view(len(METHODS),BATCH,-1)-noise[None]).argmax(-1).flatten()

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
        n=len(layout)*len(METHODS)
        rng=torch.Generator(device=dev).manual_seed(seed)
        offsets=bank[:,[d for d,_ in layout]].flatten(0,1)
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
        assert len(seen)==1 and max(seen[0][:BATCH])==0 and min(seen[0][BATCH:])>0.05
        # Same supplied prefix for all rows. Measure change before generation
        # and after each of the eight fixed tokens, relative to paired clean rows.
        lp=out.logits[:,:,:len(tok)].to(dev,dtype=torch.float32).log_softmax(-1)
        kl=((lp-lp[:BATCH].repeat(len(METHODS),1,1))*lp.exp()).sum(-1).tolist()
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
            truncated=len(text.split())>300 or end==LIMIT-WIDTH
            d,r=layout[k%BATCH]
            stories.append(dict(direction=d,repeat=r,method=METHODS[k//BATCH],ids=ids,
                      text=text,issues=reasons(text,False)+(['over limit'] if truncated else []),kl=kl[k],measured_norm=seen[0][k],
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
    result=compute(scores,rows,rank,DIRECTIONS,REPEATS,len(METHODS))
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
        assert torch.cuda.device_count()==2
        torch.multiprocessing.spawn(worker,args=(args.out,),nprocs=2,join=True)
        quality(args.out)
