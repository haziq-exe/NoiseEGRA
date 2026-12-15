"""GPU-only branching experiment. Do not choose paths using completed-story scores."""
import argparse
import json
from pathlib import Path
from statistics import mean
import time
from forecast_generation import MODEL,REVISION,OPENINGS,PROMPT,LIMIT,eligible,reasons,save


def opening_choice(folder,index):
    groups=json.loads((folder/'forecast_scores0.json').read_text())['groups']
    g,=[g for g in groups if (g['prompt'],g['history'],g['cut'])==(index,0,'text')]
    return g['candidates'][max(range(len(g['candidates'])),key=lambda i:mean(g['scores']['body'][i]))]


def usable(obj):
    return [r for r in obj['history'] if not r['issues']][:20]


def key(index,start,middle=None):
    return f'{index}-{start}-'+('x' if middle is None else str(middle))


def panel_ids(rows,options):
    result=[]
    for c in options:
        indexes=[i for i,r in enumerate(rows) if r['ids'][0]==c['id'] and not r['issues']]
        if len(indexes)>=4:
            result.append(indexes[:4])
    return result


def run(folder):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from narrative_encoder import NarrativeEncoder
    from narrative_novelty import novelty
    from torch.nn.functional import normalize
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==2
    info=json.loads((folder/'forecast.json').read_text())
    assert info['revision']==REVISION and info['prompt']==PROMPT and info['openings']==list(OPENINGS)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.float16,
                   device_map='balanced',max_memory={0:'12GiB',1:'12GiB'},use_safetensors=True).eval()
    assert all(p.is_cuda for p in model.parameters())
    dev=model.get_input_embeddings().weight.device
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos]) | {tok.eos_token_id}
    special=set(tok.all_special_ids)|stops
    encoder=NarrativeEncoder('Qwen','cuda:1')
    print('Loaded both models',flush=True)
    def decode(ids):
        return tok.decode(ids,skip_special_tokens=True).strip()

    def vectors(texts):
        cleaned=[' '.join(t.split()) for t in texts]
        return normalize(encoder.encode(cleaned,batch_size=8).float(),dim=-1)

    @torch.inference_mode()
    def probabilities(ids):
        x=torch.tensor([ids],device=dev)
        logits=model(input_ids=x,logits_to_keep=1).logits[0,-1,:len(tok)].float()
        p=logits.softmax(-1)
        values,ix=p.topk(51)
        top=[dict(id=t,p=v,s=tok.decode([t])) for v,t in zip(values.tolist(),ix.tolist())]
        return p,top

    def draw(p,seed,n):
        rng=torch.Generator(device=dev).manual_seed(seed)
        return torch.multinomial(p,n,replacement=True,generator=rng).tolist()

    @torch.inference_mode()
    def extend(prefix,force,count,seed,shared=0):
        # First token already specified. Repeat random draws only across paired
        # branches of the prefix or across the eight candidates of a preview.
        n=len(force)
        assert not shared or n%shared==0
        rng=torch.Generator(device=dev).manual_seed(seed)
        x=torch.tensor([prefix+[t] for t in force],device=dev)
        cache=None
        done=torch.tensor([t in stops for t in force],device=dev)
        steps=[x[:,-1]]
        for _ in range(count-1):
            o=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=o.past_key_values
            logits=o.logits[:,-1,:len(tok)].to(device=dev,dtype=torch.float32)
            if not torch.isfinite(logits).all():
                raise ValueError('nonfinite generator logits')
            g=torch.empty((shared or n,len(tok)),device=dev).exponential_(generator=rng).log_()
            if shared:
                g=g.repeat(n//shared,1)
            z=(logits-g).argmax(-1)
            x=z[:,None]
            steps.append(z)
            for t in stops:
                done|=z==t
            if done.all():
                break
        seq=torch.stack(steps,1).tolist()
        return [ids[:next((j for j,t in enumerate(ids) if t in stops),len(ids))] for ids in seq]

    def record(prior,ids,preview):
        text=decode(prior+ids)
        if len(text.split())>300:
            text=' '.join(text.split()[:300])
        suffix=decode(ids)
        if len(text.split())==300:
            suffix=' '.join(suffix.split()[:max(1,300-len(decode(prior).split()))])
        # A suffix can start inside a phrase. Test coherence in its original context.
        flags=reasons(text,preview)
        if preview and len(suffix.split())<18:
            flags.append('short preview')
        return dict(ids=ids,text=text,suffix=suffix,issues=flags)

    def evaluate(tag,prior,seed):
        path=folder/('branch-'+tag+'.json')
        if path.exists():
            data=json.loads(path.read_text())
            assert data['prior']==prior and data['seed']==seed
            return data
        started=time.monotonic()
        pos=len(prior)
        assert pos in (32,64)
        ids=prompt+prior
        p,top=probabilities(ids)
        opts=[c for c in top if c['id'] not in special and eligible(c['s'])][:8]
        assert len(opts)>=2
        forced=[c['id'] for c in opts for _ in range(4)]
        previews=[]
        for attempt in range(2):
            seqs=extend(ids,forced,64,seed+attempt,4)
            previews.extend(record(prior,t,True) for t in seqs)
            selected=panel_ids(previews,opts)
            if len(selected)==len(opts):
                break
        assert len(selected)>=2
        candidates=[previews[row[0]]['ids'][0] for row in selected]
        # The live selector sees only previews and the first ten earlier stories.
        samples=[previews[k]['text'] for row in selected for k in row]
        vals=novelty(vectors(samples),bank).view(-1,4).mean(-1).tolist()
        choice=candidates[max(range(len(vals)),key=vals.__getitem__)]
        ctrl=draw(p,seed+2,4)
        # Four independent endings per candidate plus four unrestricted samples.
        forced=[c for c in candidates for _ in range(4)]+ctrl
        seqs=extend(ids,forced,LIMIT-pos,seed+3)
        outcomes=[record(prior,t,False) for t in seqs]
        assert all(t['ids'] and t['ids'][0]==z for t,z in zip(outcomes[:-4],forced[:-4]))
        data=dict(tag=tag,prior=prior,prefix_text=decode(prior),pos=pos,seed=seed,top=top,
                  options=opts,previews=previews,selected=selected,candidates=candidates,values=vals,
                  choice=choice,control=ctrl,outcomes=outcomes,seconds=time.monotonic()-started)
        save(path,data)
        print('Panel',tag,'tokens',pos,'candidates',len(candidates),'flagged',
              sum(bool(r['issues']) for r in outcomes),'seconds',round(data['seconds'],1),flush=True)
        return data

    from hidden_forecast import hidden_trial
    for i,op in enumerate(OPENINGS):
        obj=json.loads((folder/f'prompt{i}.json').read_text())
        assert obj['opening']==op
        prompt=obj['prefix']
        assert decode(prompt).endswith(op)
        history=usable(obj)
        assert len(history)==20
        bank=vectors([r['text'] for r in history[:10]])
        save(folder/f'history{i}.json',{pos:[decode(r['ids'][pos:]) for r in history] for pos in (32,64)})
        seed=4460000+1000*i
        if not (folder/f'hidden{i}.json').exists():
            with torch.inference_mode():
                hidden_trial(model,tok,dev,stops,prompt,history,[decode(r['ids'][64:]) for r in history],
                             vectors,seed+90,record,folder,i)
            torch.cuda.empty_cache()
        path=folder/f'paths{i}.json'
        if path.exists():
            tree=json.loads(path.read_text())
        else:
            p,_=probabilities(prompt)
            start=draw(p,seed,1)+[opening_choice(folder,i)]
            initial=extend(prompt,start,32,seed+1,1)
            tree=dict(initial=initial,forks={})
            save(path,tree)
        for a,prior in enumerate(tree['initial']):
            mid=evaluate(key(i,a),prior,seed+10)
            if str(a) not in tree['forks']:
                p,_=probabilities(prompt+prior)
                forced=draw(p,seed+20,1)+[mid['choice']]
                branches=extend(prompt+prior,forced,32,seed+21,1)
                tree['forks'][str(a)]=[prior+v for v in branches]
                save(path,tree)
            for b,next_prior in enumerate(tree['forks'][str(a)]):
                assert len(next_prior)==64 and next_prior[:32]==prior
                evaluate(key(i,a,b),next_prior,seed+30)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
