"""Kaggle only. Paired previews and independent completions for ten unseen openings."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'noiseegra'))
from coherence import CoherenceFilter

MODEL = 'Qwen/Qwen3-8B'
OPENINGS = (
    'A single muddy footprint appears on the ceiling of the school library.',
    'At the bus stop, a paper bag starts to sing.',
    'The last bicycle in the repair shop belongs to nobody in town.',
    'A small green light flashes under the frozen pond.',
    'On the day of the parade, every clock in town stops at noon.',
    'A box of letters arrives at the bakery just before closing time.',
    'There is an extra seat on the school bus this morning.',
    'The tallest sunflower in the garden bends toward the house.',
    'During the rehearsal, a stranger in the audience starts to clap.',
    'A thin trail of sand leads from the kitchen to the attic.',
)
PROMPT = """Write one short story for a middle-school reader.

Aim for roughly 150 words -- long enough for something to happen in it.

The story must satisfy every one of these requirements:
- it is written in the present tense throughout (at least 90% of its verbs)
- the sentences have some length and range to them rather than being as short as possible (Flesch-Kincaid grade at least 3)
- somebody speaks out loud, inside quotation marks
- exactly one character is given a name; anyone else is referred to without one
- two characters appear, one referred to as he and one as she
- something is compared to something else, with 'like' or 'as ... as'
- no sentence is written twice

Write only the story itself: no title, heading, preamble or commentary."""
CHECK = CoherenceFilter(trim=False)
LIMIT = 600


def save(path, data):
    tmp = path.with_suffix('.part')
    tmp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False))
    tmp.replace(path)


def reasons(text, preview):
    issues = CHECK.check(text).reasons
    if preview:
        issues = [r for r in issues if r != 'dangling_end']
    if 'every one of these requirements' in text or 'middle-school reader' in text:
        issues.append('prompt copy')
    if len(text.split()) < (18 if preview else 60):
        issues.append('short')
    return issues


def eligible(s):
    w = s.strip().lower()
    return (bool(w) and '�' not in w and any(c.isalpha() for c in w)
            and not w.startswith(('**','#','title','sure','here','certainly','okay','of course','aim ')))


def select_previews(rows, tid):
    return [i for i,r in enumerate(rows) if r['ids'][0] == tid and not r['issues']][:4]


def run(folder):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    if torch.cuda.device_count()<2:
        raise RuntimeError('two Kaggle GPUs required')
    torch.set_num_threads(1)
    meta = folder/'forecast.json'
    if not meta.exists():
        rev = AutoConfig.from_pretrained(MODEL)._commit_hash
        assert rev and len(rev)==40
        save(meta,dict(model=MODEL,revision=rev,prompt=PROMPT,openings=OPENINGS,
                       transformers=transformers.__version__,pytorch=str(torch.__version__)))
    info=json.loads(meta.read_text())
    assert info['model']==MODEL and info['prompt']==PROMPT and info['openings']==list(OPENINGS)
    rev=info['revision']
    tok=AutoTokenizer.from_pretrained(MODEL,revision=rev)
    model=AutoModelForCausalLM.from_pretrained(MODEL, revision=rev, torch_dtype=torch.float16,
        device_map='balanced',max_memory={0:'12GiB',1:'12GiB'},use_safetensors=True).eval()
    assert all(p.is_cuda for p in model.parameters())
    print('GPU placement',set(model.hf_device_map.values()),'revision',rev,flush=True)
    device=model.get_input_embeddings().weight.device
    eos=model.generation_config.eos_token_id
    stops=set(eos if isinstance(eos,list) else [eos]) | {tok.eos_token_id}
    special=set(tok.all_special_ids)|stops
    chat=tok.apply_chat_template([dict(role='user',content=PROMPT)],tokenize=False,
                                 add_generation_prompt=True,enable_thinking=False)

    @torch.inference_mode()
    def generate(prefix, n, seed, force=None, preview=False):
        # Each row gets an independent Gumbel draw, except within a preview
        # replicate where the same draw is used across all eight candidates.
        started=time.monotonic()
        rng=torch.Generator(device=device).manual_seed(seed)
        xs=prefix.expand(n,-1).contiguous()
        if force is not None:
            xs=torch.cat((xs,torch.tensor(force,device=device)[:,None]),dim=1)
        remaining=(64 if preview else LIMIT)-int(force is not None)
        cache=None
        done=torch.zeros(n,dtype=torch.bool,device=device)
        sampled=[]
        for step in range(remaining):
            out=model(input_ids=xs, use_cache=True, past_key_values=cache, logits_to_keep=1)
            cache=out.past_key_values
            logits=out.logits[:,-1].to(device=device,dtype=torch.float32)
            assert torch.isfinite(logits).all()
            logits[:,len(tok):]=-torch.inf
            noise=torch.empty((4 if preview else n,logits.size(1)),device=device)
            noise.exponential_(generator=rng).log_()
            if preview:
                noise=noise.repeat(n//4,1)
            chosen=(logits-noise).argmax(-1)
            sampled.append(chosen)
            xs=chosen[:,None]
            for t in stops:
                done |= chosen==t
            if done.all():
                break
        rows=[]
        for i,ids in enumerate(torch.stack(sampled,1).tolist()):
            if force is not None:
                ids.insert(0,force[i])
            cut=next((j for j,t in enumerate(ids) if t in stops),len(ids))
            ids=ids[:cut]
            text=tok.decode(ids,skip_special_tokens=True).strip()
            if len(text.split())>300:
                text=' '.join(text.split()[:300])
            short=tok.decode(ids[:64],skip_special_tokens=True).strip()
            rows.append(dict(ids=ids,text=text,short=short,issues=reasons(text,preview),seed=seed,row=i))
        print('batch',seed,n,'rows',len(sampled),'steps',round(time.monotonic()-started,1),
              'seconds, flagged',sum(bool(r['issues']) for r in rows),flush=True)
        return rows

    for index,op in enumerate(OPENINGS):
        path=folder/f'prompt{index}.json'
        seed=4450000+100*index
        prefix=tok(chat+op+'\n\n',add_special_tokens=False,return_tensors='pt').input_ids.to(device)
        if path.exists():
            obj=json.loads(path.read_text())
            assert obj['prefix']==prefix.tolist()[0]
        else:
            with torch.inference_mode():
                scores=model(input_ids=prefix,logits_to_keep=1).logits[0,-1,:len(tok)].float()
                probs,ids=scores.softmax(-1).topk(51)
            top=[dict(id=t,p=p,s=tok.decode([t])) for t,p in zip(ids.tolist(),probs.tolist())]
            candidates=[c for c in top if c['id'] not in special and eligible(c['s'])][:8]
            assert len(candidates)==8
            obj=dict(opening=op,prefix=prefix.tolist()[0],top=top,candidates=candidates)
            save(path,obj)
        tokens=[c['id'] for c in obj['candidates']]
        forced=[t for t in tokens for _ in range(4)]
        print('Opening',index+1,'of',len(OPENINGS),[c['s'] for c in obj['candidates']],flush=True)
        if 'history' not in obj:
            obj['history']=generate(prefix,24,seed)
            save(path,obj)
        if sum(not r['issues'] for r in obj['history'])<20 and len(obj['history'])==24:
            obj['history']+=generate(prefix,24,seed+1)
            save(path,obj)
        if 'preview' not in obj:
            obj['preview']=generate(prefix,32,seed+2,forced,True)
            save(path,obj)
        if len(obj['preview'])==32 and any(len(select_previews(obj['preview'],t))<4 for t in tokens):
            obj['preview']+=generate(prefix,32,seed+3,forced,True)
            save(path,obj)
        if 'future' not in obj:
            obj['future']=generate(prefix,32,seed+4,forced)
            save(path,obj)
        assert sum(not r['issues'] for r in obj['history'])>=20
        assert all(r['ids'][0]==t for r,t in zip(obj['future'],forced))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
