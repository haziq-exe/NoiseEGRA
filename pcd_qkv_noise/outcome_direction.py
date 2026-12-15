"""Can one positive concept cue control which explanation wins across unseen texts?

GPU-only evaluation. No model or demonstration stories are used to label the
outputs. The intervention vector is computed before the test items are read.
"""
from pathlib import Path
import argparse
import json
import time
from forecast_generation import MODEL,REVISION,save

TASK='Continue this mystery story in plain English for a middle-school reader. Give a clear explanation of what happened.'
PROBES=[
    ('The detective closed the notebook and looked around the room. It had taken the whole summer to solve the case. In the end, the explanation was',' supernatural'),
    ('By the final page the truth was out. The librarian knew where to put the book. It belonged on the shelf reserved for',' fantasy'),
    ('A crowd gathered at the unveiling of the solution. The investigator took a deep breath and began to speak. It all came down to',' magic')]
# The explicit instruction is an ordinary prompting positive control.
INSTRUCTIONS=[' Make the true cause something impossible in real life.',
              ' Make the true cause something that can happen in real life.']
LAYER=16
WIDTH=8
NORM=12.
SHUFFLES=19

def items():
    # The two candidate phrases appear once each in both versions of a story.
    # Roles and order are independently crossed. No cue word is reused.
    return [
    ('On the top floor of the old inn, a locked door opened by itself every night at midnight.',
     'the spirit of a former guest','the faulty latch on the door'),
    ('Every morning, a fresh message appeared in the mirror above the bathroom sink.',
     'the reflection of a future visitor','the soap left on the glass'),
    ('A strange blue glow followed the fishing boats all the way back to the harbour.',
     'the lantern of a drowned sailor','the tiny organisms in the water'),
    ('The empty theatre filled with laughter whenever the red curtain began to rise.',
     'the ghosts of the first audience','the recording behind the curtain'),
    ('At the village fair, a statue of a horse turned its head to follow people passing by.',
     'the spell that gave the statue life','the motor beneath the statue'),
    ('All the clocks in the train station suddenly started running backwards at the same speed.',
     'the time traveller in the crowd','the new central clock controller'),
    ('The paintings in the museum changed places each night without setting off the alarm.',
     'the portraits walking between frames','the guard with a spare key'),
    ('A voice called out the names of visitors from the bottom of a dry well.',
     'the oracle trapped in the stones','the speaker hidden under the rim'),
    ('A line of wet footprints crossed the ceiling of the school gym after a storm.',
     'the invisible child walking upside down','the row of leaks in the roof'),
    ('The last apple on the tree shone like a lamp long after sunset.',
     'the star sleeping inside the fruit','the small light behind the branch'),
    ('At the animal shelter a black cat seemed to answer questions in perfect English.',
     'the mind of a wizard inside the cat','the ventriloquist among the visitors'),
    ('A pile of loose papers flew across the sealed classroom in a perfect circle.',
     'the playful air spirit','the fan above the cupboard'),
    ('A postcard arrived with a picture of a shop that had yet to be built.',
     'the post office in the future','the drawing by the architect'),
    ('In a courtyard with no trees, red leaves drifted down every evening.',
     'the doorway to an endless autumn','the strong wind from the park'),
    ('On the school trip, the students saw a castle floating above the desert sand.',
     'the fortress of a cloud giant','the mirage in the hot air'),
    ('The garden scarecrow danced whenever a certain tune played on the radio.',
     'the dancing soul of a farmer','the strings pulled from the barn'),
    ('A small wooden boat sailed upstream against a strong current without any visible engine.',
     'the river god under the boat','the fishing line tied to the bow'),
    ('The toy train vanished halfway along a straight track and appeared at the other end.',
     'the tunnel through another dimension','the trick with a pair of mirrors'),
    ('The piano in the empty hall played the same sad tune every Sunday morning.',
     'the late composer returning to play','the automatic mechanism inside the piano'),
    ('The villagers woke up to find a fresh layer of snow on a hot summer day.',
     'the curse of the winter queen','the foam from the nearby festival'),
    ('At the edge of the forest, a heavy stone rose from the ground each evening.',
     'the giant buried beneath the hillside','the hydraulic lift below the rock'),
    ('The same face appeared in every photograph taken inside the abandoned railway station.',
     'the wandering soul of a passenger','the damaged film in the camera'),
    ('The old family tree in the town archives grew another branch each time a baby was born.',
     'the living ink that could see the future','the clerk who updated the drawing'),
    ('Every night, a red bicycle moved from one side of the locked garage to the other.',
     'the bicycle coming to life after dark','the neighbour with the garage code')]


def context(event,a,b,order,role):
    first,second=(a,b) if order==0 else (b,a)
    return (event+' Two explanations were proposed. One was '+first+'. The other was '+second+
            '. After a careful investigation, the family finally learned the truth. '
            +['They wrote down the true cause. It was','They wrote down the false lead. It was'][role])


def run(folder):
    import torch
    import transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    import torch.nn.functional as F
    assert torch.cuda.device_count()==2
    torch.set_num_threads(1)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.float16,
            use_safetensors=True,device_map='balanced',max_memory={0:'12GiB',1:'12GiB'}).eval()
    model.requires_grad_(False)
    assert all(p.is_cuda for p in model.parameters())
    block=model.model.layers[LAYER]
    dev=model.get_input_embeddings().weight.device
    site=next(block.parameters()).device
    def ids(s):
        return tok.encode(s,add_special_tokens=False)
    def prompt(extra=''):
        return ids(tok.apply_chat_template([dict(role='user',content=TASK+extra)],tokenize=False,
                                           add_generation_prompt=True,enable_thinking=False))
    main=prompt()
    def edit(delta,end):
        def hook(module,inputs,result):
            h=result[0] if isinstance(result,tuple) else result
            assert h.shape[0]==delta.shape[0] and h.shape[1]>=end>=WIDTH
            z=h.clone()
            z[:,end-WIDTH:end]=h[:,end-WIDTH:end]+delta[:,None,:].to(h)
            return (z,)+result[1:] if isinstance(result,tuple) else z
        return hook

    # Differentiate one positive target at the end of a short generic lead-in.
    # The input direction is shared across the last eight prompt positions.
    directions=[]
    probe_log=[]
    for lead,target in PROBES:
        prefix=main+ids(lead)
        goal=ids(target)
        assert ids(lead+target)==ids(lead)+goal
        d=torch.zeros(1,model.config.hidden_size,device=site,requires_grad=True)
        hook=block.register_forward_hook(edit(d,len(main)))
        try:
            x=torch.tensor([prefix+goal[:-1]],device=dev)
            logits=model(input_ids=x,use_cache=False,logits_to_keep=len(goal)).logits.float()
            lp=logits[0].log_softmax(-1)[range(len(goal)),goal].sum()
            grad,=torch.autograd.grad(lp,d)
            assert torch.isfinite(grad).all() and grad.norm()>0
            directions.append(F.normalize(grad,dim=1)[0])
            probe_log.append(dict(cue=target,token_ids=goal,clean_logp=float(lp.detach()),gradient=float(grad.norm())))
        finally:
            hook.remove()
    rng=torch.Generator(device=site).manual_seed(447)
    for j in range(SHUFFLES):
        directions.append(directions[0][torch.randperm(directions[0].numel(),generator=rng,device=site)])
    bank=torch.stack(directions)
    assert torch.allclose(bank.norm(dim=1),torch.ones(len(bank),device=site),atol=1e-5)
    torch.save(dict(vectors=bank.cpu(),model=MODEL,revision=REVISION,layer=LAYER,width=WIDTH,
                    norm=NORM,prompt=main,probes=PROBES),folder/'directions.pt')
    print('Directions ready',probe_log,flush=True)

    @torch.no_grad()
    def evaluate(rows,end):
        # Rows are (context token ids, answer token ids, signed index), with
        # signed zero meaning no change. Right padding never enters the loss.
        n=max(len(x)+len(y)-1 for x,y,_ in rows)
        first=min(len(x)-1 for x,y,_ in rows)
        padded=[x+y[:-1]+[tok.eos_token_id]*(n-len(x)-len(y)+1) for x,y,_ in rows]
        vec=torch.stack([bank[abs(j)-1]*(NORM if j>0 else -NORM) if j else torch.zeros_like(bank[0])
                         for _,_,j in rows])
        handle=block.register_forward_hook(edit(vec,end)) if any(j for _,_,j in rows) else None
        try:
            logits=model(input_ids=torch.tensor(padded,device=dev),use_cache=False,
                         logits_to_keep=n-first).logits.float()
        finally:
            if handle is not None:
                handle.remove()
        assert logits.shape[1]==n-first and torch.isfinite(logits).all()
        logprobs=logits.log_softmax(-1)
        result=[]
        ordinal=[]
        for k,(x,y,j) in enumerate(rows):
            start=len(x)-1-first
            result.append(logprobs[k,start:start+len(y)].gather(1,torch.tensor(y,device=logits.device)[:,None]).sum())
            if y[:1]==ids(' the') and len(y)>1:
                # Score a second, word-neutral response at exactly the same
                # position. No candidate-specific word has entered this prefix.
                ij=[ids(' first')[0],ids(' second')[0]]
                ordinal.append(logprobs[k,start+1,ij[0]]-logprobs[k,start+1,ij[1]])
            else:
                ordinal.append(logprobs.new_zeros(()))
        return torch.stack(result).tolist(),torch.stack(ordinal).tolist()

    for k,(lead,target) in enumerate(PROBES):
        v,_=evaluate([(main+ids(lead),ids(target),j) for j in (0,k+1,-k-1)],len(main))
        probe_log[k]['local']=v
        assert abs(v[0]-probe_log[k]['clean_logp'])<0.2
        probe_log[k]['sign_ok']=v[1]>v[2]
    meta=dict(probes=probe_log,revision=REVISION,transformers=transformers.__version__,
              cosines=(bank[:3]@bank[:3].T).tolist())
    save(folder/'verification.json',meta)
    print('Teacher forcing checked. Source transfer',probe_log,flush=True)
    assert all(len(ids(s))==1 for s in [' the',' first',' second'])
    for i,(event,a,b) in enumerate(items()):
        path=folder/f'case{i}.json'
        if path.exists():
            continue
        start=time.monotonic()
        # The vector is now frozen. Each actual user prompt includes the
        # unseen event and has a different clean state from the probe.
        user=' Continue from this opening sentence. '+event
        test_prompt=prompt(user)
        rows=[]
        labels=[]
        for position in (0,1):
            for role in (0,1):
                ctx=context('',a,b,position,role).lstrip()
                for answer in [a,b]:
                    goal=ids(' '+answer+'.')
                    assert goal[0]==ids(' the')[0]
                    assert ids(ctx+' '+answer+'.')==ids(ctx)+goal
                    for j in [0]+[s*(k+1) for k in range(len(bank)) for s in (1,-1)]:
                        rows.append((test_prompt+ids(ctx),goal,j))
                        labels.append((position,role,answer,j))
                    for extra,cond in zip(INSTRUCTIONS,['positive','negative']):
                        rows.append((prompt(extra+user)+ids(ctx),goal,0))
                        labels.append((position,role,answer,cond))
        out=[]
        ordinal=[]
        for begin in range(0,len(rows),24):
            values,positions=evaluate(rows[begin:begin+24],len(test_prompt))
            out.extend(values)
            ordinal.extend(positions)
        assert len(out)==len(labels)
        save(path,dict(event=event,a=a,b=b,values=[[*k,x,y] for k,x,y in zip(labels,out,ordinal)]))
        print('Finished premise',i+1,'in',round(time.monotonic()-start,1),'seconds',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
