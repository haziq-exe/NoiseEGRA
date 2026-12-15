"""A paired causal check. Only the earlier stories provide directions."""
from statistics import mean

ARMS = ['clean','early','late','both','shuffle_early','shuffle_both','reverse_early','reverse_both']
PULSES = (0,32,64)


def coefficient(arm,at):
    if arm=='clean' or (at==0 and arm=='late') or (at>0 and arm.endswith('early')):
        return 0
    return -1 if arm.startswith('reverse') else 1


def hidden_trial(model,tok,dev,stops,prompt,history,suffixes,vectors,seed,record,folder,index):
    import torch
    from narrative_novelty import leave_one_out
    from forecast_generation import save,LIMIT
    import time
    started=time.monotonic()
    layer=16
    block=model.model.layers[layer]
    n=4
    size=n*len(ARMS)
    # Train the sign on the second ten historical stories only. All evaluation
    # references come from the first ten. No current story enters the direction.
    scores=leave_one_out(vectors(suffixes[10:]))
    order=scores.argsort()
    g=torch.Generator(device=dev).manual_seed(seed)
    shuffle=torch.randperm(10,generator=g,device=dev)
    captured={}
    def read(module,inputs,result):
        h=result[0] if isinstance(result,tuple) else result
        for at in PULSES:
            end=len(prompt)+(at or 8)
            captured[at]=h[:,end-8:end].float().mean(1).to(dev)
    handle=block.register_forward_hook(read)
    try:
        inputs=torch.tensor([prompt+r['ids'][:64] for r in history[10:]],device=dev)
        model(input_ids=inputs,use_cache=False,logits_to_keep=1)
    finally:
        handle.remove()
    scale={}
    offsets={}
    for at,h in captured.items():
        radius=(h-h.mean(0)).norm(dim=1).mean()
        def displacement(ix):
            delta=h[ix[-3:]].mean(0)-h[ix[:3]].mean(0)
            return .6*radius*delta/delta.norm().clamp_min(1e-8)
        directed=displacement(order.to(dev))
        random=displacement(shuffle)
        scale[at]=dict(radius=radius.item(),norm=directed.norm().item(),
                       cosine=torch.nn.functional.cosine_similarity(directed,random,dim=0).item())
        offsets[at]=torch.stack([coefficient(a,at)*(random if a.startswith('shuffle') else directed)
                                 for a in ARMS]).repeat_interleave(n,dim=0)
    def edit(module,inputs,result):
        h=result[0] if isinstance(result,tuple) else result
        h=h.clone()
        for at in PULSES:
            end=len(prompt)+at
            if h.shape[1]>=end:
                h[:,end-8:end]+=offsets[at][:,None,:].to(h)
        return (h,)+result[1:] if isinstance(result,tuple) else h

    def pforward(x):
        return model(input_ids=x,use_cache=False,logits_to_keep=1).logits[:,-1,:len(tok)].float().to(dev)
    rng=torch.Generator(device=dev).manual_seed(seed+1)
    base=torch.tensor([prompt]*size,device=dev)
    generated=[]
    done=torch.zeros(size,dtype=torch.bool,device=dev)
    js={}
    # Rebuild the cache at each later decision, modifying only positions
    # already read. The first token comes from the unmodified distribution.
    for j in range(LIMIT):
        if j in PULSES:
            if j:
                x=torch.cat([base,torch.stack(generated,1)],dim=1)
            else:
                x=base
            clean=pforward(x)
            handle=block.register_forward_hook(edit)
            try:
                result=model(input_ids=x,use_cache=True,logits_to_keep=1)
            finally:
                handle.remove()
        else:
            result=model(input_ids=generated[-1][:,None],past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=result.past_key_values
        logits=result.logits[:,-1,:len(tok)].float().to(dev)
        assert torch.isfinite(logits).all()
        if j in PULSES:
            a,b=logits.log_softmax(-1),clean.log_softmax(-1)
            js[j]=((a-b)*a.exp()).sum(-1).view(-1,n).mean(-1).tolist()
            if j==0:
                logits=clean[:n].repeat(len(ARMS),1)
        z=torch.empty((n,len(tok)),device=dev).exponential_(generator=rng).log_()
        chosen=(logits-z.repeat(len(ARMS),1)).argmax(-1)
        generated.append(chosen)
        for t in stops:
            done|=chosen==t
        if done.all():
            break
    stories=[]
    for ids in torch.stack(generated,1).tolist():
        end=next((j for j,t in enumerate(ids) if t in stops),len(ids))
        ids=ids[:end]
        r=record([],ids,False)
        r['after64']=tok.decode(ids[64:],skip_special_tokens=True).strip()
        stories.append(r)
    assert all(s['ids'][:1]==stories[i%n]['ids'][:1] for i,s in enumerate(stories))
    save(folder/f'hidden{index}.json',dict(seed=seed,arms=ARMS,layer=layer,scale=scale,
         labels=scores.tolist(),order=order.tolist(),shuffle=shuffle.tolist(),stories=stories,
         kl=js,seconds=time.monotonic()-started))
    print('Hidden trial',index,'seconds',round(time.monotonic()-started,1),flush=True)
