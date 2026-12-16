"""Statistics for balanced repeated directions. All large tensors stay on Kaggle."""
from repeat_directions import DIRECTIONS as D, REPEATS as R, OPENINGS, STRENGTHS
from story_overlap import content


def get_masks(d=D,r=R):
    # Exclude pairs in the same replicate even across different directions.
    pairs=[(a*r+i,b*r+j) for a in range(d) for b in range(d)
           for i in range(r) for j in range(r) if i!=j]
    return ([p for p in pairs if p[0]//r==p[1]//r],
            [p for p in pairs if p[0]//r!=p[1]//r])


def counts(scores):
    first=scores[:len(scores)//2]
    best=max(range(len(scores[0])),key=lambda d:sum(v[d] for v in first))
    return dict(winner=best,discovery=[v[best] for v in first],
                confirmation=[v[best] for v in scores[len(first):]])


def rates(same,other):
    return dict(same=same.tolist(),other=other.tolist(),gap=(same-other).tolist())


def compute(embeddings,rows,rank,D=D,R=R,conditions=len(STRENGTHS)):
    import torch
    device=f'cuda:{rank}'
    p=len(rows)
    assert p==len(OPENINGS)==10 and all(len(a)==conditions*D*R for a in rows)
    # Each direction gets distinct sampling streams. Clean and edited samples
    # only share randomness across strengths, never within a strength.
    for group in rows:
        streams=[(r['stream'],r['row']) for r in group]
        assert len(set(streams[:D*R]))==D*R and streams==streams[:D*R]*conditions
    a,b=get_masks(D,R)
    same,other=[torch.tensor(t,device=device).T for t in [a,b]]
    def reduce(sim,mask):
        return sim[:,mask[0],mask[1]].mean(dim=1)
    def gap(sim):
        return reduce(sim,same)-reduce(sim,other)
    def repeat_scores(sim):
        # Score each direction against the remaining directions after
        # subtracting prompt-level common components (independent replicates).
        y=sim.view(p,D,R,D,R).transpose(2,3)
        cross=(~torch.eye(R,dtype=torch.bool,device=device))
        z=y[:,:,:,cross].mean(-1)
        h=torch.eye(D,device=device)-(1./D)
        centered=h@z@h
        return centered.diagonal(dim1=-2,dim2=-1)*(D/(D-1))**2
    def retrieval(sim):
        y=sim.view(p,D,R,D,R)
        # Pair each test story only with the other five replicates.
        prototypes=(y*(1-torch.eye(R,device=device))[None,None,:,None,:]).sum(-1)/(R-1)
        # Center the queries across all test stories in the same replicate.
        scores=prototypes-prototypes.mean(dim=1,keepdim=True)
        winner=scores.argmax(-1)
        return (winner==torch.arange(D,device=device)[None,:,None]).float().mean((1,2)).tolist()
    def randomized(sims):
        # Shared permutations keep all dose pairs paired. Independently
        # relabel directions for each prompt and replicate. All off-replicate
        # comparisons are fixed, so the other-direction mean follows by subtraction.
        base=torch.stack([gap(s).mean() for s in sims])
        z=torch.stack(sims,0).permute(1,2,3,0).contiguous()
        total=(z[:,same[0],same[1]].mean((0,1))+(D-1)*z[:,other[0],other[1]].mean((0,1)))/D
        null=[]
        rng=torch.Generator(device=device).manual_seed(448724)
        prompt=torch.arange(p,device=device)[None,:,None]
        for _ in range(40):
            labels=torch.rand(250,p,R,D,generator=rng,device=device).argsort(-1)
            lookup=(labels.transpose(2,3)*R+torch.arange(R,device=device)).flatten(2)
            matched=z[prompt,lookup[:,:,same[0]],lookup[:,:,same[1]]].mean((1,2))
            null.append((matched-total)*D/(D-1))
        null=torch.cat(null)
        def test(samples,observed):
            return dict(one_sided=((samples>=observed).sum(0).float().add(1)/10001).tolist(),
                        null_sd=samples.std(0).tolist())
        return dict(raw=test(null,base),paired=test(null[:,1:]-null[:,:1],base[1:]-base[0]),
                    vs_random=test(null[:,2:]-null[:,1:2],base[2:]-base[1]))
    def result(sim,x,valid):
        q=rates(reduce(sim,same),reduce(sim,other))
        q['by_direction']=repeat_scores(sim).tolist()
        q['heldout']=counts(q['by_direction'])
        q['retrieval']=retrieval(sim)
        off=~torch.eye(D*R,device=device,dtype=torch.bool)
        q['all_pairs']=sim[:,off].mean(1).tolist()
        good=valid[:,:,None]&valid[:,None,:]&off
        q['valid_pairs']=((sim*good).sum((1,2))/good.sum((1,2)).clamp_min(1)).tolist()
        if conditions==5:
            # Same principal axis, opposite signs. Exclude equal replicate indices.
            axis=torch.arange(D*R,device=device)//R
            rep=torch.arange(D*R,device=device)%R
            reverse=(axis[:,None]-axis[None,:]).abs()==D//2
            q['opposite']=sim[:,reverse & (rep[:,None]!=rep[None,:])].mean(1).tolist()
        # Compare prompts using independent story seeds. Compare the same
        # vector across two prompts with the average of the other vectors.
        centroid=x.view(p,D,R,-1).mean(2)
        centered=centroid-centroid.mean(1,keepdim=True)
        c=torch.einsum('pdk,qdk->pq',centered,centered)/(D-1)
        if view!='words':
            q['transfer']=((c.sum(1)-c.diagonal())/(p-1)).tolist()
        def valid_mean(mask):
            use=valid[:,mask[0]] & valid[:,mask[1]]
            return ((sim[:,mask[0],mask[1]]*use).sum(1)/use.sum(1).clamp_min(1)).tolist(),use.sum(1).tolist()
        q['usable_same'],q['n_same']=valid_mean(same)
        q['usable_other'],q['n_other']=valid_mean(other)
        return q
    # Sanity check using toy vectors with the label recoverable exactly.
    toy=torch.eye(D,device=device).repeat_interleave(R,0)
    check=(toy@toy.T)[None].expand(p,-1,-1)
    assert torch.allclose(gap(check),torch.ones(p,device=device))
    assert retrieval(check)==[1.0]*p
    assert (repeat_scores(check)>0).all()
    report={}
    valid=torch.tensor([[not r['issues'] and len(r['text'].split())>=64 for r in group] for group in rows],
                       device=device).view(p,conditions,D*R).all(1)
    for view in ['ending','whole','late','opening','words']:
        if view=='words':
            if rank:
                continue
            lex=[content(' '.join(r['text'].split()[-64:])) for group in rows for r in group]
            vocab={word:i for i,word in enumerate(sorted(set().union(*lex)))}
            x=torch.zeros(len(lex),len(vocab),device=device)
            pair=[(i,vocab[w]) for i,s in enumerate(lex) for w in s]
            ii,jj=torch.tensor(pair,device=device).T
            x[ii,jj]=1.
        else:
            x=embeddings[view].to(device)
        vectors=x.view(p,conditions,D*R,-1).unbind(1)
        sims=[]
        out=[]
        for vec in vectors:
            sim=vec@vec.transpose(1,2)
            if view=='words':
                length=vec.sum(-1)
                sim=sim/(length[:,:,None]+length[:,None,:]-sim).clamp_min(1.)
            sims.append(sim)
            out.append(result(sim,vec,valid))
        group=dict(doses=out)
        if view=='ending':
            group['permutation']=randomized(sims)
        report[view]=group
    return report
