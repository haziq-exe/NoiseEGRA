"""Kaggle only. Fit prompt edits, then score them on separate fixed texts."""
from pathlib import Path
import argparse
import json
import math
import time

import torch
from torch.nn import functional as F
from persistence_data import FIT,CAL,TEST,READS,NAMES,MODEL,REVISION,save

SOURCE=16
TARGET=23
SAMPLES=16
WIDTH=8
NORM=12.
RIDGE=.05
NEAR=list(range(4))
FAR=list(range(16,48))
POSITIONS=NEAR+FAR+[64,128]


def pool(t,n):
    return torch.stack([F.normalize(t[:,n+j-WIDTH:n+j].float().mean(1),dim=-1)
                        for j in READS],dim=1)


def inputs(data,split,dev):
    n=len(data['prefix'])
    return torch.tensor([data['prefix']+r for r in data[split]],device=dev),n


class Experiment:
    def __init__(self):
        from transformers import AutoModelForCausalLM
        self.model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,torch_dtype=torch.float16,
                     device_map='balanced',max_memory={0:'12GiB',1:'12GiB'},use_safetensors=True).eval()
        self.model.requires_grad_(False)
        assert all(p.is_cuda for p in self.model.parameters())
        self.dev=self.model.get_input_embeddings().weight.device
        self.base=self.model.model
        self.layer=self.base.layers[SOURCE]
        self.read=self.base.layers[TARGET]
        self.site=next(self.layer.parameters()).device
        self.head=self.model.lm_head
        self.end=self.head.weight.device
        self.width=self.model.config.hidden_size
        print('Generator loaded',self.site,self.end,self.width,flush=True)

    def run(self,x,n,d,positions,calibrate=False):
        # Only the final eight *prompt* locations are edited, even when
        # replaying a long passage. No direct displacement of later states.
        captured={}
        def write(module,inputs,result):
            t=result[0] if isinstance(result,tuple) else result
            h=t.clone()
            h[:,n-WIDTH:n]=t[:,n-WIDTH:n]+d[:,None,:].to(t)
            return (h,)+result[1:] if isinstance(result,tuple) else h
        def read(module,inputs,result):
            t=result[0] if isinstance(result,tuple) else result
            captured['middle']=pool(t,n)
        handles=[self.layer.register_forward_hook(write)]
        if not calibrate:
            handles.append(self.read.register_forward_hook(read))
        try:
            y=self.base(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
        finally:
            for h in handles:
                h.remove()
        idx=[n-1+j for j in positions]
        logits=self.head(y[:,idx].to(self.end))
        return logits,captured.get('middle'),None if calibrate else pool(y,n)

    def gradients(self,data,i):
        x,n=inputs(data,'fit',self.dev)
        # Fit all trajectories, but retain at most two backward graphs on
        # each device. The hidden probes must match across microbatches.
        for batch in (2,1):
            try:
                chunks=[self.micro(x[start:start+batch],n,i,start)
                        for start in range(0,len(x),batch)]
                return {k:torch.cat([r[k] for r in chunks],dim=1) for k in chunks[0]}
            except torch.cuda.OutOfMemoryError:
                if batch==1:
                    raise
                print('Retrying fit one story at a time',flush=True)
            torch.cuda.empty_cache()

    def micro(self,x,n,i,start):
        d=torch.zeros(len(x),self.width,device=self.site,requires_grad=True)
        logits,middle,_=self.run(x,n,d,NEAR+FAR)
        assert logits.requires_grad and middle.requires_grad
        prob=logits.detach().float().softmax(-1)
        gen=torch.Generator(device=prob.device).manual_seed(449000+10*i+start)
        draws=torch.multinomial(prob.flatten(0,1),SAMPLES,replacement=True,generator=gen)
        draws=draws.view(len(x),len(NEAR+FAR),SAMPLES)
        result={'near':[],'far':[],'hidden':[]}
        def derivative(t,v):
            # Account for half precision by scaling the output cotangent.
            g,=torch.autograd.grad(t,d,grad_outputs=(v*8).to(t),retain_graph=True)
            assert torch.isfinite(g).all() and g.norm()>0
            return (g/8).detach()
        rng=torch.Generator(device=middle.device).manual_seed(451000+(0 if getattr(self,'shared_probes',False) else i))
        for j in range(SAMPLES):
            # Sampled score vectors from the original Fisher construction.
            direction=-prob
            direction.scatter_add_(-1,draws[:,:,j,None],torch.ones_like(direction[:,:,:1]))
            for name,ix in [('near',NEAR),('far',list(range(len(NEAR),len(NEAR+FAR))))]:
                v=torch.zeros_like(direction)
                v[:,ix]=direction[:,ix]/math.sqrt(len(ix))
                result[name].append(derivative(logits,v))
            # A common random output projection across all six continuations
            # estimates both the squared norm and the cross-story inner product.
            r=torch.randint(0,2,middle.shape[1:],generator=rng,device=middle.device).float()*2-1
            result['hidden'].append(derivative(middle,r[None].expand_as(middle)/math.sqrt(len(READS))))
        if i==0:
            print('Completed trajectories through',start+len(x),'of',FIT,flush=True)
        return {k:torch.stack(rows) for k,rows in result.items()}

    @torch.inference_mode()
    def reference(self,x,n,cal=False):
        d=torch.zeros(len(x),self.width,device=self.site)
        l,m,f=self.run(x,n,d,NEAR if cal else POSITIONS,cal)
        return l.float().log_softmax(-1),m,f

    @torch.inference_mode()
    def kl(self,current,ref):
        # Average KL from modified predictions to clean, on identical tokens.
        lp=current.float().log_softmax(-1)
        return (lp.exp()*(lp-ref)).sum(-1).clamp_min(0)

    @torch.inference_mode()
    def calibrate(self,data,vec):
        x,n=inputs(data,'cal',self.dev)
        x=x[:,:n+3]
        lp,_,_=self.reference(x,n,True)
        v=vec.to(self.site)
        def cost(lengths):
            results=[]
            for sub in (lengths[:,None]*v).split(3):
                d=torch.stack([sub,-sub],1).reshape(-1,self.width).repeat_interleave(CAL,0)
                l,_,_=self.run(x.repeat(2*len(sub),1),n,d,NEAR,True)
                k=self.kl(l,lp.repeat(2*len(sub),1,1))
                results.append(k.reshape(len(sub),-1).mean(1))
            return torch.cat(results).to(self.site)
        size=torch.full((len(v),),NORM,device=self.site)
        initial=cost(size)
        target=initial[[0,4,8,9,10,11]].mean().clamp_min(1e-7)
        measured=initial
        best=initial
        radius=size
        for _ in range(3):
            size=(size*(target/measured.clamp_min(1e-8)).sqrt()).clamp(0.02,36.)
            measured=cost(size)
            take=(measured-target).abs()<(best-target).abs()
            best=torch.where(take,measured,best)
            radius=torch.where(take,size,radius)
        return initial.tolist(),best.tolist(),radius.tolist()

    @torch.inference_mode()
    def evaluate(self,data,vec):
        initial,calibrated,radii=self.calibrate(data,vec)
        x,n=inputs(data,'test',self.dev)
        lp,baseline,final=self.reference(x,n)
        assert len(x)==TEST
        rows=[]
        transfer=[]
        for j,v in enumerate(vec.to(self.site)):
            for label,length in [('fixed',NORM),('matched',radii[j])]:
                if length==NORM and label=='matched':
                    rows.append(dict(rows[-1],label=label))
                    continue
                responses=[]
                for sign in (1,-1):
                    d=(v*length*sign).expand(TEST,-1)
                    l,m,f=self.run(x,n,d,POSITIONS)
                    k=self.kl(l,lp)
                    responses.append((m,f,k))
                    del l
                (m,f,k),(mm,ff,kk)=responses
                if label=='fixed':
                    transfer.append(torch.stack([(m-mm).mean(0)/2,(f.to(m.device)-ff.to(m.device)).mean(0)/2]).cpu())
                out=dict(number=j,label=label,length=length,
                         calibration=(initial if label=='fixed' else calibrated)[j])
                kl=(k+kk)*.5
                out.update(early=kl[:,:4].mean().item(),far=kl[:,4:-2].mean().item(),
                           at64=kl[:,-2].mean().item(),at128=kl[:,-1].mean().item(),
                           max_early=max(k[:,:4].max().item(),kk[:,:4].max().item()))
                for name,plus,minus,base in [('middle',m,mm,baseline),('final',f,ff,final)]:
                    out[name]=measure(plus,minus,base)
                rows.append(out)
        return rows,torch.stack(transfer)


def measure(plus,minus,base):
    # Evaluate full, unprojected responses. Odd movement excludes changes
    # that are identical in both signs of the intervention.
    change=(plus-minus)/2
    m=change.size(0)
    mask=~torch.eye(m,device=change.device,dtype=torch.bool)
    def pair(z):
        return torch.einsum('itd,jtd->ijt',z,z)[mask].mean(0)
    size=change.square().sum(-1).mean(0)
    common=pair(change)
    return dict(energy=size.tolist(),agreement=common.tolist(),
                cosine=pair(F.normalize(change,dim=-1)).tolist(),
                positive=pair(plus-base).tolist(),negative=pair(minus-base).tolist(),
                both=((plus-base).square().sum(-1).mean(0)*.5+(minus-base).square().sum(-1).mean(0)*.5).tolist())


@torch.no_grad()
def solve(banks):
    # Same low-rank span, near metric and regularizer for all three objectives.
    # Keep independent prompts separate in the cross-story products.
    stacks={k:torch.stack([item[k] for item in banks]) for k in ('near','far','hidden')}
    raw=torch.cat([m.flatten(0,2) for m in stacks.values()])
    basis=torch.linalg.qr(raw.T.contiguous(),mode='reduced').Q
    near,far,hid=[(stacks[k]@basis).double() for k in ('near','far','hidden')]
    def covariance(g):
        w=g.flatten(0,2)
        return w.T@w/len(w)
    a=covariance(near)
    rho=RIDGE*torch.trace(a)/(len(banks)*SAMPLES*FIT)
    lower=torch.linalg.cholesky(a+rho*torch.eye(len(a),device=a.device,dtype=a.dtype))
    inv=torch.linalg.solve_triangular(lower,torch.eye(len(a),device=a.device,dtype=a.dtype),upper=False)
    power=covariance(hid)
    sums=hid.sum(2).flatten(0,1)
    repeat=(sums.T@sums/len(sums)-FIT*power)/(FIT*(FIT-1))
    answers=[]
    for target in (covariance(far),power,repeat):
        obj=inv@target@inv.T
        vals,vecs=torch.linalg.eigh((obj+obj.T)/2)
        answer=F.normalize(basis@(inv.T@vecs[:,-1]).float(),dim=0)
        assert torch.isfinite(answer).all() and answer.norm()>.999
        answers.append(answer)
    return torch.stack(answers)


def main(folder):
    assert torch.cuda.device_count()==2
    torch.set_num_threads(1)
    started=time.monotonic()
    file=json.loads((folder/'inputs.json').read_text())
    assert file['model']==MODEL and file['revision']==REVISION and len(file['data'])==10
    records=file['data']
    exp=Experiment()
    banks=[]
    for i,row in enumerate(records):
        t=time.monotonic()
        path=folder/f'gradients{i}.pt'
        if not path.exists():
            torch.save({k:v.cpu() for k,v in exp.gradients(row,i).items()},path)
        banks.append(torch.load(path,map_location=exp.site,weights_only=True))
        print('Gradients',i+1,'seconds',round(time.monotonic()-t,2),flush=True)
    torch.cuda.empty_cache()
    shared=[solve(banks[5:]),solve(banks[:5])]
    gen=torch.Generator(device=exp.site).manual_seed(449100)
    fixed=F.normalize(torch.randn(3,exp.width,device=exp.site,generator=gen),dim=-1)
    print('Both transfers fitted',round(time.monotonic()-started,1),flush=True)
    for i,row in enumerate(records):
        t=time.monotonic()
        path=folder/f'held{i}.json'
        if path.exists():
            continue
        local=F.normalize(torch.randn(3,exp.width,device=exp.site,
                         generator=torch.Generator(device=exp.site).manual_seed(i+452000)),dim=-1)
        vec=torch.cat([local[:1],solve([banks[i]]),fixed[:1],shared[i//5],local[1:],fixed[1:]])
        torch.save(vec.cpu(),folder/f'directions{i}.pt')
        rows,movements=exp.evaluate(row,vec)
        torch.save(movements,folder/f'mean_shifts{i}.pt')
        assert len(rows)==24
        save(path,dict(i=i,names=NAMES,rows=rows,angles=(vec@vec.T).tolist()))
        print('Held out',i+1,'seconds',round(time.monotonic()-t,2),'total',round(time.monotonic()-started,2),flush=True)
    # A shared direction could cause the exact same drift for every story.
    # Measure between-prompt alignment over the five prompts that use the
    # same vector. Every stored vector here is a mean over ten unseen stories.
    shifts=torch.stack([torch.load(folder/f'mean_shifts{i}.pt',weights_only=True,map_location=exp.site)
                        for i in range(10)]).reshape(2,5,12,2,len(READS),-1)
    def cross(z):
        a=torch.einsum('bplthd,bqlthd->bpqlth',z,z)
        return a[:,~torch.eye(5,device=a.device,dtype=torch.bool)].mean(1).tolist()
    save(folder/'prompt_drift.json',dict(dot=cross(shifts),cosine=cross(F.normalize(shifts,dim=-1))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args().out)
