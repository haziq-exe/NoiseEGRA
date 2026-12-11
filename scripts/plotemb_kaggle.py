"""Train and test a plot-similarity encoder for short stories (runs on Kaggle, ~1-2 h).

Steps, each resumable from files in --out:
  1. rewrite: an open model (Qwen3-4B) writes, for every anchor story,
       pos_new   the same plot in new words and new names,
       pos_open  the same first sentence and the same plot, the rest reworded,
       neg_open  the same first sentence, then a different problem, events and ending.
     Both GPUs run one copy each, on half the anchors.
  2. train: a small encoder (bge-base) learns, with a contrastive loss, to put a story near
     its same-plot rewrites and away from the same-opening, different-plot story and
     from the other stories in the batch.
  3. test, for the trained encoder and two untrained ones:
       held-out triplets from models never trained on (Qwen3-8B, Granite-4.2-8B, Qwen3-4B),
       agreement with 5,250 story pairs already judged with the four plot questions,
       method-level ranking (mean similarity per method vs the judged mean),
       hand-made same-plot rewrites.
"""
import argparse,json,os,random,re,subprocess,sys,time
from pathlib import Path
ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True); ap.add_argument('--rewriter',default='Qwen/Qwen3-4B')
ap.add_argument('--base',default='BAAI/bge-base-en-v1.5'); ap.add_argument('--shard',type=int,default=-1); ap.add_argument('--epochs',type=int,default=2)
ap.add_argument('--batch',type=int,default=24); ap.add_argument('--limit',type=int,default=0)
a=ap.parse_args(); OUT=Path(a.out); D=OUT/'plotemb'
PROMPTS={
 'pos_new':"Here is a short story for middle-school readers.\n\n{story}\n\nRetell exactly the same story: the same kind of place, the same activity, the same central problem and the same ending. Change all the wording, the sentence structure and every character name, and open with a different first sentence. Keep it about the same length, in the present tense. Write only the new story.",
 'pos_open':"Here is a short story for middle-school readers.\n\n{story}\n\nRewrite it so that the first sentence stays word for word the same, and everything after it tells exactly the same events, problem and ending, but in completely new wording. Keep it about the same length. Write only the story.",
 'neg_open':"Here is the first sentence of a short story for middle-school readers:\n\n{first}\n\nWrite a different story that begins with exactly this sentence, word for word, with the same characters, but then has a completely different central problem, different events and a different ending from this one:\n\n{story}\n\nAbout {n} words, present tense, with some dialogue. Write only the story.",
}
def first_sentence(s): return re.split(r'(?<=[.!?])\s+',s.strip())[0]
def clean(t):
    t=re.sub(r'<think>.*?</think>','',t,flags=re.S).strip()
    lines=[l for l in t.split('\n') if not re.match(r'^\s*(#|\*\*|Title|Here is|Here\'s|Sure|Certainly)',l)]
    return '\n'.join(lines).strip()

def rewrite_shard(k):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    A=json.load(open(D/'anchors.json'))[k::2]
    if a.limit: A=A[:a.limit]
    f=D/f'rewrites_{k}.jsonl'; done={json.loads(l)['id'] for l in open(f)} if f.exists() else set()
    tok=AutoTokenizer.from_pretrained(a.rewriter); tok.padding_side='left'
    mdl=AutoModelForCausalLM.from_pretrained(a.rewriter,torch_dtype=torch.float16).to(f'cuda:{k}').eval()
    jobs=[(x,kind) for x in A for kind in PROMPTS if f"{x['id']}|{kind}" not in done]
    print(f'shard {k}: {len(jobs)} rewrites to do',flush=True); t0=time.time()
    with open(f,'a') as h:
        for b in range(0,len(jobs),a.batch):
            J=jobs[b:b+a.batch]
            msgs=[[{'role':'user','content':PROMPTS[kind].format(story=x['story'],first=first_sentence(x['story']),n=len(x['story'].split()))}] for x,kind in J]
            txt=[tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,enable_thinking=False) for m in msgs]
            def gen(tx):
                # halve the batch on out-of-memory rather than lose the shard
                enc=tok(tx,return_tensors='pt',padding=True).to(mdl.device)
                try:
                    with torch.no_grad(): g=mdl.generate(**enc,max_new_tokens=420,do_sample=True,temperature=0.7,top_p=0.9,pad_token_id=tok.eos_token_id)
                    return tok.batch_decode(g[:,enc['input_ids'].shape[1]:],skip_special_tokens=True)
                except torch.OutOfMemoryError:
                    del enc; torch.cuda.empty_cache()
                    if len(tx)==1: raise
                    h_=len(tx)//2; return gen(tx[:h_])+gen(tx[h_:])
            outs=gen(txt)
            for (x,kind),o in zip(J,outs): h.write(json.dumps(dict(id=f"{x['id']}|{kind}",text=clean(o)))+'\n')
            h.flush(); print(f'shard {k}: {b+len(J)}/{len(jobs)}  {time.time()-t0:.0f}s',flush=True)

if a.shard>=0: rewrite_shard(a.shard); sys.exit()

# ---- 1. rewrites on both GPUs ------------------------------------------------
t0=time.time()
P=[subprocess.Popen([sys.executable,__file__,'--out',a.out,'--shard',str(k),'--rewriter',a.rewriter,'--batch',str(a.batch)]+(['--limit',str(a.limit)] if a.limit else [])) for k in (0,1)]
for p in P: p.wait()
print(f'rewrites done in {time.time()-t0:.0f}s',flush=True)
A={x['id']:x for x in json.load(open(D/'anchors.json'))}; RW={}
for k in (0,1):
    for l in open(D/f'rewrites_{k}.jsonl'):
        r=json.loads(l); i,kind=r['id'].split('|'); RW.setdefault(i,{})[kind]=r['text']
def good(x,r):
    f=first_sentence(x['story']); n=len(x['story'].split())
    if not all(k in r for k in PROMPTS): return False
    if any(not (0.5*n<=len(r[k].split())<=1.8*n) for k in PROMPTS): return False
    return r['neg_open'].startswith(f[:40]) and r['pos_open'].startswith(f[:40]) and not r['pos_new'].startswith(f[:40])
T={'train':[],'test':[]}
for i,r in RW.items():
    x=A[i]
    if good(x,r): T[x['split']].append(dict(id=i,model=x['model'],anchor=x['story'],**r))
print('usable triplets',{k:len(v) for k,v in T.items()},'of',len(RW),flush=True)
json.dump(T,open(OUT/'triplets.json','w'))

# ---- 2. train ---------------------------------------------------------------
os.environ['CUDA_VISIBLE_DEVICES']='0'  # one GPU: DataParallel ran out of memory on GPU 0
import numpy as np, torch
try: import sentence_transformers
except ImportError: subprocess.run([sys.executable,'-m','pip','install','-q','sentence-transformers'],check=True)
from sentence_transformers import SentenceTransformer,InputExample,losses
from torch.utils.data import DataLoader
rng=random.Random(0); tr=T['train'][:]; rng.shuffle(tr); dev=tr[:150]; tr=tr[150:]
ex=[]
for t in tr:
    ex+=[InputExample(texts=[t['anchor'],t['pos_new'],t['neg_open']]),InputExample(texts=[t['pos_open'],t['pos_new'],t['neg_open']]),InputExample(texts=[t['anchor'],t['pos_open'],t['neg_open']])]
model=SentenceTransformer(a.base,device='cuda:0'); model.max_seq_length=384
# GradCache version of the same loss: 64 stories per batch as negatives, encoded 16 at a time
dl=DataLoader(ex,shuffle=True,batch_size=64); loss=losses.CachedMultipleNegativesRankingLoss(model,scale=20.0,mini_batch_size=16)
t0=time.time(); model.fit(train_objectives=[(dl,loss)],epochs=a.epochs,warmup_steps=int(0.1*len(dl)*a.epochs),use_amp=True,show_progress_bar=False)
print(f'trained on {len(ex)} triplets in {time.time()-t0:.0f}s',flush=True)
model.save(str(OUT/'plot-encoder'))

# ---- 3. test ----------------------------------------------------------------
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
real=json.load(open(D/'real_pairs.json')); ctrl=json.load(open(D/'controls.json'))
def triplet_acc(enc,L):
    A_=enc(L,'anchor'); P_=enc(L,'pos_new'); Po=enc(L,'pos_open'); N_=enc(L,'neg_open')
    c=lambda X,Y:(X*Y).sum(1)
    rnd=np.roll(P_,1,axis=0)
    return dict(new_vs_neg=float((c(A_,P_)>c(A_,N_)).mean()),open_vs_neg=float((c(A_,Po)>c(A_,N_)).mean()),new_vs_random=float((c(A_,P_)>c(A_,rnd)).mean()),n=len(L))
res={}
for name,mid in [('trained',str(OUT/'plot-encoder')),('bge-base, untrained',a.base),('MiniLM (baseline in the Sui Generis paper)','sentence-transformers/all-MiniLM-L6-v2')]:
    m=SentenceTransformer(mid,device='cuda:0'); m.max_seq_length=384
    E=lambda texts:m.encode(texts,batch_size=64,normalize_embeddings=True,convert_to_numpy=True)
    enc=lambda L,key:E([t[key] for t in L])
    r=dict(test_triplets=triplet_acc(enc,T['test']),dev_triplets=triplet_acc(enc,dev))
    ea=E([x['a'] for x in real]); eb=E([x['b'] for x in real]); cos=(ea*eb).sum(1); sh=np.array([x['shared'] for x in real])
    def agree(mask):
        c,s=cos[mask],sh[mask]; o={'pairs':int(mask.sum()),'spearman':float(spearmanr(c,s)[0])}
        for t in (1,2):
            y=s>=t
            if 0<y.sum()<len(y): o[f'auroc_shared>={t}']=float(roc_auc_score(y,c))
        return o
    src=np.array([x['source'] for x in real]); mod=np.array([x['model'] for x in real])
    r['real_all']=agree(np.ones(len(real),bool))
    r['real_by_source']={s:agree(src==s) for s in sorted(set(src))}
    r['real_by_model']={s:agree(mod==s) for s in sorted(set(mod))}
    # method level: mean cosine per (source, model, method) vs judged mean shared
    keys=sorted({(x['source'],x['model'],x['method']) for x in real}); mc=[];ms=[]
    for k in keys:
        idx=[i for i,x in enumerate(real) if (x['source'],x['model'],x['method'])==k]; mc.append(cos[idx].mean()); ms.append(sh[idx].mean())
    r['method_level']={'methods':len(keys),'spearman':float(spearmanr(mc,ms)[0])}
    r['method_table']=[dict(source=k[0],model=k[1],method=k[2],mean_cos=float(c),judged_shared=float(s)) for k,c,s in zip(keys,mc,ms)]
    co=(E([c['original'] for c in ctrl])*E([c['rewrite'] for c in ctrl])).sum(1)
    r['controls_percentile_among_real']=[float((cos<c).mean()) for c in co]
    res[name]=r
    print(name,json.dumps({k:v for k,v in r.items() if k!='method_table'},indent=1),flush=True)
json.dump(res,open(OUT/'results.json','w'),indent=1)
