"""Untouched vs the headline PCD setting (variety first, priority 0.2), as tables of 3 stories."""
import csv,glob
from compare_md import RUNS
HEAD='HIDDENpcdkvpcdsdivs0p2s32'
def cell(s): return s.strip().replace('|','\\|').replace('\r','').replace('\n\n','<br><br>').replace('\n','<br>')
for r,m in RUNS.items():
    S={}
    for f in glob.glob(f'experiments/{r}/output/**/*.csv',recursive=True):
        if 'live_scores' in f: continue
        S[f.split('__',1)[1][:-4]]=[x['story'] for x in csv.DictReader(open(f))]
    A,B=S['BASELINE'],S[HEAD]; N=len(A)
    o=[f'# {m}: untouched model vs PCD (variety first, priority 0.2)','',
       f'Run {r}. {N} stories each, shown three at a time. PCD here changes the attention keys and values for the first 32 tokens of each story, with plot variety as the first priority and faithful text and rules as limits.','']
    for g in range(0,N,3):
        o+=[f'## Stories {g+1}-{min(g+3,N)}','','| # | Untouched model | PCD, variety first, priority 0.2 |','|---|---|---|']
        o+=[f'| {i+1} | {cell(A[i])} | {cell(B[i])} |' for i in range(g,min(g+3,N))]
        o+=['']
    p=f'eval/pcd_direct/untouched_vs_pcd_{m}.md'; open(p,'w').write('\n'.join(o)); print(p)
