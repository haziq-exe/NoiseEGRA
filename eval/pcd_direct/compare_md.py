"""One markdown per model: story i from every method shown back to back."""
import csv,glob
NAMES={'BASELINE':'Untouched model',
 'HIDDENpcdkvdivsdivs0p3s32':'Opening pull alone (no limits)',
 'HIDDENpcdkvpcdsdivs0p2s32':'PCD, variety first, priority 0.2',
 'HIDDENpcdkvpcdsdivs0p4s32':'PCD, variety first, priority 0.4',
 'HIDDENpcdkvpcdsdivs0p3s0':'PCD, variety first, kept on for the whole story',
 'HIDDENpcdqkvpcdsdivs0p3s32':'PCD, variety first, queries changed too',
 'HIDDENpcdkvpcdsfids0p3s32':'PCD, faithful text first',
 'HIDDENpcdkvwssdivs0p3s32':'Weighted sum',
 'HIDDENpcdkvmgdasdivs0p3s32':'MGDA'}
RUNS={'r430-pcdqkv-qwen17b':'Qwen3-1.7B','r431-pcdqkv-granite8b':'Granite-4.2-8B','r432-pcdqkv-qwen8b':'Qwen3-8B'}
def main():
  for r,m in RUNS.items():
    S={}
    for f in glob.glob(f'experiments/{r}/output/**/*.csv',recursive=True):
        if 'live_scores' in f: continue
        S[f.split('__',1)[1][:-4]]=[x['story'] for x in csv.DictReader(open(f))]
    order=[t for t in NAMES if t in S]; N=len(S['BASELINE'])
    o=[f'# {m}: story n from every method, back to back','',f'Run {r}. {N} stories per method.',
       'Methods in each group, always in this order: '+'; '.join(NAMES[t] for t in order)+'.','']
    for i in range(N):
        o+=[f'## Story {i+1}','']
        for t in order: o+=[f'**{NAMES[t]}**','',S[t][i].strip().replace('\n','\n\n'),'']
        o+=['---','']
    p=f'eval/pcd_direct/stories_{m}.md'; open(p,'w').write('\n'.join(o)); print(p,len(o))

if __name__=='__main__': main()
