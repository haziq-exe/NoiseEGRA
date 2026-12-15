"""Verify history separation, decision points, forced-panel layout and controls."""
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pcd_qkv_noise'))
from later_generation import key,panel_ids,opening_choice
from hidden_forecast import coefficient
from later_score import layout, OPENINGS, save


def test_layout():
    assert [coefficient('both',j) for j in [0,32,64]]==[1,1,1]
    assert [coefficient('late',j) for j in [0,32,64]]==[0,1,1]
    assert [coefficient('reverse_early',j) for j in [0,32,64]]==[-1,0,0]
    assert all(coefficient('clean',j)==0 for j in (0,32,64))
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        row=lambda t,tag:dict(ids=[t],text=f'{tag} body {t}',suffix=f'{tag} tail {t}',
                              short=f'{tag} short {t}',after64=f'{tag} end {t}',issues=[])
        history=[row(j,'previous') for j in range(20)]
        prev=[row(j,'preview') for j in [1]*4+[2]*4+[3]*4]
        prev[0]['issues']=['short']
        chosen=panel_ids(prev,[dict(id=j) for j in [1,2,3]])
        assert chosen==[list(range(4,8)),list(range(8,12))]
        groups=[]
        for i,op in enumerate(OPENINGS):
            save(root/f'prompt{i}.json',dict(opening=op,history=history))
            save(root/f'history{i}.json',{j:[f'old {j} {k}' for k in range(20)] for j in (32,64)})
            save(root/f'hidden{i}.json',dict(stories=[row(j,'hidden') for j in range(32)]))
            groups.append(dict(prompt=i,cut='text',history=0,candidates=[11,12],scores={'body':[[0]*4,[1]*4]}))
            for a in (0,1):
                for b in (None,0,1):
                    save(root/('branch-'+key(i,a,b)+'.json'),dict(pos=32 if b is None else 64,
                         previews=prev,selected=chosen,outcomes=[row(j,'actual') for j in range(12)]))
        save(root/'forecast_scores0.json',dict(groups=groups))
        assert opening_choice(root,0)==12
        q,g=layout(root,'Qwen')
        assert len(g)==120 and all('actual' not in t for t in q)
        assert len(g[0]['rows'])==8 and list(q)[g[0]['rows'][0][0]].startswith(OPENINGS[0])
        assert all('previous' in list(q)[j] for j in g[0]['rows'][0][1:])
        b,truth=layout(root,'BGE')
        assert len(truth)==130 and all('preview' not in t for t in b)
        assert len(truth[0]['body'])==12
        assert [list(b)[j] for j in truth[0]['suffix'][0][1:]]==[f'old 32 {k}' for k in range(10)]
        assert [list(b)[j] for j in truth[1]['suffix'][0][1:]]==[f'old 32 {k}' for k in range(10,20)]
        assert len(truth[12]['suffix'])==32 and truth[12]['history']==0
        assert list(b)[truth[12]['suffix'][0][0]]=='hidden end 0'


if __name__=='__main__':
    test_layout()
    print('Later forecast and hidden comparison layouts passed')
