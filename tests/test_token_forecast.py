"""Tests for separating the sample sets, opening text and evaluation views."""
import sys
from pathlib import Path
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pcd_qkv_noise'))
from forecast_generation import OPENINGS, eligible, save
from forecast_score import panel,build


def test_panels():
    assert eligible(' The') and not eligible('**') and not eligible('Sure')
    def row(t,seed,i):
        return dict(seed=seed,ids=[t],text=f'First word {t} long version {i} {seed}',
                    short=f'First word {t}',issues=[])
    o=dict(candidates=[dict(id=t) for t in (2,3,4)],history=[row(1,1,i) for i in range(20)],
           preview=[row(t,2,i) for t in (2,3,4) for i in range(4)],
           future=[row(t,3,i) for t in (2,3,4) for i in range(4)])
    o['preview'][0]['issues']=['bad']
    o['preview'][4]['issues']=['bad']
    o['preview'].append(row(3,4,4))
    h,c,p,f=panel(o)
    assert c==o['candidates'][1:] and p[3]['seed']==4 and len(f)==len(p)==8
    assert all(a['ids']==b['ids'] for a,b in zip(p,f))
    with tempfile.TemporaryDirectory() as d:
        for i,op in enumerate(OPENINGS):
            save(Path(d)/f'prompt{i}.json',dict(o,opening=op))
        texts,groups=build(Path(d),'Qwen')
        assert len(groups)==40 and all(t.startswith(OPENINGS) for t in texts)
        assert not set(groups[0]['rows'][0][1:])&set(groups[2]['rows'][0][1:])
        assert all(len(r)==11 for r in groups[0]['rows'])
        bodies,truth=build(Path(d),'BGE')
        assert len(truth)==20 and not any(t.startswith(OPENINGS) for t in bodies)
        assert not any(t.endswith(' 2') for t in bodies)
    o['future'][4]['seed']=2
    try:
        panel(o)
    except AssertionError:
        return
    raise AssertionError('leaked a preview seed')


if __name__=='__main__':
    test_panels()
    print('Independent forecast samples and text views passed')
