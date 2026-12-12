"""Offline checks for attention updates conditioned on already-written stories."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from tiny_model import Tiny, Tok
from noiseegra import pcd_qkv as pcd, pcd_coverage as coverage, SteeringVectorSet
from noiseegra.story_overlap import exposure
from noiseegra.setup_experiment import ExperimentSpec, _spec_to_run_id
from noiseegra.run_labels import label_run
from kaggle_orthosteer import generate_one


class Words(Tok):
    def decode(self, ids, skip_special_tokens=True):
        words = ["The", "She", " wind", " tide", " forest", " like", "Title", " he"]
        return "".join(words[int(i) % len(words)] for i in ids)


def test_targets():
    tok = Words()
    clean = torch.tensor([[.80, .10, .01, .01, .01, .01, .05, .01],
                          [.01, .01, .30, .30, .30, .03, .02, .03]])
    ref = dict(clean_probs=clean, clean_logp=clean.log(), slip_ids=torch.tensor([6]), clean_slip=.05)
    past = ["forest wind wind", "forest wind", "tide"]
    assert exposure(past, "forest")["wind"] > exposure(past, "")["wind"]
    assert exposure(past, "") == exposure(["forest wind", "forest wind", "tide"], "")
    q, w = coverage.targets(tok, ref, past, "forest", True)
    assert torch.allclose(q.sum(1), torch.ones(2)) and w.sum() == 1
    assert q[0, 6] == 0 and q[0, 1] > clean[0, 1]
    assert q[1, 2] < q[1, 3] and torch.equal(q[1, 4:], clean[1, 4:])
    assert coverage.losses(clean.log(), ref, (q,w), True)[2]
    corrupt = clean.clone()
    corrupt[1] = torch.tensor([.93] + [.01] * 7)
    assert not coverage.losses(corrupt.log(), ref, (q,w), True)[2]


def test_windows():
    pcd.clear_state()
    m = Tiny()
    m.tokenizer = Words()
    m.clear_sampling_defaults = True
    pcd.RULE_STATE.update(vectors=SteeringVectorSet(
        vectors={"dialogue": {l: torch.randn(64) for l in [1, 2]}},
        output_profiles={"dialogue": torch.randn(256)}), steer_names=["dialogue"])
    ids = torch.arange(2, 21).view(1, -1)
    a = pcd._reference_data(m, ids, [1, 2])
    b = pcd._reference_data(m, ids.flip(1), [1, 2])
    assert a is not b
    opts = dict(use_q=False, method="pcd", hierarchy="div", tau=.2, steps=3, lr=.001,
                mask=(2, 6), bank=[], vobj="coverage", previous=["wind wind", "forest"])
    d, _, st = pcd._optimize_pcd_qkv(m, ids, [1,2], 42, original_length=12, **opts)
    assert all(not t[0].any() and not t[2:6].any() and not t[12:].any() for t in d.values())
    assert st["last_losses"][0] < st["first_losses"][0] and st["rel_rms"] > 0
    assert st["last_losses"][2] <= st["first_losses"][2] + 1e-6
    # Every trial fails, including the last. The actual tensors must be unchanged.
    real = coverage.losses
    def reject(*args):
        loss, fidelity, _, drift = real(*args)
        return loss, fidelity, False, drift
    with patch.object(coverage, "losses", reject):
        d, _, st = pcd._optimize_pcd_qkv(m, ids, [1,2], 42, **opts)
        assert st["rejected"] == opts["steps"] and all(not v.any() for v in d.values())
    spec = ExperimentSpec(hidden_context="pcdqkv:pcd:div:0.2:4:2:0.001:coverage:kl:rule",
                          hidden_layers=(1,2))
    prompt = [{"role":"user","content":"Write a story."}]
    def run():
        return generate_one(m, spec, "baseline", prompt, 10, 14,
                            previous_stories=["wind"], story_index=0)
    with patch.object(coverage, "targets", wraps=coverage.targets) as call:
        output = run()
        assert len(call.call_args_list) == 3
        assert [c.args[4] for c in call.call_args_list] == [True, False, False]
        assert all(c.args[2] == ["wind"] for c in call.call_args_list)
        assert call.call_args_list[1].args[3] and call.call_args_list[2].args[3]
    pcd.clear_state()
    assert output and output == run() and len(pcd._REF_CACHE) == 1 and not pcd._PLAN_BANK
    assert not any(mod._forward_hooks for mod in m.model.modules())
    assert 'earlier stories' in label_run(_spec_to_run_id("Tiny", spec)).text


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_targets()
    test_windows()
    print("All story coverage checks passed.")
