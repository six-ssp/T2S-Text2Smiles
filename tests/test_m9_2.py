"""No network, evaluation data, GPU jobs or dashboard port required."""
import json
from pathlib import Path
import random
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch

from scripts import dashboard_server as dash


@pytest.fixture
def m9(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    import train_m9_2
    torch.set_num_threads(2)
    return train_m9_2


def test_native_generator_and_bridge_slots(m9):
    from t2s.models.chem_vae import PerceiverChemVAE

    class Text(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(16, 1024)
            self.backbone = torch.nn.Module()
            self.backbone.pooler = torch.nn.Identity()
            self.backbone.encoder = torch.nn.Module()
            self.backbone.encoder.layer = torch.nn.ModuleList([torch.nn.Linear(1, 1) for _ in range(24)])

        def forward(self, ids, mask):
            seq = self.emb(ids)
            return seq.mean(1), seq

    vae = PerceiverChemVAE(950, max_len=384, d_model=640, n_heads=8, n_enc_layers=1, n_dec_layers=8,
                           d_ff=2560, num_latents=64, latent_dim=32).eval().requires_grad_(False)
    align = SimpleNamespace(text=Text().requires_grad_(False))
    d = SimpleNamespace(cfg={"alignment": {"text_in_dim": 1024}}, tok=SimpleNamespace(pad_id=0),
                        mean=torch.zeros(1, 64, 32), std=torch.ones(1, 64, 32), device="cpu", smoke=False)
    with torch.no_grad():
        net = m9.generator(vae, align, d, m9.config()).eval()
        x = torch.tensor([[1, 3, 2, 0]])
        mem, pad, z = net.memory(x, x.ne(0), return_latents=True)
        drop, pad2 = net.memory(x, x.ne(0), drop_bridge=True)
        assert z.shape == (1, 64, 32) and mem.shape == (1, 69, 640)
        assert torch.equal(pad, pad2) and pad.sum() == 1
        assert torch.equal(mem[:, 65:], drop[:, 65:]) and torch.equal(mem[:, :1], drop[:, :1])
        assert not torch.equal(mem[:, 1:65], drop[:, 1:65])
        assert torch.equal(drop[:, 1:65], net.null_chem_mem)
        assert torch.equal(net.pos_emb.weight, vae.pos_emb.weight)
        assert net.text.emb.weight.requires_grad and not align.text.emb.weight.requires_grad
        assert torch.equal(net.memory(x, x.ne(0))[0], mem)
        assert not torch.equal(net(x, x.ne(0), x[:, :2]), net(x, x.ne(0), x[:, :2], drop_bridge=True))
        target = torch.ones(1, 384, dtype=torch.long)
        assert net.canonical_targets(vae, target)[1].all()


def test_sentence_order_preserves_names_numbers_and_punctuation(m9):
    for stop in ("", "."):
        text = "The molecule is (2R,3S)-x. It has pH 7.25. It has a role. It is an acid" + stop
        def clauses(s):
            return s.removesuffix(".").split(". ")
        results = [m9.shuffle_clauses(text, random.Random(i)) for i in range(16)]
        assert len(set(results)) > 1 and results[3] == m9.shuffle_clauses(text, random.Random(3))
        for other in results:
            assert clauses(other)[0] == clauses(text)[0] and sorted(clauses(other)) == sorted(clauses(text))
            assert other.endswith(".") == text.endswith(".")
    assert m9.shuffle_clauses("A. B.", random.Random(0)) == "A. B."


def test_firewall_and_length_are_independent_of_vocab(m9):
    from rdkit import Chem
    from t2s.data.tokenizer import MoleculeTokenizer
    def item(s):
        return dict(smiles=s, inchikey=Chem.MolToInchiKey(Chem.MolFromSmiles(s)))
    a, b = item("C[C@H](F)Cl"), item("C[C@@H](F)Cl")
    assert a["inchikey"][:14] == b["inchikey"][:14]
    assert m9.enum.audit([a], {"held": [b]})[0] == {"held": 0}
    with pytest.raises(ValueError, match="overlap"):
        m9.enum.audit([a], {"held": [a]})
    tok = MoleculeTokenizer().fit(["[C]"])
    raw = [dict(a, description="x", selfies=s) for s in ("[C]"*382, "[C]"*383, "[P]")]
    kept, reasons = m9.enum.eligible(raw, tok)
    assert len(kept[0]["ids"]) == 384 and reasons == {"length_or_missing": 1, "oov": 1}


def test_preregistered_schedules_and_both_retention_guards(m9):
    c = m9.config()
    assert m9.schedule(c, "broad", 4) == (.4, 0., .03)
    for epoch, expected in [(30, (.6, .25, .03)), (31, (.15, 0., .015)), (34, (.15, 0., .015)),
                            (35, (.15, 0., 0.)), (36, (.15, 0., 0.)), (37, (.05, 0., 0.)), (42, (.05, 0., 0.))]:
        assert m9.schedule(c, "deep", epoch) == expected
    assert m9.schedule(m9.config(fold="A"), "deep", 17) == (.15, 0., .015)
    r = {k: dict(nll=1.) for k in m9.RET}
    assert m9.guarded(r, r, .15)
    for k in r:
        assert not m9.guarded(dict(r, **{k: dict(nll=1.151)}), r, .15)


def test_smoke_resume_and_fold_complement(m9, tmp_path):
    m9.smoke(tmp_path)
    latest = tmp_path/"checkpoints"/m9.SFT/"latest.pt"
    state = torch.load(latest, weights_only=True, map_location="cpu")
    assert {"model", "ema", "optimizer", "scheduler", "scaler", "global_step", "config"} <= state.keys()
    assert not latest.with_suffix(".pt.tmp").exists()
    folds = []
    for held in "AB":
        h, _, report = m9.train(tmp_path, smoke=True, fold=held)
        assert report["epoch"] == 2
        assert all(m9.fold_of(h.data.train[i]["inchikey"]) != held for i in h.train_ids)
        folds.append(set(h.train_ids))
    assert folds[0].isdisjoint(folds[1]) and len(folds[0] | folds[1]) == len(h.data.train)


def test_resume_mid_epoch_is_exact(m9, tmp_path, monkeypatch):
    # Eight synthetic pairs, split into two windows. Cut after a committed first window.
    for name in ("ref", "run"):
        (tmp_path/name).mkdir()
    config = m9.config
    monkeypatch.setattr(m9, "config", lambda *a, **kw: dict(config(*a, **kw), batch_size=4))
    complete = m9.train(tmp_path/"ref", smoke=True)
    orig = m9.vae.save_checkpoint
    def stop(*args, **kwargs):
        path = orig(*args, **kwargs)
        if path.name == "latest.pt":
            raise InterruptedError
    with monkeypatch.context() as m:
        m.setattr(m9.vae, "save_checkpoint", stop)
        with pytest.raises(InterruptedError):
            m9.train(tmp_path/"run", smoke=True)
    resumed = m9.train(tmp_path/"run", smoke=True, auto=True)
    assert resumed["global_step"] == complete["global_step"] == 4
    for k in ("model", "ema"):
        def load(name):
            return torch.load(tmp_path/name/"checkpoints"/m9.SFT/"latest.pt", weights_only=True)[k]
        a, b = load("run"), load("ref")
        assert all(torch.equal(a[n], b[n]) for n in a)


def test_typed_groups_reject_protected_negatives(m9, tmp_path):
    import m9_2_verifier as mod
    base = mod.lists.base
    sm = ["CC", "CCC", "CCCl", "CCCCl", "CCCC", "C=O", "CCCO", "CCO", "CCN", "CNC", "COC", "CCF"]
    pool = base.Neighbors(base._features((s,)) for s in sm)
    rows = []
    for i, s in enumerate(["CCCCCO", "CCCN"]):
        gold, key, _ = base.identity(s)
        rows.append(dict(smiles=gold, inchikey=key, cid=str(i), description="example "+str(i)))
    tok = mod.TinyTokenizer()
    assert sorted(mod.ranking(rows, tok, tmp_path, 1)) == [0, 1]
    jobs = [mod.lists._job(rows[0], tok, "chebi", ["CCO", "CCC", "CCN", "CCCC"]*4),
            mod.lists._job(rows[1], tok, "chebi")]
    paired = set(pool.keys) | {r["inchikey"] for r in rows}
    denied = {base.identity("CCO")[1]}
    paired -= denied
    result = mod.lists._lists(jobs, 1, pool, denied, paired)
    audit = mod.lists._write(tmp_path/"lists.jsonl", jobs, result, denied, paired, {"chebi":1, "deep_oof":1})
    assert not any(audit["overlap"].values()) and audit["pairs"] == 16


def test_matched_v3_lock_diagnostics_and_heldout_replay(m9, tmp_path):
    import eval_m9_2 as ev
    rt, result = ev.smoke(tmp_path)
    assert result["complete"] and len(result["probes"]) == 8
    assert {"dropped_raw16", "dropped_greedy", "prompt_shuffle", "candidate_only", "mask_stereo",
            "mask_comp", "marginal", "raw10", "raw16", "aug16", *ev.TRACKS} <= result["val_512"].keys()
    rules = result["rules"]
    assert rules["space"]["d"] == 0 and rules["neuro"]["d"] > 0 and rules["smiles"]["d"] > 0
    assert rules["pure"] in ev.m8.PURE
    with pytest.raises(ValueError):
        rt.trace("chebi", ["forbidden"], "wrong")
    rt.path.write_text("{}")
    with pytest.raises(ValueError):
        rt.validate()


def test_live_and_chinese_render_without_server():
    row = dict(epoch=3, phase="deep", steps=241, batch=100, loss=.65, global_step=40000)
    key = dash.M92_TRAIN[0]
    report = dict(live=row, history=[dict(row, val_exact_256=.31)])
    output = """__GPU__
A800, 99, 40000, 81920, 47, 230
__TMUX__
m92_sft: 1 windows
__LOGS__
__ACTIVE__
/logs/m92_sft.log
__ROWS__
__TAIL__
__CHECKPOINTS__
__%s__
%s
""" % (key, json.dumps(report))
    snap = dash.parse_remote(output)
    assert snap["m92"][key]["exact"] == .31
    assert dash.merge_snapshot(None, snap)["m92"][key]["batch"] == 100
    assert "predictions" not in dash.M9_SCAN
    html = dash.INDEX.read_text(encoding="utf8")
    assert "双空间分子生成 Large" in html
    if shutil.which("node"):
        js = html.split("<script>")[1].split("function prepareM9()")[0] + """
const dom={},document={getElementById:id=>dom[id]??={}};
state={colab:{online:true},local:{}};live={running:true};remote={tail:[],m92:"""+json.dumps(snap["m92"])+"""};
m92Comparison();
for(const v of ["100 / 241","深度微调","31.00%","验证器 v3","锁定评估"])
 if(!dom.m92Pipeline.innerHTML.includes(v))throw Error(v);
"""
        subprocess.run(["node"], input=js.encode(), check=True)
