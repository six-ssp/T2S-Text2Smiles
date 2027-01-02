"""M9-3 is offline, synthetic, and independent of any dashboard process."""
from pathlib import Path

import pytest
import torch


@pytest.fixture
def pc(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    torch.set_num_threads(2)
    import prepare_m9_3_pcdes
    return prepare_m9_3_pcdes


def test_boundaries_and_unchanged_line_numbers(pc, tmp_path, monkeypatch):
    assert [(v.start, v.stop-1) for v in pc.SPLITS.values()] == [(0,10499),(10500,11999),(12000,14999)]
    path = tmp_path/pc.PC/pc.TEXT
    path.parent.mkdir(parents=True)
    path.write_bytes(b"one\n\nthree\n")
    monkeypatch.setitem(pc.SOURCE_SHA256, pc.TEXT, pc.sha(path))
    assert pc.lines(tmp_path, pc.TEXT, 3) == ["one", "", "three"]
    path.write_bytes(b"one\nthree\n")
    with pytest.raises(ValueError):
        pc.lines(tmp_path, pc.TEXT, 3)


def test_block_before_eligibility(pc):
    tok = pc.MoleculeTokenizer().fit(["[C][O]"])
    rows = [pc.convert(i, s, "text", tok) for i, s in enumerate(("C", "OC", "CC", "*", "O", "N"))]
    rows[4]["text"] = " "
    blocked = {pc.convert(i, s, "", tok)["inchikey"] for i, s in enumerate(("CO", "CC"), 10500)}
    selected, drops = pc.filter_train(rows, blocked)
    assert [r["index"] for r in selected] == [0]
    assert drops == dict(held=2, invalid=1, empty=1, oov=1)


def test_384_and_rolling(pc, tmp_path):
    import train_m9_3 as train
    import train_m9_3_align as align
    align.smoke_test(tmp_path)
    train.smoke_test(tmp_path)
    h = train.Run(tmp_path, True)
    train.restore(h)
    x = h.align.tokenize([dict(text="x"*500)])
    args = h.align.inputs(x, [0])
    tok = h.data.tok
    assert args[0].shape == (1,384)
    net = h.net.eval()
    with torch.no_grad():
        assert net(*args, args[0].new_full((1,2), tok.bos_id)).shape[:2] == (1,2)
        assert net.decode_beam(*args, tok.bos_id, tok.eos_id, beam_size=2, max_len=6) is not None
    for fold in "AB":
        cfg = train.config(fold=fold)
        assert cfg["phases"]["deep"]["epochs"] == 22
        assert train.base.schedule(cfg, "deep", 18) == (.15,0.,.015)
    cfg = train.config()
    assert [train.base.schedule(cfg, "deep", i) for i in [33,34,38,40,45]] == [
        (.6,.25,.03), (.15,0.,.015), (.15,0.,0.), (.05,0.,0.), (.05,0.,0.)]


def test_384_verifier_shared_joint_budget(pc):
    from t2s.models.verifier import TinyTokenizer, encode_prompt, collate_pairs, ARMS_V2
    tok = TinyTokenizer()
    assert len(encode_prompt(tok, "x"*400)) == 222
    tok.t2s_text_length = 384
    prompt = encode_prompt(tok, "x"*400)
    assert len(prompt) == 382
    for arm in ARMS_V2:
        collate_pairs([(prompt, [1]*122, [0]*4)], tok, arm, "cpu")
        with pytest.raises(ValueError):
            collate_pairs([(prompt, [1]*123, [0]*4)], tok, arm, "cpu")


def test_oof_hash_complements_and_long_typed_groups(pc, tmp_path):
    import m9_3_verifier as impl
    from t2s.models.verifier import TinyTokenizer
    seen = []
    for fold in "AB":
        h, _, report = impl.sft.train(tmp_path, smoke=True, fold=fold)
        assert report["epoch"] == 2 and report["source"]["broad_sha256"] == pc.BROAD_SHA
        assert all(impl.sft.fold_of(h.data.train[i]["inchikey"]) != fold for i in h.train_ids)
        seen.append(set(h.train_ids))
    assert not seen[0]&seen[1] and len(seen[0]|seen[1]) == len(h.data.train)
    base = impl.lists.base
    pool = base.Neighbors(base._features((s,)) for s in
                          ["CCO","CCC","CCN","CCF","CCCl","CCS","CC=O","CCCC","CCOC","COC"])
    smi,key,_ = base.identity("CCCCCO")
    row = dict(smiles=smi, inchikey=key, index=1, cid="pcdes:1", description="x"*300,
               text="x"*300, source=impl.SOURCES[1])
    tok = TinyTokenizer()
    tok.t2s_text_length = 384
    selected = impl.eligible([row], tok, impl.sft.fold_of(key), 1)
    assert len(selected[0][1]) == 300
    deny = {pool.keys[0]}
    for source, beams in zip(impl.SOURCES, [["CCO","CCCCO","COC","CC=O"], None]):
        jobs = [(row,selected[0][1],beams)]
        groups = impl.assemble(jobs,1,pool,deny,set(pool.keys)|{key})
        out = impl.lists._write(tmp_path/source,jobs,groups,deny,set(pool.keys)|{key},{source:1})
        assert out["groups"] == 1 and not any(out["overlap"].values())


def test_restart_verifiers_and_sealed_study(pc, tmp_path):
    import eval_m9_3 as ev
    rt, result = ev.smoke(tmp_path)
    assert {"dropped_raw16","dropped_greedy","prompt_shuffle","candidate_only","mask_stereo",
            "mask_comp","marginal","raw10","raw16","aug16",*ev.TRACKS} <= result["val_512"].keys()
    assert result["rules"]["space"]["d"] == 0
    assert set(rt.heldout_plan({"pure":"raw16"})) == {"raw16"}
    assert set(rt.heldout_plan({"pure":"raw10"})) == {"raw16","raw10"}
    assert set(rt.heldout_plan({"pure":"marginal"})) == {"raw16","raw10","aug10"}
    assert not (rt.folder/"pcdes_greedy.progress.json").exists()
    assert all(result["rules"][k]["d"] > 0 for k in ("neuro","smiles"))
    assert result["pcdes_570"]["paired"]["neuro_vs_zero_shot"]["paired_cluster_bootstraps"] == 10000
    assert pc.read(rt.folder/"status.json")["tables"]["pcdes_test_2998"]["count"] == len(rt.data.val)
    with pytest.raises(ValueError):
        ev.test_inputs(rt, "wrong")
    rt.path.write_text("{}")
    with pytest.raises(ValueError):
        rt.validate()


def test_missing_graph_is_not_an_exact_hit(pc):
    from types import SimpleNamespace
    import eval_m9_3 as ev
    rt = SimpleNamespace(smoke=True, data=SimpleNamespace(train_smiles=set(), union=set()))
    rows = [dict(index=i, smiles=x, text=str(i)) for i,x in enumerate(["C","CC",None])]
    trace = dict(predictions=dict.fromkeys(ev.TRACKS, ["C","",""]), groups=[["C"],["CC"],[""]])
    out = ev.panel(rt, rows, trace, [0,1,2])
    assert out["generation"]["space"]["exact_match"] == 1/3
    assert out["generation"]["space"]["sparse_morgan"] == 1/3
    assert out["forced_misses"] == 1 and out["oracle16"]["exact_match"] == 2/3
    assert out["paired"]["neuro_vs_space"]["mcnemar_p"] == 1.


def test_dashboard_m93():
    from datetime import datetime, timezone
    import json
    import shutil
    import subprocess
    from scripts import dashboard_server as dash
    stamp = datetime(2027,1,1,1,0,tzinfo=timezone.utc)
    key = dash.M93_TRAIN[1]
    raw = {key:dict(planned_epochs=45, steps_per_epoch=80, elapsed=100., global_step=200,
                    live=dict(epoch=3, batch=40), history=[dict(val_exact_256=.25)])}
    snap = dict(tmux=["m93_gen"],m93=dash.m93_summary(raw))
    colab = dict(online=True,last_ok_data=snap,snapshot_at=stamp.isoformat())
    p = dash.build_progress(colab, at=stamp)
    assert p["milestone"]=="M9-3" and p["running"] and p["batch_pct"]==50.
    assert p["estimated_finish_local"].startswith("01-01 1")
    assert dash.build_progress(dict(colab,online=False),at=stamp)["estimated_finish_local"] is None
    snap["m93"][dash.M93_EVAL] = dict(complete=True,tables={"pcdes_test_2998":dict(
        count=2998,exact=dict(neuro=.25),retrieval=dict(supervised={"t2m_r@1":.5}))})
    assert dash.build_progress(colab,at=stamp)["pipeline_pct"]==100
    html = dash.INDEX.read_text(encoding="utf8")
    assert "M9-3 · PCDes 监督学习" in html
    if shutil.which("node"):
        js = html.split("<script>")[1].split("function prepareM9()")[0] + """
const dom={},document={getElementById:id=>dom[id]??={}};
state={local:{}};remote="""+json.dumps(snap)+""";
m93Comparison();
for(const v of ["2,998","25.00%","50.00%","表 2A","表 2B","12.63%"])
 if(!dom.m93Metrics.innerHTML.includes(v))throw Error(v);
"""
        subprocess.run(["node"],input=js.encode(),check=True)
