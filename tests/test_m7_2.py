"""M7-2 cross-component protocol tests on synthetic CPU data, never a benchmark."""
import json
from pathlib import Path

import pytest
import torch


@pytest.fixture
def m72(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import eval_m7_2
    torch.set_num_threads(2)
    return eval_m7_2


def test_composition_stereo_reaches_verifier(m72, tmp_path):
    from t2s.utils.symbolic import s, encode_symbolic_tokens
    from m7_verifier import describe, smoke
    sm = "C/C=C/C[C@H](O)F"
    row = s(sm, symbolic_schema="v2_comp_stereo")
    assert row["sites"] and row["bonds"] and "tags" not in row
    assert describe(sm)[1] == encode_symbolic_tokens(row)
    smoke(tmp_path)


def test_clean_training_and_fixed_ema(m72, tmp_path):
    from train_hybrid_v4_clean import smoke, load_clean, data_v4
    smoke(tmp_path)
    h, report = load_clean(data_v4(tmp_path, True))
    assert report["best_epoch"] == 2
    assert h.net.chem_drop_prob == 1.
    # Even an explicit request for a prior cannot silently bypass this branch.
    ids, mask, z = h.inputs(dict(tokens=[[1, 2]], prior=torch.full((1, 1), float("nan"))), [0], False)
    assert z is None and ids.shape == mask.shape
    with torch.no_grad():
        mem, _ = h.net.memory(ids, mask, z)
    null = h.net.null_chem_mem
    assert torch.equal(mem[:, :null.shape[1]], null)


def test_fold_partition_and_seal(m72, tmp_path):
    from m7_deep_oof import sample, smoke, mine, fold_of, RUN
    smoke(tmp_path)
    rows = [dict(inchikey=f"synthetic{i}") for i in range(64)]
    first = sample(rows, range(64), 8)
    assert first == sample(rows, reversed(range(64)), 8)
    for label, ids in first.items():
        assert len(ids) == 8 and all(fold_of(rows[i]["inchikey"]) == label for i in ids)
    with (tmp_path/RUN/"deep_oof_beams.pt").open("ab") as out:
        out.write(b"changed")
    with pytest.raises(ValueError, match="existing"):
        mine(tmp_path, auto=True, smoke=True)


def test_pool_stereo_dedup_and_agreement(m72):
    from m7_fusion import pool, attach_cosines, predictions, surface, decide

    def bank(a, b):
        return dict(groups=[[a, b]+[""]*8], valid=torch.tensor([[True, True]+[False]*8]),
                    logp=-torch.arange(10.)[None])
    dual = pool(bank("OC", "F/C=C/F"), bank("CO", "F/C=C\\F"))
    assert dual["valid"].sum() == 3 and dual["agree"].sum() == 1
    zeros = torch.zeros(1, 20)
    attach_cosines(dual, (zeros, dual["valid"]), (zeros, dual["valid"]))
    signals = {k: zeros for k in m72.ARMS}
    grid = surface(dual, ["CO"], signals)
    assert sum(map(len, grid.values())) <= 36
    assert predictions(dual, signals, decide(grid)["locked"])["control"] == ["CO"]


def test_validation_primary_objective_and_oracle_tie(m72):
    from m7_banks import generator_choice
    def panel(j, ceiling):
        return {"banks": {f"beam{w}": dict(weighted=dict(exact_count=10, exact_match=.2, morgan_fts=j-.2),
                                            oracle=dict(exact_count=ceiling)) for w in (10, 16)}}
    data = dict(prior=panel(.8, 45), prior_dropped=panel(.9, 30), clean=panel(.9, 32))
    assert generator_choice(data)["generator"] == "clean"
    del data["clean"]
    with pytest.raises(ValueError):
        generator_choice(data)


def test_single_use_evaluation_and_stale_seal(m72, tmp_path):
    rt, sha = m72.smoke(tmp_path)
    saved = json.loads((rt.folder/"metrics.json").read_bytes())
    assert saved["weights_sha256"] == sha
    assert saved["test_rdkit"]["ensemble"]["count"] == 4
    assert saved["test_len256"]["production_single"]["count"] == 3
    assert saved["paired"]["test_len256"]["neuro_symbolic_v2_vs_control"]["paired_cluster_bootstraps"] == 10000
    restarted = m72.Experiment(tmp_path, smoke=True)
    assert restarted.checked(sha)["preferred_track"] in ("single", "ensemble")
    with pytest.raises(FileExistsError):
        m72.final(restarted, sha)
    with pytest.raises(FileExistsError):
        m72.publish(rt)
    with pytest.raises(ValueError, match="unauthorized"):
        rt.checked("a"*64)
    rt.path.write_bytes(rt.path.read_bytes()+b" ")
    with pytest.raises(ValueError, match="unauthorized"):
        rt.checked(sha)
