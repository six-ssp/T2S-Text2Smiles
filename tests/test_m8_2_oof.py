"""OOF admission, scoring and publication use only synthetic molecules."""
from pathlib import Path

import pytest
import selfies as sf
import torch

from t2s.data.tokenizer import MoleculeTokenizer
from t2s.utils.chemistry import canonicalize_smiles, smiles_to_inchikey


@pytest.fixture
def oof(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import m8_2_oof_pairs
    return m8_2_oof_pairs


def example(gold, guesses):
    tok = MoleculeTokenizer().fit(["[C][O][N][Cl][Br][F][Branch1]"])
    row = dict(smiles=gold, inchikey=smiles_to_inchikey(gold), ids=tok.encode(sf.encoder(gold)))
    ids = [tok.encode(sf.encoder(g)) for g in guesses]
    names = [canonicalize_smiles(g) for g in guesses]
    return (7, row, names, ids), dict(tok=tok, seed=42, limit=32, denied=set())


def test_top_wrong_after_dedup_and_key_blocking_retains_original_spelling(oof):
    job, kwargs = example("CCO", ["OCC", "CCF", "NCC", "CCN", "CO", "CCCl"])
    kwargs["denied"].add(smiles_to_inchikey("CCF"))
    pairs, counts = oof.select(job, **kwargs)
    assert [(p["index"], p["rank"], p["smiles"]) for p in pairs] == [(7, 3, "CCN"), (7, 5, "CO")]
    assert counts["protected"] == 1 and all(p["origin"] == "oof" for p in pairs)
    assert pairs[0]["negative"] == job[-1][2] != job[-1][3]
    kwargs["denied"].add(job[1]["inchikey"])
    with pytest.raises(ValueError, match="positive"):
        oof.select(job, **kwargs)


def test_single_typed_fallback_and_malformed_targets(oof):
    job, kwargs = example("CCO", ["CCO", "NCC"])
    job[-1][-1].pop()  # an unfinished output must not become a preference
    pairs, stats = oof.select(job, **kwargs)
    assert stats["unfinished"] == 1
    assert len(pairs) == 1 and pairs[0]["origin"] == "chain" and pairs[0]["smiles"] in ("CO", "CCCO")
    assert pairs == oof.select(job, **kwargs)[0]
    job[1]["ids"] = kwargs["tok"].encode(sf.encoder("CCN"))
    assert oof.select(job, **kwargs)[1]["non_roundtrip_gold"] == 1


def test_margin_uses_tiered_reward_and_space_cosines(oof):
    pair = oof.reward(dict(smiles="CCBr"), "CCCl", .75, .1)
    assert pair["r_pos"] == pytest.approx(.95)
    assert pair["delta_r"] == max(pair["r_pos"]-pair["r_neg"], .05)
    harder = oof.reward(dict(smiles="CCBr"), "CCCl", .75, .8)
    assert pair["delta_r"] - harder["delta_r"] == pytest.approx(.2*(.8-.1))


def test_resumed_deep_oof_verified_prune_and_reload(oof, tmp_path):
    torch.set_num_threads(2)
    from train_m8_2 import train

    train(tmp_path, smoke=True)
    # Simulate a disconnect after fold A decoding, before publishing pairs.
    _, fold = oof.one(tmp_path, "A", True, None, False)
    report = oof.mine(tmp_path, smoke=True, auto=True)
    assert report["folds"]["A"]["cursor_sha256"] == fold["cursor_sha256"]
    assert report["total_prompts"] == 4 and report["zero_val_test_overlap"] == 0
    assert all(f["count"] == f["update_rows"] == 2 for f in report["folds"].values())
    assert all(not (tmp_path/"checkpoints"/("stage8_2_oof_"+k)/"latest.pt").exists() for k in "AB")
    assert (tmp_path/"checkpoints"/oof.SFT/"latest.pt").is_file()
    assert oof.mine(tmp_path, smoke=True, auto=True) == report
    ckpt = tmp_path/"checkpoints/stage8_2_oof_A/latest.pt"
    ckpt.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="Refusing to prune"):
        oof.mine(tmp_path, smoke=True, auto=True)
    assert ckpt.read_bytes() == b"unrelated"
    with (tmp_path/"runs"/oof.RUN/"pairs.pt").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        oof.load_pairs(tmp_path, smoke=True)
