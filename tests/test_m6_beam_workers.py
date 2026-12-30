"""The A800 decoding shortcut must preserve M6-1 SELFIES and masks exactly."""
from contextlib import nullcontext
import json
from multiprocessing.pool import ThreadPool
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from t2s.data.tokenizer import MoleculeTokenizer


def test_parallel_beams_match_default_and_bind_nondefault_slots(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from m6_fold_bank import generate_bank
    from train_hybrid_decoder import Hybrid

    tok = MoleculeTokenizer().fit(["[C][O]", "[N]"])
    data = SimpleNamespace(tok=tok, amp=nullcontext, smoke=True)
    h = SimpleNamespace(data=data, c=dict(max_mol_len=8, length_penalty=.6),
                        inputs=lambda ds, ids, drop: (ids,))
    h.smiles = lambda seq: Hybrid.smiles(h, seq)
    batches = []

    def decode(ids, bos, eos, beam_size, length_penalty, return_trace):
        assert return_trace
        batches.append(len(ids))
        # Include duplicate mass, an unknown token, and outputs dependent on row order.
        rows = []
        for i in ids:
            chars = [tok.unk_id, tok.token_to_id["[C]" if i % 2 else "[N]"]]
            rows.append([[bos, chars[j % 2], eos] for j in range(beam_size)])
        raw = -torch.arange(beam_size).expand(len(ids), -1).float()
        lengths = torch.full_like(raw, 2).long()
        parents = torch.zeros(len(ids), beam_size, 2)
        return torch.tensor(rows), raw/lengths.float().pow(length_penalty), dict(
            raw_logp=raw, lengths=lengths, parents=parents)

    model = SimpleNamespace(training=False, decode_beam=decode)
    ds = dict(tokens=[[42]*(i % 3+1) for i in range(65)])
    kw = dict(identity={"width": 10}, beam=10)
    default, big = tmp_path / "default.json", tmp_path / "big.json"
    serial = generate_bank(h, model, ds, 65, progress=default, **kw)
    assert batches == [32, 32, 1] and "slots" not in json.loads(default.read_bytes())["setup"]
    with ThreadPool(2) as workers:
        parallel = generate_bank(h, model, ds, 65, workers=workers, slots=1280, progress=big, **kw)
    assert batches == [32, 32, 1, 65]
    assert parallel["groups"] == serial["groups"]
    assert parallel["groups"][0][:2] == ["", "N"] and parallel["groups"][1][:2] == ["", "C"]
    for k in ("scorable", "valid", "parents", "lengths", "logp", "raw_logp"):
        assert torch.equal(parallel[k], serial[k])
    with pytest.raises(ValueError, match="Stale beam progress"):
        generate_bank(h, model, ds, 65, progress=big, **kw)
