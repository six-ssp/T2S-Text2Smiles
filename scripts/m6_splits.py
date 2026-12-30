"""M6-1 identity firewall and frozen M1 features. No caption or benchmark inference on test."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unicodedata

from rdkit import Chem
import torch

from stage2_data import (ChemicalData, atomic_save, encode,
                         normalize, read_pt, vae)

# Independent pins from M0, M1 (also certifies 0 val/test keys in the 110k union),
# M2, M5-1 and M5-2, not learned from the new VM's files.
LOCK = {
    "data/chebi20/train_no_leak.jsonl": "8adbbdaf9801849a1036214807b3836a5ff75c529e1741d923b76d432fc4bcd7",
    "data/chebi20/val.jsonl": "f98c8b051bbc5fe374992db390ce7fc7cd5d0bfdf6fe17a90fe06df0210efce1",
    "data/chebi20/test_rdkit.jsonl": "8b3703506253910bc31e8f35d245f8b5e5b32ddc742328d76459ee05d906c055",
    # prepare_views only emitted views decoding to exactly the paired canonical graph.
    "data/chebi20/aug_views_train.jsonl": "fe5d2527de02b7b62f0da112d89c6aa26d729c3ec785b196838011829528f754",
    "data/pubchemstm/pubchemstm_clean.jsonl": "0282df7af0a3707794413bd2dabf7f96b6121ad0f41e95fe927d4644b1472816",
    "data/pcdes/manifest.json": "904054758b63e5bdc791c6759fb1a4e28049fec40c35168b29cb9b44cb3183be",
    "checkpoints/stage1_vae_v2/best_a.pt": "aac3254279c3180ac43f95a2c2c49630e37ac4d04026ea32e15c49ffb8aa69fe",
    "data/stage1_unlabeled/vocab_selfies_v2.json": "9cbbb25271ab1b13efd86d18c1f240fe6d6cb96fb85e18f1e54cfc0e64719884",
    "latent_cache/latent_stats.pt": "7a89e4d436ac3a9c4ff5f7d1ca5fe9154a89c3ab099660ea43d5a69f8de63930",
}
COUNTS = dict(train_no_D=23967, pubchem_train_no_D=118720, fold_d=3072, retention=256,
              val_len256=3274)
OVERLAY = vae.ROOT / "configs/m6_1.yaml"


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def hash_list(items):
    return digest(json.dumps(items, ensure_ascii=False, separators=(",", ":")))


def partition(chebi, pubchem, deny, *, seed=42, retention=256, fold_chebi=2048,
              fold_pubchem=1024, excluded=()):
    """All indices address eligible rows, in source-file order. Count even ineligible positives."""
    full = [*chebi, *pubchem, *excluded]
    keys = Counter(r["inchikey"] for r in full)
    texts = Counter(normalize_text(r["description"]) for r in full)
    if not all(keys) or not all(texts) or keys.keys() & set(deny):
        raise ValueError("Missing identity/text or held-out InChIKey leakage")
    if len({r["inchikey"] for r in pubchem}) != len(pubchem):
        raise ValueError("Duplicate PubChem identity")

    def select(rows, quota, salt, skip=()):
        candidates = [(digest(f"{salt}:{r['inchikey']}"), i) for i, r in enumerate(rows)
                      if i not in skip and keys[r["inchikey"]] == 1
                      and texts[normalize_text(r["description"])] == 1]
        if len(candidates) < quota:
            raise ValueError("Not enough unique key/text pairs for " + salt)
        return [i for _, i in sorted(candidates)[:quota]]

    ret = select(pubchem, retention, f"m6_ret:{seed}")
    dc = select(chebi, fold_chebi, f"m6_fold_d:{seed}:chebi")
    dp = select(pubchem, fold_pubchem, f"m6_fold_d:{seed}:pubchem", set(ret))
    omit_c, omit_p = set(dc), set(dp + ret)
    tc = [i for i in range(len(chebi)) if i not in omit_c]
    tp = [i for i in range(len(pubchem)) if i not in omit_p]
    held = [chebi[i] for i in dc] + [pubchem[i] for i in dp + ret]
    train = [chebi[i] for i in tc] + [pubchem[i] for i in tp]
    overlap = dict(heldout_keys=len(keys.keys() & set(deny)),
                   withheld_keys=len({r["inchikey"] for r in train} & {r["inchikey"] for r in held}),
                   withheld_texts=len({normalize_text(r["description"]) for r in train}
                                      & {normalize_text(r["description"]) for r in held}))
    if any(overlap.values()) or len(held) != len({r["inchikey"] for r in held}):
        raise ValueError("Delayed fold or retention leakage")
    return dict(train_no_D=tc, pubchem_train_no_D=tp, fold_chebi=dc, fold_pubchem=dp,
                retention=ret, overlap=overlap, duplicate_text_rows=sum(v-1 for v in texts.values()),
                duplicate_key_rows=sum(v-1 for v in keys.values()))


def pcdes_keys(folder):
    """Isolated identity audit. Never read a PCDes description or score a prompt."""
    meta = json.loads((folder / "manifest.json").read_bytes())
    name = "align_smiles.txt"
    if vae.digest(folder / name) != meta["sources"][name]["sha256"]:
        raise ValueError("PCDes identity source changed")
    idx, strict = meta["selected_indices"], meta["all_disjoint_indices"]
    if (len(idx) != 583 or len(strict) != 570 or not set(strict) <= set(idx)
            or idx != sorted(set(idx)) or not 12000 <= min(idx) <= max(idx) < 15000):
        raise ValueError("Changed external identity selection")
    with (folder / name).open(encoding="utf-8-sig") as stream:
        lines = stream.readlines()
    keys = {Chem.MolToInchiKey(Chem.MolFromSmiles(lines[i].strip())) for i in idx}
    if len(keys) != len(idx) or not all(keys):
        raise ValueError("Missing or duplicated external key")
    return keys, hash_list([idx, strict])


def verify_z(z, count, shape):
    if (z.shape != (count, *shape) or z.dtype != torch.float16 or not torch.isfinite(z).all()):
        raise ValueError("Invalid frozen FP16 features")


def verify_sources(root, audit):
    for name, pinned in LOCK.items():
        if not audit and (name.endswith("test_rdkit.jsonl") or "/pcdes/" in name):
            continue
        if vae.digest(root / name) != pinned:
            raise ValueError("Source digest mismatch: " + name)


def identities(rows):
    keys, cids = set(), set()
    for r in rows:
        keys.add(r["inchikey"])
        cids.add(str(r["cid"]))
    return keys, cids


def deny_audit(root, val, all_train, pub):
    # test_rdkit includes failed conversions and overlengths. Only keys/CIDs leave this function.
    pc, idx_sha = pcdes_keys(root / "data/pcdes")
    tk, tc = identities(vae.read_rows(root / "data/chebi20/test_rdkit.jsonl"))
    vk, vc = identities(val)
    ck, cc = identities(all_train)
    pk, pids = identities(pub)
    deny = vk | tk | pc
    if not all(deny) or pk & (ck | deny) or pids & (cc | vc | tc) or ck & deny:
        raise ValueError("Held-out key or PubChem/ChEBI CID overlap")
    audit = dict(deny_counts=dict(val=len(vk), test_rdkit=len(tk), pcdes=len(pc), union=len(deny)),
                 pcdes_index_sha256=idx_sha, deny_sha256=hash_list(sorted(deny)),
                 pub_vs_chebi_key_overlap=0, pub_vs_chebi_cid_overlap=0,
                 train_vs_deny=0, train_connectivity_shared_with_deny=len(
                     {k[:14] for k in ck | pk} & {k[:14] for k in deny}),
                 cross_source_shared_captions=len({normalize_text(r["description"]) for r in all_train}
                                                  & {normalize_text(r["description"]) for r in pub}),
                 historical_m1_unpaired_pcdes_matches=13)
    return sorted(deny), audit


def load_splits(root):
    path = root / "data/m6/splits.json"
    sha = vae.digest(path)
    if sha != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Split seal mismatch")
    obj = json.loads(path.read_bytes())
    if obj["sources"] != LOCK or hash_list(obj["deny"]) != obj["audit"]["deny_sha256"]:
        raise ValueError("Stale M6 partition")
    return obj, sha


class M6Data(ChemicalData):
    """No M2 sequence restore, M5 model, refit of statistics or held-out target export."""
    def __init__(self, root, cfg, smoke=False, *, build=False):
        if smoke:
            super().__init__(root, cfg, True)
            self._synthetic()
            return
        self.root, self.cfg, self.smoke = root, cfg, False
        self.folder = root / "data/chebi20"
        self.device = torch.device("cuda")
        self.dtype, self.enabled = vae.resolve_amp_dtype(cfg["project"]["precision"], self.device)
        self.limit = cfg["data"]["max_mol_len"]
        if (not self.enabled or self.dtype != torch.float16 or self.limit != 256
                or cfg["data"]["train_split"] != vae.TRAIN):
            raise ValueError("Requires locked train_no_leak and CUDA FP16")
        verify_sources(root, build)
        self.path = root / "checkpoints/stage1_vae_v2/best_a.pt"
        self.lock = dict(name="best_a.pt", sha256=LOCK["checkpoints/stage1_vae_v2/best_a.pt"])
        self.stats = read_pt(root / "latent_cache/latent_stats.pt")
        self.sources = LOCK
        if (self.stats["stage1_sha256"] != self.lock["sha256"]
                or any(self.stats[k].shape != (1, 32, 24) or not torch.isfinite(self.stats[k]).all()
                       for k in ("z_mean", "z_std")) or self.stats["z_std"].min() <= 0):
            raise ValueError("Normalization incompatible with locked M1")
        self.tok = vae.MoleculeTokenizer.load(root / "data/stage1_unlabeled" / vae.VOCAB)
        train, val = (list(vae.read_rows(self.folder / n)) for n in (vae.TRAIN, "val.jsonl"))
        for r, v in zip(train, vae.read_rows(self.folder / vae.VIEWS), strict=True):
            if r["cid"] != v["cid"] or len(v["views"]) > 4:
                raise ValueError("ChEBI view alignment failure")
            r.update(views=v["views"], source="chebi")
        pub = list(vae.read_rows(root / "data/pubchemstm/pubchemstm_clean.jsonl"))
        for r in pub:
            r["source"] = "pubchem"
        self.train_before, self.val_before = len(train), len(val)
        self.keys = {r["inchikey"] for r in train}
        _, chebi = vae.encode_rows(self.tok, [], train, self.limit)
        _, self.val = vae.encode_rows(self.tok, [], val, self.limit)
        _, eligible = vae.encode_rows(self.tok, [], pub, self.limit)
        if (len(chebi), len(self.val), len(pub), len(eligible)) != (26015, 3274, 120000, 120000):
            raise ValueError("Changed canonical or PubChem eligibility")
        params = vae.load_config(OVERLAY)["partitions"]
        self.z_path = root / "data/pubchemstm/z_norm.pt"
        if build:
            deny, audit = deny_audit(root, val, train, pub)
        else:
            manifest, self.splits_sha256 = load_splits(root)
            deny, audit = manifest["deny"], manifest["audit"]
        idx = partition(chebi, pub, deny, excluded=[r for r in train if r["ids"] is None], **params)
        if not build and (manifest["indices"] != idx or manifest["params"] != params):
            raise ValueError("Split membership changed")
        self.blocked = self.keys | set(deny) | {r["inchikey"] for r in pub}
        self.train = [chebi[i] for i in idx["train_no_D"]]
        self.pub_idx = idx["pubchem_train_no_D"]
        self.rows = dict(train_no_D=self.train, val_len256=self.val,
                         pubchem_train_no_D=[pub[i] for i in self.pub_idx],
                         fold_d=[chebi[i] for i in idx["fold_chebi"]] + [pub[i] for i in idx["fold_pubchem"]],
                         retention=[pub[i] for i in idx["retention"]])
        if {k: len(v) for k, v in self.rows.items()} != COUNTS:
            raise ValueError("Unexpected partition sizes")
        if build:
            audit.update(counts=COUNTS, before=dict(chebi=len(train), val=len(val), pubchem=len(pub)),
                         eligible_chebi=len(chebi), overlap=idx["overlap"],
                         duplicate_text_rows=idx["duplicate_text_rows"],
                         duplicate_key_rows=idx["duplicate_key_rows"],
                         blocked_sha256=hash_list(sorted(self.blocked)),
                         ordered_keys={k: hash_list([r["inchikey"] for r in rows])
                                       for k, rows in self.rows.items()})
            print(json.dumps(audit), flush=True)
            self._build(pub, params, deny, idx, audit)
        else:
            self.pub_z_sha256 = manifest["pub_z_sha256"]

    def _build(self, pub, params, deny, idx, audit):
        path = self.root / "data/m6/splits.json"
        source = json.loads(self.z_path.with_name("manifest.json").read_bytes())
        if (source["sha256"] != LOCK["data/pubchemstm/pubchemstm_clean.jsonl"]
                or source["stats_sha256"] != LOCK["latent_cache/latent_stats.pt"]
                or source["stage1_sha256"] != self.lock["sha256"]
                or any(source["overlap"].values()) or any(source["cid_overlap"].values())):
            raise ValueError("Bad PubChemSTM archive")
        if not self.z_path.exists():
            print("Encoding locked PubChemSTM", len(pub), flush=True)
            z = self._encode(self.model(), [r["ids"] for r in pub])
            atomic_save(z, self.z_path)
        self.pub_z_sha256 = vae.digest(self.z_path)
        if self.pub_z_sha256 != source["z_norm_sha256"]:
            # torch serialization may vary. Require tensor equality, never silently trust a foreign file.
            expected = self._encode(self.model(), [r["ids"] for r in pub])
            if not torch.equal(expected, read_pt(self.z_path)):
                raise ValueError("Unverified pre-existing PubChem z_norm")
        self.pub_z()
        obj = dict(sources=LOCK, params=params, audit=audit, deny=deny, indices=idx,
                   pub_z_sha256=self.pub_z_sha256, index_basis="eligible source-file order, zero based")
        if path.with_suffix(".sha256").exists():
            previous, _ = load_splits(self.root)
            if obj != previous:
                raise ValueError("Refusing to overwrite different sealed splits")
        else:
            vae.write_json(path, obj)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(vae.digest(path) + "\n")
            tmp.replace(path.with_suffix(".sha256"))
        _, self.splits_sha256 = load_splits(self.root)

    def _synthetic(self):
        import selfies as sf
        for r in self.train + self.val:
            r.update(inchikey=Chem.MolToInchiKey(Chem.MolFromSmiles(r["smiles"])), source="chebi")
        extra = [dict(smiles=s, selfies=sf.encoder(s), cid=f"x{i}", description="tiny " + s,
                      inchikey=Chem.MolToInchiKey(Chem.MolFromSmiles(s)),
                      source="chebi" if i == 0 else "pubchem")
                 for i, s in enumerate(("C", "CC", "CCC", "CCCC", "CF", "N", "O", "CP"))]
        _, extra = vae.encode_rows(self.tok, [], extra, self.limit)
        self.rows = dict(train_no_D=self.train, val_len256=self.val,
                         pubchem_train_no_D=extra[2:-1], fold_d=extra[:2], retention=extra[-1:])
        self.blocked = {r["inchikey"] for rows in self.rows.values() for r in rows}
        self.keys = {r["inchikey"] for r in self.train}
        self.splits_sha256 = self.pub_z_sha256 = "synthetic"
        self.stats = dict(z_mean=torch.zeros(1, 4, 16), z_std=torch.ones(1, 4, 16))
        atomic_save(self.stats, self.root / "latent_cache/latent_stats.pt")

    def _encode(self, model, ids):
        z = normalize(encode(model, ids, self.device, self.amp), self.stats).half()
        verify_z(z, len(ids), self.stats["z_mean"].shape[1:])
        return z

    def pub_z(self):
        if self.smoke:
            return self._encode(self.model(), [r["ids"] for r in self.rows["pubchem_train_no_D"]])
        if vae.digest(self.z_path) != self.pub_z_sha256:
            raise ValueError("PubChem z_norm changed")
        z = read_pt(self.z_path)
        verify_z(z, 120000, (32, 24))
        return z[self.pub_idx]

    def prepare(self):
        path = self.root / "data/m6/chem.pt"
        prov = dict(splits_sha256=self.splits_sha256, pub_z_sha256=self.pub_z_sha256,
                    stats_sha256="smoke" if self.smoke else LOCK["latent_cache/latent_stats.pt"],
                    stage1_sha256=self.lock["sha256"])
        if not path.exists():
            model = self.model()
            samples, _ = vae.encode_rows(self.tok, self.train, [], self.limit)
            train = self._encode(model, [r["ids"] for r in self.train])
            val = self._encode(model, [r["ids"] for r in self.val])
            counts = torch.tensor([len(v) for _, v in samples])
            views = train.new_zeros(len(train), 4, *train.shape[1:])
            flat = [ids for _, group in samples for ids in group]
            if flat:
                views[torch.arange(4) < counts[:, None]] = self._encode(model, flat)
            atomic_save(dict(train=train, val=val, counts=counts, views=views, provenance=prov), path)
        bundle = read_pt(path)
        if (bundle["provenance"] != prov or not torch.isfinite(bundle["views"]).all()
                or bundle["counts"].tolist() != [len(r["views"]) for r in self.train]):
            raise ValueError("Invalid M6 chemistry")
        for name, rows in (("train", self.train), ("val", self.val)):
            verify_z(bundle[name], len(rows), self.stats["z_mean"].shape[1:])
        return dict(bundle, stats=self.stats, provenance=dict(prov, chem_sha256=vae.digest(path)))

    def test_for_export(self):
        raise ValueError("M6-1: test sealed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    cfg = vae.load_config(vae.ROOT / "configs" / ("smoke_cpu.yaml" if args.smoke_test else "default_t4.yaml"))
    vae.set_seed(42)
    if args.smoke_test:
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(dir=vae.ROOT) as tmp:
            data = M6Data(Path(tmp), cfg, True)
            partition(data.train, data.rows["pubchem_train_no_D"], {r["inchikey"] for r in data.val},
                      retention=1, fold_chebi=1, fold_pubchem=1)
            data.prepare()
            data.pub_z()
    else:
        root = Path(os.environ["WORK_ROOT"])
        if shutil.disk_usage(root).free < 35 * 2**30:
            raise OSError("Require 35 GiB free at M6 setup")
        data = M6Data(root, cfg, build=True)
        print(json.dumps(data.prepare()["provenance"]), flush=True)


if __name__ == "__main__":
    main()
