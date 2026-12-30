"""M7-2 prompt-only towers. The frozen aligners are NOT the Deep text towers."""
import argparse
from pathlib import Path
import tempfile

import torch

from cache_latents_v3 import features, tokenizer_hash
from eval_onmanifold_rerank import reencode
from m6_fold_bank import digest_json
from m6_runtime import ALIGN, HYBRID, PINS, REPORT, V6, InferenceData, Runtime, read
from m7_fusion import attach_cosines, pool
from stage3 import emit, read_pt, vae
from train_align import Alignment
from train_hybrid_v3 import DataV3, HybridV3
from train_hybrid_v4 import data_v4, load_best
from train_hybrid_v4_clean import load_clean

ARCHIVES = dict(prior="stage7_m7_1", prior_dropped="stage7_m7_2_dropped", clean="stage7_m7_2_clean")
LEGACY = "7f9620d20fe90680ae4b87a85f14679fb063734fab2fe7f96b887aa2a306f075"
SELECTION = ("Max fixed (.25,1,.10) Exact + Morgan over independent widths 10 and 16; "
             "tie by Oracle@16 count, then fixed hits, then listed order. Prefix-8 is diagnostic.")


def generator_choice(panels):
    if set(panels) != set(ARCHIVES):
        raise ValueError("Require all three validation comparisons")
    stats = {}
    for name in ARCHIVES:
        row = panels[name]["banks"]
        options = []
        for width in (10, 16):
            scores = row[f"beam{width}"]["weighted"]
            options.append(dict(width=width, J=scores["exact_match"]+scores["morgan_fts"],
                                hits=scores["exact_count"], oracle16=row["beam16"]["oracle"]["exact_count"]))
        stats[name] = max(options, key=lambda x: (x["J"], x["hits"]))
    choice = max(stats, key=lambda k: tuple(stats[k][i] for i in ("J", "oracle16", "hits")))
    return dict(generator=choice, statistics=stats, criterion=SELECTION)


def archive(root, smoke=False):
    panels, hashes = {}, {}
    for name, run in ARCHIVES.items():
        folder = root/"runs"/run
        report = read(folder/"metrics.json")
        hashes[run+"/metrics.json"] = vae.digest(folder/"metrics.json")
        if not smoke and name == "prior" and hashes[run+"/metrics.json"] != LEGACY:
            raise ValueError("M7-1 comparator changed")
        val = panels[name] = report["val_512"]
        if (not report["complete"] or not report["validation_only"] or val["split"] != "val_len256"
                or val["count"] != (3 if smoke else 512) or val["length_penalty"] != .6
                or val.get("beam_prior_dropped", False) != (name != "prior")):
            raise ValueError("Changed validation panel: " + name)
        for w, suffix in ((10, ""), (16, "16")):
            file = f"val_512_beams{suffix}.pt"
            sha = vae.digest(folder/file)
            identity = read(folder/Path(file).with_suffix(".json"))
            if (sha != val["banks"][f"beam{w}"]["bank_sha256"] or sha != identity["sha256"]
                    or identity["identity"]["best_sha256"] != report["best_sha256"]
                    or identity["identity"].get("prior_dropped", False) != (name != "prior")):
                raise ValueError("Stale validation bank")
            hashes[run+"/"+file] = sha
    return panels, hashes


class Tower:
    # Share M6's hash-bound cursor, re-encoding and retrieval; no v1 verifier is loaded.
    bank = Runtime.bank
    chemicals = Runtime.chemicals

    def __init__(self, root, folder, name, workers, smoke):
        self.root, self.workers, self.smoke = root, workers, smoke
        self.folder = folder/name
        self.folder.mkdir(parents=True, exist_ok=True)
        if name == "m6":
            data = DataV3(root, True, "m5_v2") if smoke else InferenceData(root)
            if not smoke:
                data.dtype, _ = vae.resolve_amp_dtype("bf16", data.device)
                data.enabled = True
            h = HybridV3(data)
            if not smoke:
                state = read_pt(root/HYBRID)
                if state["config"] != data.cfg or state["extra"]["source"] != h.source:
                    raise ValueError("Changed M6-1B source")
                h.net.load_state_dict(state["model"])
            sha, stage2 = V6[HYBRID], PINS[ALIGN]
        else:
            data = data_v4(root, smoke)
            h, report = (load_clean if name == "clean" else load_best)(data)
            sha, stage2 = report["best_sha256"], "synthetic" if smoke else vae.digest(data.stage2)
        self.drop = name in ("prior_dropped", "clean")
        self.h, self.data = h, data
        h.net.eval().requires_grad_(False)
        self.align = Alignment(data)
        if not smoke:
            self.align.load_state_dict(read_pt(data.stage2)["model"])
        self.align.eval().requires_grad_(False)
        vocab = tokenizer_hash(self.align)
        if name == "m6" and not smoke and read(root/REPORT)["cache"]["tokenizer_sha256"] != vocab:
            raise ValueError("SciBERT vocabulary drift")
        data.proj = self.align.project.chem_proj
        # Match each branch's validation batch layout (B10: 32 vs 128).
        # Different KV slot budgets can change finite-precision beam ties.
        self.slots = 1280 if name == "m6" and not smoke else 320
        self.source = dict(generator=name, sha256=sha, alignment=stage2, source=h.source, tokenizer=vocab,
                           precision=str(data.dtype), slots=self.slots, drop=self.drop)

    def inputs(self, descriptions):
        tokens = self.align.tokenize([dict(description=text) for text in descriptions])
        text = torch.cat([x["e_text"] for x in features(self.align, self.data, tokens)])
        ds = dict(tokens=tokens, text=text)
        if not self.drop:
            ds["prior"] = self.h.predict(text)
        return ds

    def cosine(self, bank, ds):
        return reencode(self.data, bank["groups"], ds["text"].to(self.data.device), workers=self.workers)


class Generators:
    def __init__(self, root, folder, choice, workers=None, smoke=False):
        self.root, self.name, self.workers = root, choice, workers
        self.m7 = Tower(root, folder, choice, workers, smoke)
        self.m6 = Tower(root, folder, "m6", workers, smoke)
        self.source = dict(m7=self.m7.source, m6=self.m6.source)

    def validation(self, rows):
        desc = [r["description"] for r in rows]
        folder = self.root/"runs"/ARCHIVES[self.name]
        ds = self.m7.inputs(desc)
        if not self.m7.smoke:
            _, cached = self.m7.data.pooled("val_len256")
            if not torch.equal(ds["text"], cached[:len(rows)]):
                raise ValueError("v4 frozen text replay drift")
        banks = {}
        for width, suffix in ((10, ""), (16, "16")):
            b = banks[width] = read_pt(folder/f"val_512_beams{suffix}.pt")
            if (b["cids"] != [r["cid"] for r in rows] or b["identity"]["width"] != width
                    or b["identity"]["best_sha256"] != self.m7.source["sha256"]
                    or b["identity"]["source"] != self.m7.h.source):
                raise ValueError("Stale generator or validation ID drift")
        legacy = self.m6.inputs(desc)
        six, sha = self.m6.bank("val", legacy, 10)
        return banks, self.pooled(banks[10], six, ds, legacy), sha

    def pooled(self, ten, six, ds, legacy):
        bank = pool(ten, six, self.workers)
        return attach_cosines(bank, self.m7.cosine(bank, ds), self.m6.cosine(bank, legacy))

    def locked(self, name, descriptions, width, sha):
        if not sha or name not in ("chebi", "pcdes", "probes") or width not in (10, 16):
            raise ValueError("Expected a locked production rule")
        ds, legacy = self.m7.inputs(descriptions), self.m6.inputs(descriptions)
        hashes = {}
        draws = {}
        for w in sorted({1, width, 10}):
            draws[w], hashes[f"m7_{w}"] = self.m7.bank(name, ds, w, sha, drop=self.m7.drop)
        six, hashes["m6_10"] = self.m6.bank(name, legacy, 10, sha)
        dual = self.pooled(draws[10], six, ds, legacy)
        hashes["prompts"] = digest_json(descriptions)
        return draws[1], draws[width], dual, ds["text"], hashes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-test", action="store_true", required=True)
    p.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(dir=vae.ROOT) as directory, torch.no_grad():
        root = Path(directory)
        tower = Tower(root, root, "m6", None, True)
        b, sha = tower.bank("val", tower.inputs(["carbon", "oxygen"]), 10)
        emit(sha256=sha, rows=len(b["groups"]))
