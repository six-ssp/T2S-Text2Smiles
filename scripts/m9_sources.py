"""Byte-pinned, data-only mirror sources. No dataset builder or model code execution."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from m7_sources import MIRROR, SOURCES as M7
from m9_data import CORPUS, RUN, sha, space, write_json

PUB = "hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC"
SOURCES = {
    "iupac": (PUB, "d4240af10be3a99139ae33e240afcd1807dcb52d", "data/shard_001.parquet",
              168362862, "b0bf7e091bf045042270dacad7a7717170b4196bd16d294f488528be8fb173d9"),
    "lpm24": ("language-plus-molecules/LPM-24_train", "cdb3de580e20e3f393815c906c36a7fe468afbd2",
              "data/split_train-00000-of-00001.parquet", 10420164,
              "b3f9b7561fa3e4b9ae3fa3e61a14440c53e184f82a04477470993e23edcd32aa"),
    **M7,
}
# Alternative metadata-only probes; the selected PubChem shard has both CID and isomeric SMILES.
ALTERNATIVES = ["haydn-jones/PubChem_IUPAC", "BASF-AI/PubChem-Raw", "OpenChem/PubChem"]


def fetch(root):
    import requests

    if os.environ.get("HF_ENDPOINT") != MIRROR:
        raise ValueError("Expected hf-mirror.com")
    space(root, 3)
    raw = root / CORPUS / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (root / RUN).mkdir(parents=True, exist_ok=True)

    def probe(repo):
        try:
            r = requests.get(f"{MIRROR}/api/datasets/{repo}?blobs=true", timeout=(8, 15))
            return dict(repository=repo, http=r.status_code, status="alternative_not_used" if r.ok
                        else "unavailable", revision=r.json().get("sha") if r.ok else None)
        except (ValueError, requests.RequestException) as e:
            return dict(repository=repo, status=type(e).__name__)

    def get(item):
        name, (repo, rev, rel, size, pin) = item
        meta = dict(repository=repo, revision=rev, path=rel, bytes=size, sha256=pin)
        if name in M7:
            path = root / "data/m7_corpus/raw" / Path(rel).name
        else:
            path = raw / Path(rel).name
        if path.exists():
            if path.stat().st_size != size or sha(path) != pin:
                raise ValueError("Archive digest mismatch: " + name)
            return name, dict(meta, status="verified_local")
        if name in M7:
            raise FileNotFoundError(path)
        tmp = path.with_suffix(".part")
        attempts = []
        for branch in (rev, "main"):
            url = f"{MIRROR}/datasets/{repo}/resolve/{branch}/{rel}"
            try:
                with requests.get(url, stream=True, timeout=(15, 75)) as r:
                    attempts.append(dict(branch=branch, http=r.status_code))
                    r.raise_for_status()
                    with tmp.open("wb") as out:
                        for chunk in r.iter_content(1 << 20):
                            if out.tell() + len(chunk) > size:
                                raise ValueError("oversize")
                            out.write(chunk)
                if tmp.stat().st_size != size or sha(tmp) != pin:
                    raise ValueError("digest mismatch")
                tmp.replace(path)
                return name, dict(meta, status="verified_download", attempts=attempts)
            except (requests.RequestException, ValueError) as e:
                attempts.append(dict(error=type(e).__name__))
        return name, dict(meta, status="unavailable_or_corrupt", attempts=attempts)

    with ThreadPoolExecutor(6) as pool:
        found = dict(pool.map(get, SOURCES.items()))
        found.update(zip(ALTERNATIVES, pool.map(probe, ALTERNATIVES)))
    write_json(root / RUN / "sources.json", found)
    print(json.dumps(found), flush=True)
    if not found["iupac"]["status"].startswith("verified"):
        raise ConnectionError("No verified IUPAC shard")
    return found


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-test", action="store_true")
    if p.parse_args().smoke_test:
        assert all(len(r) == 40 and len(h) == 64 for _, r, _, _, h in SOURCES.values())
    else:
        fetch(Path(os.environ["WORK_ROOT"]))
