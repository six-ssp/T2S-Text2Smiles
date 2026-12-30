"""Pinned, bounded, data-only inputs for M7-1. Download on the A800 SSD only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


MIRROR = "https://hf-mirror.com"
SOURCES = {
    "pubchem_sft": (
        "IDEA-AI4S/PubChemSFT", "3f6681c92643a9e7db15df83651d485976f98bee",
        "all_clean.json", 118780181, "fd47ea7412a4ba427ef7395b8b3ae91522704e1f618fb1b0ff6e3f8634d049fe"),
    "mol_instructions": (
        "zjunlp/Mol-Instructions", "66da41958866dfce072595017aaf460bb290c19b",
        "data/Molecule-oriented_Instructions.zip", 73164045,
        "2c3d875bb9f1d7ce3aaec3377dca555dfff98fe598c8e946d5d8f41ca28faf1a"),
    "cid_smiles": (
        "chao1224/MoleculeSTM", "ff2de71fa6bb0533d5e740db6d88a0442a0d38e8",
        "PubChemSTM_data/raw/CID2SMILES.csv", 19314983,
        "47fbf2cf60b515baec2a97c689742f79da1d62ca617992ce775cd0d13eb180e3"),
    "zinc": (
        "bisectgroup/ZINC_250k", "e8e1faf128cdc9d19f97db67e667c5a532b1a3a7",
        "250k_rndm_zinc_drugs_clean_3.csv", 22606589,
        "35e3f1a52b1badc0697e373d73a18ad773f415936ff992f4c6baa2e067b3e6ae"),
}


def emit(**obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def workspace():
    root = Path(os.environ["WORK_ROOT"]).resolve()
    if (root != Path("/root/autodl-tmp/t2s_work") or
            os.environ.get("HF_ENDPOINT") != MIRROR or shutil.disk_usage(root).free < 27 * 2**30):
        raise OSError("Require A800 data disk, >=27 GiB free and scripts/a800_env.sh")
    output = (root / "data/m7_corpus").resolve()
    if output != root / "data/m7_corpus":
        raise ValueError("M7 output redirected")
    output.mkdir(parents=True, exist_ok=True)
    return root, output


def metadata(name):
    repo, revision, path, size, sha = SOURCES[name]
    return dict(repository=repo, revision=revision, path=path, bytes=size, sha256=sha,
                url=f"{MIRROR}/datasets/{repo}/resolve/{revision}/{path}")


def fetch(out):
    import requests

    folder = out / "raw"
    folder.mkdir(exist_ok=True)

    def download(name):
        m = metadata(name)
        path = folder / Path(m["path"]).name
        partial = path.with_suffix(path.suffix + ".partial")
        if not path.exists():
            for attempt in range(3):
                try:
                    with requests.get(m["url"], stream=True, timeout=(15, 90)) as response:
                        response.raise_for_status()
                        with partial.open("wb") as stream:
                            for chunk in response.iter_content(2**20):
                                if stream.tell() + len(chunk) > m["bytes"]:
                                    raise ValueError("Unexpected source size: " + name)
                                stream.write(chunk)
                    if partial.stat().st_size != m["bytes"]:
                        raise OSError("Source truncated: " + name)
                    if hashlib.sha256(partial.read_bytes()).hexdigest() != m["sha256"]:
                        raise ValueError("Source digest mismatch: " + name)
                    partial.replace(path)
                    break
                except (requests.RequestException, OSError) as exc:
                    emit(source=name, attempt=attempt+1, error=type(exc).__name__)
                    if attempt == 2:
                        raise
                    time.sleep(3 * (attempt+1))
        if hashlib.sha256(path.read_bytes()).hexdigest() != m["sha256"]:
            raise ValueError("Cached source changed: " + name)
        emit(source=name, verified=m["sha256"], bytes=m["bytes"])
        return name, path

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(download, SOURCES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        for key in SOURCES:
            info = metadata(key)
            assert len(info["revision"]) == 40 and len(info["sha256"]) == 64
    else:
        fetch(workspace()[1])
