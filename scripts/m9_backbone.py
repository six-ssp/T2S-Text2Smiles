"""Prime and verify the pinned, abstract-only BiomedBERT-large. Train offline."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from threading import Event, Lock
import time

import requests

from m7_backbone import FULL, snapshot, verify
from m9_data import RUN, space, write_json

LARGE = "microsoft/BiomedNLP-BiomedBERT-large-uncased-abstract"
REV = "f18ff5ec008285849e7c467b2618262b0def6238"
WEIGHTS = "pytorch_model.bin"
SIZE = 1344995087
PINS = {
    "pytorch_model.bin": "2d7a3e00619bab3b5c9a9d04dc173c6197becd5a53a253999ded7ed742ba2419",
    "config.json": "50f4bae6ad3fa81554734a63857bb99df7ce0b26",
    "vocab.txt": "9d65c8495e044c70ce1a30e2ae8e2f0b3738dbae",
    "tokenizer_config.json": "668b232522f5e6d6d04c49785bd81eb9f8474d4d",
}


def _ranged(url, part, path, pin, size, *, get=requests.get, chunk=8 << 20,
            workers=16, attempts=8, reserve=None):
    """Single staging file, disjoint writes, fsync before atomic resume journal."""
    journal = part.with_suffix(".progress.json")
    spans = [(i, min(size, i + chunk)) for i in range(0, size, chunk)]
    identity = dict(bytes=size, sha256=pin, chunk=chunk)
    if journal.exists():
        state = json.loads(journal.read_bytes())
        offsets = state["offsets"]
        if (state["identity"] != identity or len(offsets) != len(spans)
                or not part.exists() or part.stat().st_size > size
                or any(not a <= pos <= b or (pos > a and pos > part.stat().st_size)
                       for (a, b), pos in zip(spans, offsets))):
            raise ValueError("Invalid BiomedBERT range journal")
    else:
        # The historical curl .part, if present, is a contiguous prefix.
        # Always write a journal before creating any holes in the file.
        part.touch(exist_ok=True)
        prefix = part.stat().st_size
        if prefix > size:
            raise ValueError("Oversized BiomedBERT prefix")
        offsets = [max(a, min(prefix, b)) for a, b in spans]
        state = dict(identity=identity, offsets=offsets)
        write_json(journal, state)

    def received():
        return sum(pos-a for (a, _), pos in zip(spans, offsets))

    lock, stop = Lock(), Event()
    start = time.monotonic()
    initial = last = received()
    print(f"BiomedBERT-large: {workers} streams, resume={initial}/{size}", flush=True)

    def save(i, out):
        nonlocal last
        if out.tell() == offsets[i]:
            return
        out.flush()
        os.fsync(out.fileno())
        with lock:
            offsets[i] = out.tell()
            write_json(journal, state)
            n = received()
            if n == size or n - last >= 8 << 20:
                if reserve:
                    reserve(size-n)
                print(f"BiomedBERT-large: bytes={n}/{size} elapsed={time.monotonic()-start:.1f}s",
                      flush=True)
                last = n

    def stream(i):
        end = spans[i][1]
        if stop.is_set() or offsets[i] == end:
            return
        with part.open("r+b") as out:
            out.seek(offsets[i])
            for attempt in range(attempts):
                if stop.is_set():
                    return
                pos = out.tell()
                headers = {"Range": f"bytes={pos}-{end-1}", "Accept-Encoding": "identity"}
                try:
                    with get(url, headers=headers, stream=True, timeout=(15, 60)) as response:
                        expected = f"bytes {pos}-{end-1}/{size}"
                        if (response.status_code != 206 or response.headers.get("Content-Range") != expected
                                or response.headers.get("Content-Encoding", "identity") != "identity"):
                            raise requests.RequestException(f"HTTP {response.status_code}: bad Content-Range")
                        for block in response.iter_content(64 << 10):
                            if stop.is_set():
                                return
                            if out.tell() + len(block) > end:
                                raise ValueError("Oversized range response")
                            out.write(block)
                            if out.tell() - offsets[i] >= 1 << 20:
                                save(i, out)
                    if out.tell() != end:
                        raise requests.RequestException("Short range response")
                    return
                except requests.RequestException as exc:
                    if out.tell() == end:
                        return
                    detail = f"range {i}, offset {out.tell()}, {type(exc).__name__}"
                    if attempt + 1 == attempts:
                        raise ConnectionError("hf-mirror failed: " + detail) from None
                    print(f"BiomedBERT-large retry {attempt+1}: {detail}", flush=True)
                finally:
                    save(i, out)
                stop.wait(min(30, 2**attempt))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(stream, i) for i in range(len(spans))]
        try:
            for job in as_completed(jobs):
                job.result()
        finally:
            stop.set()
    if received() != size or part.stat().st_size != size:
        raise ValueError("Incomplete BiomedBERT range assembly")
    verify(part, pin)  # Streaming SHA-256 before exposing the file to transformers.
    part.replace(path)
    journal.unlink()


def _metadata(url, part, path, pin):
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(12, 45)) as response:
                response.raise_for_status()
                with part.open("wb") as out:
                    for data in response.iter_content(64 << 10):
                        if out.tell() + len(data) > 4 << 20:
                            raise ValueError("Oversized BiomedBERT metadata")
                        out.write(data)
            verify(part, pin)
            part.replace(path)
            return
        except requests.RequestException:
            if attempt < 3:
                time.sleep(2**attempt)
    raise ConnectionError(f"hf-mirror failed on {path.name}")


def large(root, fetch=False):
    base = root / "hf_cache/hub" / ("models--" + LARGE.replace("/", "--"))
    folder = base / "snapshots" / REV
    staging = base / "incomplete" / REV
    if fetch:
        space(root, 2)
        folder.mkdir(parents=True, exist_ok=True)
        staging.mkdir(parents=True, exist_ok=True)
    for name, pin in PINS.items():
        path = folder / name
        if fetch and not path.exists():
            part = staging / (name + ".part")
            old = path.with_suffix(".part")
            if old.exists():
                if part.exists():
                    raise ValueError("Ambiguous BiomedBERT partial downloads")
                old.replace(part)
            url = f"https://hf-mirror.com/{LARGE}/resolve/{REV}/{name}"
            try:
                if name == WEIGHTS:
                    _ranged(url, part, path, pin, SIZE, reserve=lambda n: space(root, n / 2**30))
                else:
                    _metadata(url, part, path, pin)
            except ConnectionError as exc:
                if (folder / WEIGHTS).exists() or (part.exists() and part.stat().st_size):
                    raise RuntimeError(f"{exc}; large snapshot partially downloaded, rerun to resume") from exc
                raise
        else:
            verify(path, pin)
    if set(p.name for p in folder.iterdir()) != set(PINS):
        raise ValueError("Unexpected files in BiomedBERT-large snapshot")
    return dict(text_model_name=LARGE, text_model_revision=REV, text_in_dim=1024,
                weights_sha256=PINS["pytorch_model.bin"])


def resolve(root):
    result = json.loads((root / RUN / "backbone.json").read_bytes())
    info = (large(root) if result["model"]["text_model_name"] == LARGE else
            dict(snapshot(root, FULL), text_in_dim=768))
    if info != result["model"] or (info["text_model_name"] != LARGE and not result["fallback_reason"]):
        raise ValueError("BiomedBERT pin mismatch")
    return info


def prime(root):
    space(root, 3)
    if os.environ.get("HF_ENDPOINT") != "https://hf-mirror.com":
        raise ValueError("Source scripts/a800_env.sh")
    path = root / RUN / "backbone.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _prime(root, path)


def _prime(root, path):
    reason = None
    if path.exists():
        info = resolve(root)
    else:
        try:
            info = large(root, True)
        except ConnectionError as exc:
            reason = str(exc)
            print(reason, flush=True)
            info = dict(snapshot(root, FULL, True), text_in_dim=768)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModel, AutoTokenizer
    kw = dict(revision=info["text_model_revision"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(info["text_model_name"], **kw)
    net = AutoModel.from_pretrained(info["text_model_name"], **kw).eval()
    depth = len(net.encoder.layer)
    if depth != (24 if info["text_in_dim"] == 1024 else 12) or tok.pad_token_id != 0:
        raise ValueError("Unexpected BiomedBERT configuration")
    output = net(**tok("a molecule with a hydroxy group", return_tensors="pt"))
    if output.last_hidden_state.size(-1) != info["text_in_dim"]:
        raise ValueError("Unexpected BiomedBERT width")
    if not path.exists():
        write_json(path, dict(model=info, layers=depth, parameters=sum(p.numel() for p in net.parameters()),
                              fallback_reason=reason))
    print(path.read_text(), flush=True)


def _smoke():
    """Offline: resume an old sequential prefix and an interrupted concurrent transfer."""
    import hashlib
    from tempfile import TemporaryDirectory
    from unittest.mock import MagicMock

    assert len(REV) == 40 and len(PINS[WEIGHTS]) == 64
    data = bytes(range(251))
    pin = hashlib.sha256(data).hexdigest()
    seen = []

    def get(url, headers, **kw):
        a, b = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        seen.append(a)
        response = MagicMock()
        response.__enter__.return_value = response
        response.status_code = 206
        response.headers = {"Content-Range": f"bytes {a}-{b}/{len(data)}"}
        response.iter_content.return_value = [data[a:a+5] if a == 9 else data[a:b+1]]
        return response

    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
        part, path = Path(tmp) / "test.part", Path(tmp) / "test.bin"
        part.write_bytes(data[:9])
        args = ("synthetic", part, path, pin, len(data))
        try:
            _ranged(*args, get=get, chunk=64, workers=2, attempts=1)
        except ConnectionError:
            assert not path.exists() and 9 in seen
        else:
            raise AssertionError("Short response must not publish weights")
        seen.clear()
        _ranged(*args, get=get, chunk=64, workers=2, attempts=1)
        assert 14 in seen and path.read_bytes() == data and list(Path(tmp).iterdir()) == [path]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    if parser.parse_args().smoke_test:
        _smoke()
    else:
        prime(Path(os.environ["WORK_ROOT"]))
