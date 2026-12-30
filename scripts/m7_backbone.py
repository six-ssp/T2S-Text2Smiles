"""Prime the A800 mirror cache; pin every blob, then load strictly offline."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess

FULL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
ABSTRACT = FULL[:-len("-fulltext")]
SCI = "allenai/scibert_scivocab_uncased"
PINS = {
    FULL: ("e1354b7a3a09615f6aba48dfad4b7a613eef7062", "9d595d9c20feef7012f174efaaa5eb621910588e",
           "ad7bbb66376cfd6b2db3447192b034efe016337cbef135c35c411fd61b13c193"),
    ABSTRACT: ("d673b8835373c6fa116d6d8006b33d48734e305d", "9d65c8495e044c70ce1a30e2ae8e2f0b3738dbae",
               "d513412d396cecec5f67936ac871b4aaf1178dfb5193776e790fd2b28bba240c"),
    SCI: ("24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1", "8a2c6673dbaca55493a7449f60f0bf6c18a7e107",
          "e492944d88ac97dee6baa547671d3c526a3d067676883efb058311f4e5882e1a")
}


def files(model):
    _, vocab, weights = PINS[model]
    pins = {"vocab.txt": vocab, "pytorch_model.bin": weights}
    if model == SCI:
        pins["config.json"] = "e7e5a29ad0904cb11c014ce669b56d07c19997cf"
    else:
        pins.update({"config.json": "f8a8cd37533eee7ab2f72c09890b360824352953",
                     "tokenizer_config.json": "a661b1a138dac6dc5590367402d100765010ffd6"})
    return pins


def verify(path, pin):
    if len(pin) == 40:  # Git blob identity of non-LFS metadata
        content = path.read_bytes()
        got = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    else:
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                h.update(chunk)
        got = h.hexdigest()
    if got != pin:
        raise ValueError(f"Unexpected HF blob: {path}, got {got}")


def snapshot(root, model, fetch=False):
    rev = PINS[model][0]
    base = root/"hf_cache/hub"/("models--" + model.replace("/", "--"))
    dest, ref = base/"snapshots"/rev, base/"refs/main"
    if fetch:
        dest.mkdir(parents=True, exist_ok=True)
        ref.parent.mkdir(parents=True, exist_ok=True)
    for name, pin in files(model).items():
        path = dest/name
        if fetch and not path.exists():
            part = path.with_suffix(".part")
            for branch in (rev, "main"):
                url = f"https://hf-mirror.com/{model}/resolve/{branch}/{name}"
                ret = subprocess.run(["curl", "-fsSL", "--connect-timeout", "12", "--max-time", "300",
                                      "--retry", "2", "-o", str(part), url])
                if ret.returncode == 0:
                    verify(part, pin)
                    part.replace(path)
                    break
            else:
                raise ConnectionError(f"Mirror unavailable: {model}/{name}")
        verify(path, pin)
    if set(p.name for p in dest.iterdir()) != set(files(model)):
        raise ValueError("Unexpected files in text snapshot")
    if fetch and not ref.exists():
        ref.write_text(rev)
    if ref.read_text().strip() != rev:
        raise ValueError("Refusing to change existing HF main ref")
    return dict(text_model_name=model, text_model_revision=rev, weights_sha256=PINS[model][2])


def resolve(root, fetch=False):
    for model in PINS:
        try:
            return snapshot(root, model, fetch)
        except (FileNotFoundError, ConnectionError) as exc:
            if fetch:
                print(str(exc), flush=True)
    raise FileNotFoundError("Run m7_backbone.py first")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke-test", action="store_true")
    if p.parse_args().smoke_test:
        assert all(len(files(k)["pytorch_model.bin"]) == 64 for k in PINS)
    else:
        root = Path(os.environ["WORK_ROOT"])
        info = resolve(root, True)
        print(json.dumps(info), flush=True)
        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import AutoTokenizer, AutoModel
        name = info["text_model_name"]
        tok = AutoTokenizer.from_pretrained(name)
        net = AutoModel.from_pretrained(name)
        assert len(net.encoder.layer) == 12 and net.config.hidden_size == 768 and tok.pad_token_id == 0
        print(net(**tok("a chemical compound", return_tensors="pt")).pooler_output.shape)
