"""Molecule tokenizers supporting both SMILES (regex) and SELFIES bracket tokens."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Iterable, List, Sequence

if TYPE_CHECKING:
    import torch

# Standard Schwaller SMILES regex pattern (covers brackets, 2-letter atoms, rings, stereo).
SMILES_REGEX = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)
SELFIES_REGEX = re.compile(r"\[[^\]]+\]|\.")

SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")


class MoleculeTokenizer:
    """Lightweight deterministic tokenizer for SMILES or SELFIES sequences."""

    def __init__(self, mode: str = "selfies", vocab: Dict[str, int] | None = None) -> None:
        mode_l = mode.lower().strip()
        if mode_l not in {"smiles", "selfies"}:
            raise ValueError(f"Tokenizer mode must be 'smiles' or 'selfies', got {mode!r}")
        self.mode = mode_l
        if vocab is None:
            self.token_to_id: Dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        else:
            self.token_to_id = dict(vocab)
        self.id_to_token: Dict[int, str] = {idx: tok for tok, idx in self.token_to_id.items()}

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def tokenize(self, text: str) -> List[str]:
        pattern = SELFIES_REGEX if self.mode == "selfies" else SMILES_REGEX
        return pattern.findall(text.strip())

    def fit(self, corpus: Iterable[str], min_freq: int = 1) -> "MoleculeTokenizer":
        counts: Counter[str] = Counter()
        for seq in corpus:
            counts.update(self.tokenize(seq))
        for tok, freq in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if freq >= min_freq and tok not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[tok] = idx
                self.id_to_token[idx] = tok
        return self

    def encode(self, text: str, max_len: int = 128, add_special_tokens: bool = True) -> List[int]:
        tokens = self.tokenize(text)
        ids = [self.token_to_id.get(t, self.unk_id) for t in tokens]
        if add_special_tokens:
            ids = [self.bos_id] + ids[: max(0, max_len - 2)] + [self.eos_id]
        else:
            ids = ids[:max_len]
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out: List[str] = []
        for idx in ids:
            i = int(idx)
            if i == self.eos_id and skip_special_tokens:
                break
            if skip_special_tokens and i in {self.pad_id, self.bos_id}:
                continue
            out.append(self.id_to_token.get(i, ""))
        return "".join(out)

    def batch_encode(self, texts: Sequence[str], max_len: int = 128) -> torch.Tensor:
        import torch

        encoded = [self.encode(t, max_len=max_len, add_special_tokens=True) for t in texts]
        batch_max = max((len(x) for x in encoded), default=2)
        tensor = torch.full((len(encoded), batch_max), self.pad_id, dtype=torch.long)
        for row, seq in enumerate(encoded):
            tensor[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return tensor

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"mode": self.mode, "token_to_id": self.token_to_id}
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "MoleculeTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(mode=payload["mode"], vocab=payload["token_to_id"])
