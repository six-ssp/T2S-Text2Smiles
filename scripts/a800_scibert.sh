#!/usr/bin/env bash
# Prime only the three original SciBERT blobs on the mirror; validate before use.
set -euo pipefail
source scripts/a800_env.sh
mkdir -p "$SCIBERT_PATH" "$SCIBERT_PATH/../../refs"
cd "$SCIBERT_PATH"
fetch() {
  local name=$1 hash=$2
  if [[ ! -f $name ]]; then
    curl --fail -LsS --retry 5 --retry-all-errors --connect-timeout 15 --max-time 360 \
      "$HF_ENDPOINT/allenai/scibert_scivocab_uncased/resolve/main/$name" -o "$name.part"
    mv "$name.part" "$name"
  fi
  if [[ ${#hash} == 40 ]]; then
    [[ $(git hash-object "$name") == "$hash" ]]
  else
    echo "$hash  $name" | sha256sum -c -
  fi
  sha256sum "$name"
}
fetch config.json e7e5a29ad0904cb11c014ce669b56d07c19997cf
fetch vocab.txt 8a2c6673dbaca55493a7449f60f0bf6c18a7e107
fetch pytorch_model.bin e492944d88ac97dee6baa547671d3c526a3d067676883efb058311f4e5882e1a
printf %s "${SCIBERT_PATH##*/}" >../../refs/main
HF_HUB_OFFLINE=1 python -c 'from transformers import AutoTokenizer, AutoModel
n="allenai/scibert_scivocab_uncased"
print(AutoTokenizer.from_pretrained(n)("A test."))
print(AutoModel.from_pretrained(n,add_pooling_layer=False).config.hidden_size)'
