#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# The Apple model license covers noncommercial research.
# https://github.com/apple-aiml-research/ml-sharp/blob/main/LICENSE_MODEL
source_dir=.tools/ml-sharp
venv_dir=.tools/sharp-venv
commit=aed6527499ef91cba3b54c18d49a870f25947190
mkdir -p .tools work/sharp
if [[ ! -d "$source_dir/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/apple-aiml-research/ml-sharp.git "$source_dir"
fi
git -C "$source_dir" checkout --detach "$commit"
if [[ ! -x "$venv_dir/bin/python" ]]; then
  uv venv --python 3.13 "$venv_dir"
fi
(cd "$source_dir" && uv pip install --python ../sharp-venv/bin/python -r requirements.txt)

asset=sharp_2572gikvuh.pt
url="https://ml-site.cdn-apple.com/models/sharp/$asset"
checksum=94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d
cd work/sharp
verify() { echo "$checksum  $1" | shasum -a 256 --check --status; }
if [[ -f "$asset" ]] && verify "$asset"; then
  exit 0
fi
if ! curl -fL --retry 3 --continue-at - -o "$asset.part" "$url" || ! verify "$asset.part"; then
  curl -fL --retry 3 -o "$asset.part" "$url"
  verify "$asset.part"
fi
mv "$asset.part" "$asset"
