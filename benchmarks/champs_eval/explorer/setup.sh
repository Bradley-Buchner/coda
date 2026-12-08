#!/bin/bash
#SBATCH --job-name=champs_setup
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
# One-time CHAMPS setup; touches no case data and is safe to rerun. From the
# clone's root: `sbatch benchmarks/champs_eval/explorer/setup.sh` (or bash).
# Needs Python 3.11 on PATH and the config file (see README.md). Downloads use
# whatever proxy your own environment sets.
set -euo pipefail

refuse() { echo "REFUSED $1"; exit 1; }
cfg="${CHAMPS_CONFIG:-$HOME/.champs_config.sh}"
[ -f "$cfg" ] || refuse "no config file (CHAMPS_CONFIG or ~/.champs_config.sh)"
# shellcheck source=/dev/null
source "$cfg"
for name in CHAMPS_DIR UW_CODE_DIR UW_URL UW_COMMIT UW_ENV CODA_ENV HF_HUB_CACHE VLLM_IMAGE \
        VLLM_TAG TIKTOKEN_DIR; do
    [ -n "${!name:-}" ] || refuse "the config does not set $name"
done
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/../../.." && pwd)}"
[ -f "$REPO/benchmarks/champs_eval/guard.py" ] || refuse "run this from the clone's root"
case "$(realpath -m "$CHAMPS_DIR")/" in "$(pwd -P)"/*) refuse "CHAMPS_DIR must not be under the current folder" ;; esac
tmp=""
trap '[ -z "$tmp" ] || rm -rf "$tmp"' EXIT

echo "== 1/8 UW code (code paths only, from a blob-less clone)"
if [ ! -d "$UW_CODE_DIR" ]; then
    tmp=$(mktemp -d)
    git clone --quiet --filter=blob:none --no-checkout "$UW_URL" "$tmp/uw"
    rm -rf "$UW_CODE_DIR.part" && mkdir -p "$UW_CODE_DIR.part"
    git -C "$tmp/uw" archive "$UW_COMMIT" LICENSE README.md LLM-analysis \
        statsML-analysis/requirements-frozen.txt statsML-analysis/run/paper | tar -x -C "$UW_CODE_DIR.part"
    rm -rf "$tmp" && tmp=""
    if [ -n "$(find "$UW_CODE_DIR.part" \( -name .git -o -iname '*split*' \) -print -quit)" ]; then
        rm -rf "$UW_CODE_DIR.part"
        refuse "the UW code copy held a .git or a split file; deleted"
    fi
    mv "$UW_CODE_DIR.part" "$UW_CODE_DIR"
fi

echo "== 2/8 UW env"
if [ ! -f "$UW_ENV/.ok" ]; then
    rm -rf "$UW_ENV" && python3 -m venv "$UW_ENV"
    # --no-deps: UW's freeze is the exact set of installed versions, but it is not
    # resolvable (langchain-text-splitters 0.2.4 wants langchain-core<0.3; core is 1.2.7).
    # Install it as frozen rather than letting pip pick other versions.
    "$UW_ENV/bin/python" -m pip install --quiet --no-deps -r "$UW_CODE_DIR/LLM-analysis/requirements-freeze.txt"
    touch "$UW_ENV/.ok"
fi

echo "== 3/8 CODA env"
if [ ! -f "$CODA_ENV/.ok" ]; then
    rm -rf "$CODA_ENV" && python3 -m venv "$CODA_ENV"
    "$CODA_ENV/bin/python" -m pip install --quiet -e "$REPO" matplotlib
    touch "$CODA_ENV/.ok"
fi

echo "== 4/8 vLLM image"
if [ ! -f "$VLLM_IMAGE" ]; then
    export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$(dirname "$VLLM_IMAGE")/apptainer_cache}"
    rm -f "$VLLM_IMAGE.part"
    apptainer pull "$VLLM_IMAGE.part" "docker://vllm/vllm-openai:$VLLM_TAG"
    mv "$VLLM_IMAGE.part" "$VLLM_IMAGE"
fi

echo "== 5/8 weights (pinned revision) and triton_kernels"
REV=b5c939de8f754692c1647ca79fbf85e8c1e70f8a
snap="$HF_HUB_CACHE/models--openai--gpt-oss-120b/snapshots/$REV"
if [ ! -f "$snap/config.json" ] || [ ! -d "$HF_HUB_CACHE/models--kernels-community--triton_kernels" ]; then
    HF_HUB_CACHE="$HF_HUB_CACHE" "$UW_ENV/bin/python" -c 'import sys
from huggingface_hub import snapshot_download as get
get("openai/gpt-oss-120b", revision=sys.argv[1], ignore_patterns=["original/*", "metal/*"])
get("kernels-community/triton_kernels")' "$REV"
    chmod -R a-w "$HF_HUB_CACHE/models--openai--gpt-oss-120b"
fi
[ -f "$snap/config.json" ] || refuse "the weights snapshot has no config.json"
echo "WEIGHTS_DIR=$snap"

echo "== 6/8 tiktoken files"
mkdir -p "$TIKTOKEN_DIR"
for name in o200k_base cl100k_base; do
    file="$TIKTOKEN_DIR/$name.tiktoken"
    [ -s "$file" ] || { curl -fL --retry 3 --retry-all-errors -o "$file.part" \
        "https://openaipublic.blob.core.windows.net/encodings/$name.tiktoken" && mv "$file.part" "$file"; }
done

echo "== 7/8 KG files (Git LFS: run 'git lfs pull' if this fails)"
for name in acme_edges icd10_nodes icd10_edges icd11_nodes icd11_edges who_va_nodes \
        who_va_edges probbase_nodes probbase_edges; do
    gzip -t "$REPO/kg/$name.tsv.gz" || refuse "kg/$name.tsv.gz is missing or a Git LFS pointer"
done

echo "== 8/8 smoke imports"
"$UW_ENV/bin/python" -c 'import sys; sys.path.insert(0, sys.argv[1]); import run_pipeline' \
    "$UW_CODE_DIR/LLM-analysis/src"  # pulls in agents.py (langgraph), torch and transformers
"$CODA_ENV/bin/python" -c 'import coda, matplotlib'
echo "Setup finished. Put the WEIGHTS_DIR line above into your config."
