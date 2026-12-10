#!/bin/bash
#SBATCH --job-name=champs
# Every CHAMPS stage, see benchmarks/champs_eval/README.md. You run only
#   bash champs.sbatch submit <zeroshot K|merge K|preview|arms|score>
# which queues this same file in job mode with its .out/.err in $CHAMPS_DIR/logs.
# In job mode only [champs] lines (fd 3) reach the Slurm .out; everything else
# goes to logs/private_*.log with [CHAMPS-PRIVATE] on every line.

REQUIRED=(CHAMPS_DIR UW_CODE_DIR UW_URL UW_COMMIT UW_ENV CODA_ENV HF_HUB_CACHE WEIGHTS_DIR
          VLLM_IMAGE VLLM_TAG TIKTOKEN_DIR GPU_SBATCH CPU_SBATCH)

say_sh() { printf '[champs] %s %s: %s\n' "$(date +%T)" "$1" "$2" >&3; }
refuse() { say_sh "${CHAMPS_STAGE:-champs}" "REFUSED $1"; exit 1; }

load_config() {
    local cfg="${CHAMPS_CONFIG:-$HOME/.champs_config.sh}" name
    [ -f "$cfg" ] || refuse "no config file (CHAMPS_CONFIG or ~/.champs_config.sh)"
    # shellcheck source=/dev/null
    source "$cfg"
    for name in "${REQUIRED[@]}"; do
        [ -n "${!name:-}" ] || refuse "the config does not set $name"
    done
    NUM_SHARDS="${NUM_SHARDS:-4}" ARMS="${ARMS:-tog,rerank_no_kg}" ARM_PHASES="${ARM_PHASES:-3,5}"
    [[ "$NUM_SHARDS" =~ ^[1-9][0-9]*$ ]] || refuse "NUM_SHARDS must be a positive integer"
}

check_dir() {
    [ -n "$(find "$CHAMPS_DIR" -maxdepth 0 -type d -user "$(id -u)" -perm 700 2> /dev/null)" ] \
        || refuse "CHAMPS_DIR must be a directory you own with mode 700"
}

tag() { awk -v p='[CHAMPS-PRIVATE] ' 'BEGIN{RS="[\r\n]"}{print p $0; fflush()}' >> "$1"; }

# fds 1 and 2 become a FIFO read by the tagger; fd 3 keeps the console. A named
# FIFO rather than >(...): bash 3.2 cannot wait for a process substitution.
private_io() {
    local fifo="$CHAMPS_DIR/tmp/tag_$$.fifo"
    mkdir -m 700 -p "$CHAMPS_DIR/tmp" "$(dirname "$1")"
    rm -f "$fifo"
    mkfifo -m 600 "$fifo"
    tag "$1" < "$fifo" > /dev/null 2>&1 3>&- &
    TAG_PID=$!
    exec 3>&1 1> "$fifo" 2>&1
    rm -f "$fifo"
}

cleanup() {
    if [ -n "${VLLM_PID:-}" ]; then
        kill "$VLLM_PID" 2> /dev/null || true
        wait "$VLLM_PID" 2> /dev/null || true
    fi
    exec 1>&- 2>&-
    wait "$TAG_PID" 2> /dev/null || true
}

submit() {  # submit STAGE PHASE [sbatch args]; prints the job ID
    local stage="$1" phase="$2" res id
    shift 2
    if [ "$stage" = zeroshot ] || [ "$stage" = arms ]; then
        read -r -a res <<< "$GPU_SBATCH"
    else
        read -r -a res <<< "$CPU_SBATCH"
    fi
    id=$(sbatch --parsable --chdir="$CHAMPS_DIR/work" \
        --output="$CHAMPS_DIR/logs/%x_%A_%a.out" --error="$CHAMPS_DIR/logs/%x_%A_%a.err" \
        --job-name="champs_$stage" \
        --export="ALL,CHAMPS_STAGE=$stage,CHAMPS_PHASE=$phase,CHAMPS_REPO=$REPO,CHAMPS_CONFIG=$CONFIG" \
        "${res[@]}" "$@" "$REPO/benchmarks/champs_eval/explorer/champs.sbatch")
    echo "${id%%;*}"
}

# On a shared node another process can grab the freed port before vLLM binds it.
# Send no case unless the listener is VLLM_PID or under it (ss shows PIDs only for
# your own processes) and it refuses requests without the token.
check_listener() {  # check_listener PORT TOKEN
    local pid models
    kill -0 "$VLLM_PID" 2> /dev/null || refuse "vllm not ready"
    pid=$(ss -Hltnp "sport = :$1" | grep -o 'pid=[0-9]*' | head -n 1 | cut -d= -f2) || pid=
    while [ -n "$pid" ] && [ "$pid" != "$VLLM_PID" ] && [ "$pid" -gt 1 ]; do
        pid=$(ps -o ppid= -p "$pid" | tr -d ' ') || pid=
    done
    [ "$pid" = "$VLLM_PID" ] || refuse "the vllm port is not held by this job's vllm"
    [ "$(curl -s -o /dev/null -w '%{http_code}' --noproxy '*' "http://127.0.0.1:$1/v1/models")" = 401 ] \
        || refuse "vllm answers without the token"
    # printf is a builtin, so the token reaches curl on stdin, never on argv
    models=$(printf 'header = "Authorization: Bearer %s"\n' "$2" \
        | curl -sf -K - --noproxy '*' "http://127.0.0.1:$1/v1/models") || models=
    case "$models" in *'"gpt-oss-120b"'*) ;; *) refuse "vllm does not serve gpt-oss-120b" ;; esac
}

serve_vllm() {
    local port token name i
    port=$("$CODA_ENV/bin/python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    token=$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')
    # The token goes in the container's environment, never on the command line (ps shows it)
    export APPTAINERENV_VLLM_API_KEY="$token" APPTAINERENV_TIKTOKEN_ENCODINGS_BASE=/tiktoken
    for name in HF_HUB_OFFLINE TRANSFORMERS_OFFLINE VLLM_NO_USAGE_STATS DO_NOT_TRACK \
            VLLM_SYSTEM_START_DATE VLLM_CACHE_ROOT TRITON_CACHE_DIR XDG_CACHE_HOME TMPDIR; do
        export "APPTAINERENV_$name=${!name}"
    done
    # WEIGHTS_DIR is an HF snapshot whose files link to ../../blobs, so bind the
    # model's whole cache folder and serve the snapshot inside it
    [ "$(basename "$WEIGHTS_DIR")" = b5c939de8f754692c1647ca79fbf85e8c1e70f8a ] \
        && [ -f "$WEIGHTS_DIR/config.json" ] || refuse "WEIGHTS_DIR is not the pinned snapshot"
    # v0.32.0-cu129 ships a CUDA 13 torchcodec (vllm#63121), and vllm/multimodal/media/audio.py
    # catches its ImportError but not the OSError it raises (fixed after v0.32.0, vllm#61090).
    # Text-only serving needs no torchcodec, so a stub that raises ImportError stands in for it.
    mkdir -p "$C/tc_stub/torchcodec"
    printf 'raise ImportError("torchcodec disabled, see vllm#63121")\n' > "$C/tc_stub/torchcodec/__init__.py"
    apptainer exec --nv --cleanenv --home "$C/home" \
        --bind "$(cd "$WEIGHTS_DIR/../.." && pwd -P):/model:ro,$TIKTOKEN_DIR:/tiktoken:ro,$C" \
        --bind "$C/tc_stub/torchcodec:/usr/local/lib/python3.12/dist-packages/torchcodec:ro" \
        "$VLLM_IMAGE" vllm serve "/model/snapshots/$(basename "$WEIGHTS_DIR")" \
        --served-model-name gpt-oss-120b --host 127.0.0.1 --port "$port" \
        --disable-uvicorn-access-log 3>&- &
    VLLM_PID=$!
    for ((i = 0; i < 360; i++)); do
        curl -sf --noproxy '*' "http://127.0.0.1:$port/health" > /dev/null && break
        kill -0 "$VLLM_PID" 2> /dev/null || refuse "vllm not ready"
        sleep 5
    done
    [ "$i" -lt 360 ] || refuse "vllm not ready"
    check_listener "$port" "$token"
    export CHAMPS_LLM_BASE_URL="http://127.0.0.1:$port/v1" CHAMPS_LLM_TOKEN="$token" \
        CHAMPS_LLM_MODEL=gpt-oss-120b
}

[[ "${BASH_SOURCE[0]}" != "$0" ]] && return 0

exec 3>&1
if [ "${1:-}" = submit ]; then
    set -euo pipefail
    REPO=$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/../../.." && pwd)
    CONFIG=$(realpath "${CHAMPS_CONFIG:-$HOME/.champs_config.sh}" 2> /dev/null) || refuse "no config file"
    load_config
    check_dir
    case "$REPO$CONFIG" in *,*) refuse "the repo and config paths must not contain commas" ;; esac
    mkdir -m 700 -p "$CHAMPS_DIR"/{logs,work,tmp,cache,runs}
    case "${2:-} ${3:-}" in
        "zeroshot "[1-5])
            id=$(submit zeroshot "$3" --array=0-$((NUM_SHARDS - 1)))
            echo "$id"
            submit merge "$3" --dependency=afterok:"$id" ;;
        "merge "[1-5]) submit merge "$3" ;;
        "preview " | "arms " | "score " | "plant ") submit "$2" 0 ;;
        *) refuse "usage: champs.sbatch submit <zeroshot K|merge K|preview|arms|score|plant>" ;;
    esac
    exit 0
fi

# Job mode
set -Eeuo pipefail
load_config
umask 077
ulimit -c 0
[ -n "${CHAMPS_STAGE:-}" ] && [ -n "${CHAMPS_REPO:-}" ] && [ -n "${SLURM_JOB_ID:-}" ] \
    || refuse "submit this with: bash champs.sbatch submit ..."
case "$CHAMPS_STAGE" in
    zeroshot | merge | plant) PY="$UW_ENV/bin/python" ;;
    arms | preview | score) PY="$CODA_ENV/bin/python" ;;
    *) refuse "unknown stage" ;;
esac
LOG="$CHAMPS_DIR/logs/private_${CHAMPS_STAGE}_${SLURM_JOB_ID}${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}.log"
check_dir
if [ -e "/proc/$$/fd/1" ]; then
    case "$(readlink -f "/proc/$$/fd/1")" in
        "$(readlink -f "$CHAMPS_DIR")/logs/"*) ;;
        *) refuse "the Slurm output is not in CHAMPS_DIR/logs (use submit mode)" ;;
    esac
fi
private_io "$LOG"
trap 'say_sh "$CHAMPS_STAGE" "exit=$? line=$LINENO"' ERR
trap cleanup EXIT
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
C="$CHAMPS_DIR/cache"
mkdir -p "$C"/{tmp,xdg,hf,triton,vllm,apptainer,home}
# PYTORCH_CUDA_ALLOC_CONF as in UW's README.md:59. VLLM_SYSTEM_START_DATE gives the arms the
# zero-shot's gpt-oss date line (guard.HARMONY_DATE, UW's 2026-07-26 runs).
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_SYSTEM_START_DATE=2026-07-26 \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 \
    TMPDIR="$C/tmp" XDG_CACHE_HOME="$C/xdg" HF_HOME="$C/hf" TRITON_CACHE_DIR="$C/triton" \
    VLLM_CACHE_ROOT="$C/vllm" APPTAINER_CACHEDIR="$C/apptainer" \
    HF_HUB_CACHE CHAMPS_DIR UW_CODE_DIR PYTHONPATH="$CHAMPS_REPO/benchmarks"
CHAMPS_COMMIT=$(git -C "$CHAMPS_REPO" rev-parse HEAD)
export CHAMPS_COMMIT
"$PY" -m champs_eval.guard

case "$CHAMPS_STAGE" in
    zeroshot)
        "$PY" -m champs_eval.uw_run shard --phase "$CHAMPS_PHASE" --shard "$SLURM_ARRAY_TASK_ID" \
            --num-shards "$NUM_SHARDS"
        sleep 2  # let the tagger drain the FIFO before counting
        say_sh zeroshot "uw_warn=$(grep -c '\[WARN\]' "$LOG" || true)" ;;
    merge) "$PY" -m champs_eval.uw_run merge --phase "$CHAMPS_PHASE" --num-shards "$NUM_SHARDS" ;;
    arms)
        serve_vllm
        "$PY" -m champs_eval.arms --arms "$ARMS" --phases "$ARM_PHASES" ;;
    preview) "$PY" -m champs_eval.score --preview ;;
    plant) "$PY" -m champs_eval.synthetic.plant --phases "$ARM_PHASES" ;;  # synthetic only
    score)
        "$PY" -m champs_eval.score
        found=0
        for f in "$CHAMPS_DIR/export/champs_metrics.json" "$CHAMPS_DIR/export/champs_metrics_synthetic.json"; do
            [ -f "$f" ] || continue
            found=1
            "$PY" -I "$CHAMPS_REPO/benchmarks/champs_eval/validate_export.py" --check "$f" \
                || refuse "the export failed validate_export.py --check"
        done
        [ "$found" = 1 ] || refuse "no export file was written"
        say_sh score "validator=pass" ;;
esac
