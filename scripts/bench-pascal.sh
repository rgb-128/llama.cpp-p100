#!/usr/bin/env bash
# Reproducible benchmark and zero-intelligence-loss KLD/PPL harness for llama.cpp-p100.
# Supports three modes:
#   bench : llama-bench prefill (pp512, pp2048) and decode (tg128)
#   mtp   : llama-server 4-prompt deterministic (temp=0) speculative decoding suite
#   kld   : llama-perplexity PPL & KL-divergence gate (Pascal fast paths ON vs OFF)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="bench"
MODEL=""
DRAFT=""
CORPUS=""
GPUS="0"
SPLIT="layer"
BUILD_DIR=""
SPEC_TYPE="draft-mtp"
DRAFT_MAX="4"
DRAFT_P_MIN="0.2"
CTX="4096"
CHUNKS="20"
REPS="3"
PORT="18089"
EXTRA_ARGS=()

usage() {
    cat <<'EOF'
Usage: ./scripts/bench-pascal.sh --mode bench|mtp|kld -m /path/to/model.gguf [options] [-- extra args]

Options:
  --mode bench|mtp|kld   Benchmark mode (default: bench)
  -m, --model PATH       GGUF model path (required)
  -d, --draft PATH       Optional draft GGUF (for --mode mtp)
  --corpus PATH          Text corpus file (for --mode kld; e.g. wikitext-2-raw/wiki.test.raw)
  --gpus 0|0,1|0,1,2,3   CUDA_VISIBLE_DEVICES list (default: 0)
  --split layer|tensor   Multi-GPU split mode (default: layer)
  --spec-type TYPE       Speculative type (default: draft-mtp)
  --draft-max N          Speculative draft width (default: 4)
  --draft-p-min F        Min draft probability (default: 0.2)
  -c, --ctx N            Context size (default: 4096)
  --chunks N             Number of 512-token chunks for --mode kld (default: 20)
  --reps N               Repetitions for --mode bench (default: 3)
  --port N               Temporary server port for --mode mtp (default: 18089)
  --build-dir DIR        Build directory (auto-detects build-p100 or build-sm61)
  -h, --help             Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)        MODE="${2:-}"; shift 2 ;;
        -m|--model)    MODEL="${2:-}"; shift 2 ;;
        -d|--draft)    DRAFT="${2:-}"; shift 2 ;;
        --corpus)      CORPUS="${2:-}"; shift 2 ;;
        --gpus)        GPUS="${2:-}"; shift 2 ;;
        --split)       SPLIT="${2:-}"; shift 2 ;;
        --spec-type)   SPEC_TYPE="${2:-}"; shift 2 ;;
        --draft-max)   DRAFT_MAX="${2:-}"; shift 2 ;;
        --draft-p-min) DRAFT_P_MIN="${2:-}"; shift 2 ;;
        -c|--ctx)      CTX="${2:-}"; shift 2 ;;
        --chunks)      CHUNKS="${2:-}"; shift 2 ;;
        --reps)        REPS="${2:-}"; shift 2 ;;
        --port)        PORT="${2:-}"; shift 2 ;;
        --build-dir)   BUILD_DIR="${2:-}"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        --)            shift; EXTRA_ARGS+=("$@"); break ;;
        *)             EXTRA_ARGS+=("$1"); shift ;;
    esac
done

if [[ -z "$MODEL" ]]; then
    echo "Error: -m /path/to/model.gguf is required." >&2
    usage
    exit 1
fi

if [[ -z "$BUILD_DIR" ]]; then
    if [[ -d "${SCRIPT_DIR}/build-p100/bin" ]]; then
        BUILD_DIR="${SCRIPT_DIR}/build-p100"
    elif [[ -d "${SCRIPT_DIR}/build-sm61/bin" ]]; then
        BUILD_DIR="${SCRIPT_DIR}/build-sm61"
    else
        echo "Error: build directory not found. Run ./install-pascal.sh first." >&2
        exit 1
    fi
fi

case "$MODE" in
    bench)
        BENCH_BIN="${BUILD_DIR}/bin/llama-bench"
        echo "[bench] model=$(basename "$MODEL") gpus=${GPUS} split=${SPLIT} reps=${REPS}"
        CUDA_VISIBLE_DEVICES="$GPUS" "$BENCH_BIN" \
            -m "$MODEL" -ngl 99 -sm "$SPLIT" -fa 1 -p 512,2048 -n 128 -r "$REPS" "${EXTRA_ARGS[@]}"
        ;;

    mtp)
        SERVER_BIN="${BUILD_DIR}/bin/llama-server"
        SRV_LOG="$(mktemp)"
        SPID=""
        cleanup() {
            if [[ -n "$SPID" ]]; then
                kill "$SPID" 2>/dev/null || true
                wait "$SPID" 2>/dev/null || true
            fi
            rm -f "$SRV_LOG"
        }
        trap cleanup EXIT

        SPEC_ARGS=()
        if [[ -n "$DRAFT" ]]; then
            SPEC_ARGS+=(-md "$DRAFT" --spec-type "$SPEC_TYPE" --spec-draft-n-max "$DRAFT_MAX" --spec-draft-p-min "$DRAFT_P_MIN")
        fi

        echo "[mtp] model=$(basename "$MODEL") draft=$(basename "${DRAFT:-none}") gpus=${GPUS} split=${SPLIT} n_max=${DRAFT_MAX}"
        CUDA_VISIBLE_DEVICES="$GPUS" "$SERVER_BIN" \
            -m "$MODEL" -ngl 99 -sm "$SPLIT" -fa on -c "$CTX" -np 1 \
            --host 127.0.0.1 --port "$PORT" --no-warmup \
            "${SPEC_ARGS[@]}" "${EXTRA_ARGS[@]}" >"$SRV_LOG" 2>&1 &
        SPID=$!

        READY=0
        for _ in $(seq 1 240); do
            if curl -sf "http://127.0.0.1:${PORT}/health" | grep -q '"ok"'; then
                READY=1
                break
            fi
            if ! kill -0 "$SPID" 2>/dev/null; then
                echo "[mtp] server exited early:" >&2
                tail -n 30 "$SRV_LOG" >&2
                exit 1
            fi
            sleep 1
        done
        if [[ "$READY" -ne 1 ]]; then
            echo "[mtp] server timed out waiting for /health" >&2
            tail -n 30 "$SRV_LOG" >&2
            exit 1
        fi

        python3 - "$PORT" <<'PY'
import hashlib, json, sys, urllib.request
port = sys.argv[1]
prompts = [
    ("code",  "Write a complete, well-commented Python implementation of an LRU cache using a doubly linked list and hash map, with O(1) get and put methods, plus unit tests."),
    ("math",  "Prove step by step that the sum of the first n odd positive integers equals n^2, first by mathematical induction and then via a geometric argument."),
    ("prose", "Explain how virtual memory, page tables, and TLBs work together in a modern x86-64 operating system, including what happens on a page fault."),
    ("edit",  "Refactor this Python class to add type annotations and docstrings without changing behavior:\n```python\nclass RingBuffer:\n    def __init__(self, cap):\n        self.cap = cap\n        self.buf = [None] * cap\n        self.head = 0\n        self.tail = 0\n        self.size = 0\n    def push(self, x):\n        if self.size == self.cap:\n            self.head = (self.head + 1) % self.cap\n        else:\n            self.size += 1\n        self.buf[self.tail] = x\n        self.tail = (self.tail + 1) % self.cap\n    def pop(self):\n        if self.size == 0:\n            raise IndexError('empty')\n        x = self.buf[self.head]\n        self.buf[self.head] = None\n        self.head = (self.head + 1) % self.cap\n        self.size -= 1\n        return x\n```"),
]
tot_tok = 0
tot_ms = 0.0
tot_dr = 0
tot_ac = 0
for name, p in prompts:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({
            "model": "bench",
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 256,
            "temperature": 0.0,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        d = json.loads(r.read().decode())
    t = d.get("timings", {})
    msg = d["choices"][0]["message"]
    txt = (msg.get("reasoning_content") or "") + "||" + (msg.get("content") or "")
    h = hashlib.md5(txt.encode()).hexdigest()[:8]
    n = t.get("predicted_n", 0)
    ms = t.get("predicted_ms", 1.0)
    dr = t.get("draft_n", 0)
    ac = t.get("draft_n_accepted", 0)
    tot_tok += n; tot_ms += ms; tot_dr += dr; tot_ac += ac
    extra = f" | acc={ac:3d}/{dr:3d} ({100.0*ac/max(1,dr):4.1f}%)" if dr else ""
    print(f"  [{name:5s}] {t.get('predicted_per_second', 0.0):6.2f} t/s | pp={t.get('prompt_per_second', 0.0):6.1f} t/s{extra} | md5={h}")
agg = tot_tok / (tot_ms / 1000.0) if tot_ms > 0 else 0.0
extra_agg = f" | acc={tot_ac}/{tot_dr} ({100.0*tot_ac/max(1,tot_dr):4.1f}%)" if tot_dr else ""
print(f"  [AGG  ] {agg:6.2f} t/s | n={tot_tok}{extra_agg}")
PY
        ;;

    kld)
        PPL_BIN="${BUILD_DIR}/bin/llama-perplexity"
        if [[ -z "$CORPUS" || ! -f "$CORPUS" ]]; then
            echo "Error: --corpus /path/to/text.txt is required for --mode kld." >&2
            exit 1
        fi
        BASE_LOGITS="$(mktemp --suffix=.kld)"
        trap 'rm -f "$BASE_LOGITS"' EXIT

        echo "[kld] Step 1/2: Reference baseline (all Pascal fast paths OFF) ..."
        CUDA_VISIBLE_DEVICES="$GPUS" \
            GGML_CUDA_P60_MEGA=0 GGML_CUDA_GP100_MMVQ=0 GGML_CUDA_P60_FAST_MV=0 \
            GGML_CUDA_GEMM_FOLD=0 GGML_CUDA_MMID_F16=0 GGML_CUDA_MMVQ_F16=0 \
            GGML_CUDA_ALLREDUCE=none \
            "$PPL_BIN" -m "$MODEL" -f "$CORPUS" -ngl 99 -sm "$SPLIT" -fa on \
            -c 512 --chunks "$CHUNKS" --kl-divergence-base "$BASE_LOGITS" "${EXTRA_ARGS[@]}"

        echo "[kld] Step 2/2: Default llama.cpp-p100 (all Pascal fast paths ON) vs baseline ..."
        CUDA_VISIBLE_DEVICES="$GPUS" \
            "$PPL_BIN" -m "$MODEL" -f "$CORPUS" -ngl 99 -sm "$SPLIT" -fa on \
            -c 512 --chunks "$CHUNKS" --kl-divergence-base "$BASE_LOGITS" --kl-divergence "${EXTRA_ARGS[@]}"
        ;;

    *)
        echo "Error: unknown --mode '$MODE' (expected bench, mtp, or kld)." >&2
        exit 1
        ;;
esac
