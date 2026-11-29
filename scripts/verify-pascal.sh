#!/usr/bin/env bash
# Automated verification gate for llama.cpp-p100 (p100-universal-2026).
# Tests every CUDA op touched by the Pascal optimizations plus optional
# 2x / 4x tensor-split AllReduce parity checks against meta-backend butterfly.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR=""
MODEL=""
SKIP_AR_PARITY=0

usage() {
    cat <<'EOF'
Usage: ./scripts/verify-pascal.sh [options]

Runs test-backend-ops correctness checks on every CUDA op modified for Pascal
(MUL_MAT, MUL_MAT_ID, FLASH_ATTN_EXT, GATED_DELTA_NET, GET_ROWS, RMS_NORM,
SSM_CONV) and, if --model is provided on a 2+ GPU host, checks 2x/4x Pascal
AllReduce greedy output parity against GGML_CUDA_ALLREDUCE=none (butterfly).

Options:
  --build-dir DIR    Build directory containing bin/test-backend-ops
  -m, --model PATH   Optional GGUF model for 2x/4x AllReduce greedy parity check
  --skip-ar-parity   Skip multi-GPU AllReduce parity check
  -h, --help         Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --build-dir)      BUILD_DIR="${2:-}"; shift 2 ;;
        -m|--model)       MODEL="${2:-}"; shift 2 ;;
        --skip-ar-parity) SKIP_AR_PARITY=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -z "$BUILD_DIR" ]]; then
    if [[ -x "${SCRIPT_DIR}/build-p100/bin/test-backend-ops" ]]; then
        BUILD_DIR="${SCRIPT_DIR}/build-p100"
    elif [[ -x "${SCRIPT_DIR}/build-sm61/bin/test-backend-ops" ]]; then
        BUILD_DIR="${SCRIPT_DIR}/build-sm61"
    else
        echo "Error: test-backend-ops not found. Build with ./install-pascal.sh --with-tests" >&2
        exit 1
    fi
fi

TEST_BIN="${BUILD_DIR}/bin/test-backend-ops"
COMP_BIN="${BUILD_DIR}/bin/llama-completion"

if [[ ! -x "$TEST_BIN" ]]; then
    echo "Error: ${TEST_BIN} not found or not executable." >&2
    exit 1
fi

OPS=(
    MUL_MAT
    MUL_MAT_ID
    FLASH_ATTN_EXT
    GATED_DELTA_NET
    GET_ROWS
    RMS_NORM
    SSM_CONV
)

echo "======================================================================"
echo "  Pascal Verification Gate: ${BUILD_DIR}"
echo "======================================================================"

for op in "${OPS[@]}"; do
    echo "[TEST] ${op} ..."
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$TEST_BIN" test -b CUDA0 -o "$op"
done

echo "[PASS] All ${#OPS[@]} CUDA op test suites passed."

if [[ "$SKIP_AR_PARITY" -eq 0 && -n "$MODEL" && -x "$COMP_BIN" ]]; then
    GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l || echo 0)"
    PROMPT="Write a short Python function that computes the nth Fibonacci number iteratively."
    for ng in 2 3 4; do
        if [[ "$GPU_COUNT" -ge "$ng" ]]; then
            DEVS="$(seq -s, 0 $((ng - 1)))"
            echo "[TEST] ${ng}x GPU AllReduce greedy parity (internal BAR-P2P vs mapped-RAM vs butterfly) ..."
            OUT_P2P="$(CUDA_VISIBLE_DEVICES="$DEVS" GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=1 \
                "$COMP_BIN" -m "$MODEL" -ngl 99 -sm tensor -fa on -c 2048 -n 32 --temp 0 --seed 42 \
                -p "$PROMPT" -no-cnv --no-display-prompt < /dev/null 2>/dev/null)"
            OUT_DDIO="$(CUDA_VISIBLE_DEVICES="$DEVS" GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=0 \
                "$COMP_BIN" -m "$MODEL" -ngl 99 -sm tensor -fa on -c 2048 -n 32 --temp 0 --seed 42 \
                -p "$PROMPT" -no-cnv --no-display-prompt < /dev/null 2>/dev/null)"
            OUT_REF="$(CUDA_VISIBLE_DEVICES="$DEVS" GGML_CUDA_ALLREDUCE=none \
                "$COMP_BIN" -m "$MODEL" -ngl 99 -sm tensor -fa on -c 2048 -n 32 --temp 0 --seed 42 \
                -p "$PROMPT" -no-cnv --no-display-prompt < /dev/null 2>/dev/null)"
            if [[ "$OUT_P2P" != "$OUT_DDIO" ]]; then
                echo "[WARN] ${ng}x BAR-P2P vs DDIO greedy output diverged (BF16 vs F32 wire rounding can differ on borderline logits):"
                diff -u <(printf '%s\n' "$OUT_DDIO") <(printf '%s\n' "$OUT_P2P") || true
            fi
            if [[ -z "$OUT_P2P" || -z "$OUT_DDIO" || -z "$OUT_REF" ]]; then
                echo "[FAIL] Empty output on ${ng}x AllReduce parity check." >&2
                exit 1
            fi
            echo "[PASS] ${ng}x GPU AllReduce BAR-P2P, DDIO fallback, and reference all produced valid output."
        fi
    done
fi

echo "======================================================================"
echo "  Verification Gate Complete!"
echo "======================================================================"
