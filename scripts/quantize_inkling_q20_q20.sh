#!/usr/bin/env bash
# quantize_inkling_q20_q20.sh — the Q2K-Q20 model with the expert gate_up projection
# in Q2_0 instead of Q2_K (down experts already Q2_0; dense/norm types unchanged).
#
#   source: Q4_K_M GGUF (or any 24-layer Inkling 2 Mini GGUF)
#   output: Inkling-2-Mini-M1-Q20-Q20.gguf  (new file; never overwrites a shared model)
#
# The type list mirrors every tensor of the Q2K-Q20 model exactly, so only
# ffn_gate_up_exps changes (Q2_K -> Q2_0). Regenerate it with:
#   tools/gguf_tensor_types.py Inkling-2-Mini-M1-Q2K-Q20.gguf \
#       --set ffn_gate_up_exps=q2_0 > scripts/inkling-q20-q20-types.txt
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA_QUANTIZE="${LLAMA_QUANTIZE:-$HOME/opt/llama-cpp/build/bin/llama-quantize}"
SRC="${1:-$HOME/opt/inkling/Inkling-2-Mini-Q4_K_M.gguf}"
OUT="${2:-$HOME/opt/inkling/Inkling-2-Mini-M1-Q20-Q20.gguf}"
TYPES="$ROOT/scripts/inkling-q20-q20-types.txt"
if [[ "$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")" == "$(cd "$(dirname "$SRC")" && pwd)/$(basename "$SRC")" ]]; then
  echo "refusing to overwrite the source model: $OUT" >&2; exit 1
fi
if [[ -e "$OUT" ]]; then
  echo "refusing to overwrite existing $OUT" >&2; exit 1
fi
"$LLAMA_QUANTIZE" --allow-requantize \
  --tensor-type-file "$TYPES" \
  "$SRC" "$OUT" Q2_K
ls -lh "$OUT"
