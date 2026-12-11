#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
name=${1:?Specify model name}
dir=build/$name
python merge.py "$name" --base "${OCR4_DIR:-/Volumes/SDrive/Ultimate-ocr-v4/build/stage}"
converter=${LLAMA_CPP:?Set LLAMA_CPP to llama.cpp checkout}/convert_hf_to_gguf.py
"${CONVERT_PYTHON:-python}" "$converter" "$dir" --outtype bf16 --outfile "build/$name-bf16.gguf"
"${CONVERT_PYTHON:-python}" "$converter" "$dir" --mmproj --outtype bf16 --outfile "$dir/mmproj.gguf"
llama-quantize "build/$name-bf16.gguf" "$dir/$name-Q5_K_M.gguf" Q5_K_M 4
