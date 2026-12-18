#!/usr/bin/env bash
# The retrieval models for the RTX 3060, into MODELS (default: the clone's models/):
#   Qwen3-Embedding-4B-GGUF/Qwen3-Embedding-4B-Q6_K.gguf   Qwen's own GGUF, as published
#   Qwen3-Reranker-4B-GGUF/Qwen3-Reranker-4B-Q6_K.gguf     converted here from Qwen/Qwen3-Reranker-4B
# Every download is checked against the Hub's hash at a pinned commit (fetch_hf.py). The reranker is converted by
# the llama.cpp commit the image is built from, which writes rank pooling and the yes/no labels, then quantized to
# Q6_K; both files' metadata are checked. The conversion runs without a network. Needs the convert image (Dockerfile).
# LIMITS: extra docker run options for the conversion, to spare a server that runs meanwhile, e.g.
#   LIMITS="--cpus 4 --device-read-bps /dev/sda:80mb --device-write-bps /dev/sda:60mb"
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
MODELS=${MODELS:-$(cd "$HERE/../../../.." && pwd)/models}
IMAGE=${IMAGE:-llama-cpp-retrieval:convert}
read -r -a limits <<< "${LIMITS:-}"
EMBEDDING_REVISION=f4602530db1d980e16da9d7d3a70294cf5c190be
RERANKER_REVISION=22e683669bc0f0bd69640a1354a6d0aebcfeede5

python3 "$HERE/fetch_hf.py" Qwen/Qwen3-Embedding-4B-GGUF "$EMBEDDING_REVISION" "$MODELS/Qwen3-Embedding-4B-GGUF" \
  Qwen3-Embedding-4B-Q6_K.gguf
python3 "$HERE/fetch_hf.py" Qwen/Qwen3-Reranker-4B "$RERANKER_REVISION" "$MODELS/Qwen3-Reranker-4B"

out=$MODELS/Qwen3-Reranker-4B-GGUF
mkdir -p "$out"
run() {
  docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" "${limits[@]}" \
    -v "$MODELS/Qwen3-Reranker-4B:/models/Qwen3-Reranker-4B:ro" -v "$out:/out" \
    -v "$MODELS/Qwen3-Embedding-4B-GGUF:/embedding:ro" -v "$HERE/gguf_meta.py:/app/gguf_meta.py:ro" \
    "$IMAGE" "$@"
}
if [ ! -f "$out/Qwen3-Reranker-4B-Q6_K.gguf" ]; then
  # the directory's name and its README tell the converter that this is a Qwen3 reranker
  run python convert_hf_to_gguf.py /models/Qwen3-Reranker-4B --outtype bf16 --outfile /out/Qwen3-Reranker-4B-bf16.gguf
  run /app/llama-quantize /out/Qwen3-Reranker-4B-bf16.gguf /out/Qwen3-Reranker-4B-Q6_K.part Q6_K
  mv "$out/Qwen3-Reranker-4B-Q6_K.part" "$out/Qwen3-Reranker-4B-Q6_K.gguf"
  rm "$out/Qwen3-Reranker-4B-bf16.gguf"
fi

# pooling_type 4 is rank, the classifier's labels are the reranker's two answers
run python gguf_meta.py /out/Qwen3-Reranker-4B-Q6_K.gguf pooling_type=4 classifier.output_labels=yes,no
run python gguf_meta.py /embedding/Qwen3-Embedding-4B-Q6_K.gguf embedding_length=2560
echo "[prepare] $MODELS: Qwen3-Embedding-4B-Q6_K.gguf and Qwen3-Reranker-4B-Q6_K.gguf ready"
