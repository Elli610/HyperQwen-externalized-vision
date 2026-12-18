# llama.cpp's llama-server for the retrieval models on ai-station's RTX 3060 (embeddings and reranking), built from
# one pinned commit. Two targets:
#   server   llama-server and llama-quantize (the image llama-swap starts)
#   convert  the same, with the Python converter that turns Qwen/Qwen3-Reranker-4B into a GGUF (prepare.sh)
#
#   docker build --target server  -t llama-cpp-retrieval:local   qwen4/hosts/ai-station/retrieval
#   docker build --target convert -t llama-cpp-retrieval:convert qwen4/hosts/ai-station/retrieval
#
# The compile step runs without a network: with the prebuilt UI and the UI build off, llama.cpp's CMake downloads
# nothing, and the server comes without its chat app (--no-ui is passed too). Both cards are Ampere, so only
# sm_86 is compiled. JOBS (default: every core) is the compile's parallelism: --build-arg JOBS=6 leaves the host's
# cores to a server that runs meanwhile.
ARG CUDA_VERSION=12.8.1

FROM docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
# llama.cpp v1.1.1 (2026-12-04), by commit
ADD https://github.com/ggml-org/llama.cpp.git#1579b02545274244eb159d204218d8dfab37baf0 /src
WORKDIR /src
ARG JOBS
# libcuda.so.1 comes with the driver at run time; the build image has none, so the link allows it undefined
RUN --network=none cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86-real -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
        -DLLAMA_OPENSSL=OFF -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
    && cmake --build build --config Release -j"${JOBS:-$(nproc)}" --target llama-server llama-quantize \
    && mkdir /out && cp -P build/bin/llama-server build/bin/llama-quantize build/bin/*.so* /out/

FROM docker.io/nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04 AS server
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/ /app/
ENV LD_LIBRARY_PATH=/app
USER 65534:65534
ENTRYPOINT ["/app/llama-server"]

FROM server AS convert
USER root
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/convert_hf_to_gguf.py /app/convert_hf_to_gguf.py
COPY --from=build /src/conversion /app/conversion
COPY --from=build /src/gguf-py /app/gguf-py
COPY --from=build /src/requirements /app/requirements
# the converter's pinned requirements (torch for CPU, transformers 4.57.6); gguf-py is the one of the same commit
RUN python3 -m venv /venv \
    && /venv/bin/pip install --no-cache-dir -r /app/requirements/requirements-convert_hf_to_gguf.txt \
    && /venv/bin/pip install --no-cache-dir /app/gguf-py
ENV PATH=/venv/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
USER 65534:65534
WORKDIR /app
ENTRYPOINT []
