# Clean ARM64 GHCR image for ephemeral Vast.ai NVIDIA DGX Spark (GB10 / sm_121) bursts.
# Preserves Vast's entrypoint, supervisord, Caddy dual-auth, and instance_portal intact.
FROM vastai/vllm:v0.32.0-cuda-13.0

ARG BUILD_LLAMA_CPP=1
ARG BUILD_DS4=1
ARG LLAMA_CPP_REF=master

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    SPARK_IMAGE_FLAVOR=clean \
    PATH="/opt/spark/bin:${PATH}"

# 1. System tools & CUDA build headers (tolerant across CUDA 13.0 base tag variations)
RUN apt-get update && apt-get install -y --no-install-recommends \
      aria2 ca-certificates cmake curl git jq libcurl4-openssl-dev \
      libibverbs-dev librdmacm-dev ninja-build procps util-linux \
    && (apt-get install -y --no-install-recommends cuda-nvcc-13-0 libcublas-dev-13-0 libcurand-dev-13-0 cuda-nvml-dev-13-0 || apt-get install -y --no-install-recommends libnvidia-ml-dev || true) \
    && (test -f /usr/local/cuda/include/nvml.h || test -f /usr/local/cuda/targets/sbsa-linux/include/nvml.h || test -f /usr/include/nvml.h) \
    && rm -rf /var/lib/apt/lists/*

# 2. Fast HuggingFace download stack inside /venv/main
RUN /venv/main/bin/pip install --no-cache-dir --upgrade \
      "huggingface_hub[hf_xet]" hf_transfer

# 3. Build llama.cpp (with CUDA sm_121 + RPC server for 2x Spark bursts)
RUN mkdir -p /opt/spark/engines /opt/spark/serving /opt/spark/bin /opt/spark/supervisor \
 && if [ "$BUILD_LLAMA_CPP" = "1" ]; then \
      ln -sf libcuda.so /usr/local/cuda/targets/sbsa-linux/lib/stubs/libcuda.so.1 \
      && ([ -f /usr/local/cuda/targets/sbsa-linux/lib/stubs/libnvidia-ml.so ] && ln -sf libnvidia-ml.so /usr/local/cuda/targets/sbsa-linux/lib/stubs/libnvidia-ml.so.1 || true) \
      && git clone --depth 1 --branch "$LLAMA_CPP_REF" https://github.com/ggml-org/llama.cpp /opt/spark/engines/llama.cpp \
      && cmake -S /opt/spark/engines/llama.cpp -B /opt/spark/engines/llama.cpp/build -G Ninja \
           -DGGML_CUDA=ON -DGGML_RPC=ON -DCMAKE_CUDA_ARCHITECTURES="121" \
           -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH="armv8.2-a+dotprod+fp16+i8mm" \
           -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
           -DCMAKE_BUILD_TYPE=Release \
      && cmake --build /opt/spark/engines/llama.cpp/build -j"$(nproc)" --target llama-server ggml-rpc-server \
      && rm -f /usr/local/cuda/targets/sbsa-linux/lib/stubs/libcuda.so.1 /usr/local/cuda/targets/sbsa-linux/lib/stubs/libnvidia-ml.so.1 \
      && ln -sfn ggml-rpc-server /opt/spark/engines/llama.cpp/build/bin/rpc-server \
      && rm -rf /opt/spark/engines/llama.cpp/.git; \
    fi

# 4. Optional ds4 engine build (graceful fallback if CI runner lacks GPU/CUDA headers)
RUN if [ "$BUILD_DS4" = "1" ]; then \
      (git clone --depth 1 https://github.com/antirez/ds4 /opt/spark/engines/ds4 \
       && cd /opt/spark/engines/ds4 \
       && (cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"$(nproc)" || make -j"$(nproc)")) \
      || echo "WARN: ds4 build skipped/failed; single-node ds1017-staccs unavailable in clean image"; \
    fi

RUN echo "/usr/local/cuda/lib64" > /etc/ld.so.conf.d/cuda-spark.conf && ldconfig

# 5. Install Spark control plane, bootstrapper, and supervisor one-shot hook
COPY serving/ /opt/spark/serving/
COPY bin/bootstrap.sh /opt/spark/bin/bootstrap.sh
COPY supervisor/spark-control.conf /opt/spark/supervisor/spark-control.conf

RUN chmod 755 /opt/spark/bin/bootstrap.sh /opt/spark/serving/start /opt/spark/serving/spark-watchdog.sh \
 && printf '[program:spark-bootstrap]\ncommand=/opt/spark/bin/bootstrap.sh\nuser=root\nautostart=true\nautorestart=false\nstartsecs=0\npriority=900\nredirect_stderr=true\nstdout_logfile=/var/log/spark-bootstrap.log\n' \
    > /etc/supervisor/conf.d/spark-bootstrap.conf
