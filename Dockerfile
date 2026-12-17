# Multi-stage build for tesserax.
# The runtime image ships CUDA NVRTC on amd64 and arm64, and adds the
# AMD HIP runtime on amd64. The binary selects CUDA, ROCm, or CPU at
# run time.
ARG ROCM_VERSION=7.2
ARG CUDA_IMAGE=nvidia/cuda:13.0.1-base-ubuntu24.04
ARG CUDA_PKG=13-0
# Intel GPU apt component providing libze1, libze-intel-gpu1 and intel-ocloc.
ARG INTEL_GPU_APT=noble/intel-omix/0.4

# The Rust version matches rust-toolchain.toml.
FROM rust:1.99.1-bookworm AS builder
ARG TESSERA_COMMIT

WORKDIR /src
COPY . .
# target/ stays in a build cache, so the layer holds only the binary.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    TESSERA_COMMIT="$TESSERA_COMMIT" \
    cargo build --locked --release -p tessera-cli --bin tesserax --features cuda,rocm \
    && cp target/release/tesserax /usr/local/bin/tesserax

# The NVIDIA driver comes from the host through the container runtime.
# The base image has no CUDA libraries, so this stage adds NVRTC and
# InfiniBand verbs.
FROM ${CUDA_IMAGE} AS runtime-base
ARG CUDA_PKG

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates cuda-nvrtc-${CUDA_PKG} libibverbs1 ibverbs-providers \
    && rm -rf /var/lib/apt/lists/*

FROM runtime-base AS runtime-arm64

# AMD publishes ROCm packages for amd64 only. hip-runtime-amd holds the
# HIP runtime and hiprtc, which tesserax opens at run time.
FROM runtime-base AS runtime-amd64
ARG ROCM_VERSION

ADD --chmod=644 https://repo.radeon.com/rocm/rocm.gpg.key /etc/apt/keyrings/rocm.asc
RUN echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.asc] https://repo.radeon.com/rocm/apt/${ROCM_VERSION} noble main" \
        > /etc/apt/sources.list.d/rocm.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends hip-runtime-amd \
    && rm -rf /var/lib/apt/lists/* \
    && echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf \
    && ldconfig

FROM runtime-${TARGETARCH} AS runtime-arch

EXPOSE 8080
# Containers log plain lines and never probe for Tern.
ENV TERN_TSP=0
ENTRYPOINT ["tesserax"]

# Packages a prebuilt binary from --build-context bin=<dir>.
FROM runtime-arch AS prebuilt

COPY --from=bin /tesserax /usr/local/bin/tesserax

# The Intel variant adds the Level Zero loader and the ocloc in-memory
# compiler, which tesserax opens at run time. amd64 only: Intel ships
# compute-runtime packages for x86_64. ubuntu:noble keeps this image to
# Level Zero alone, unlike runtime-base with its CUDA NVRTC. Verbs
# packages below keep parity with the amd64 and arm64 runtime stages.
FROM ubuntu:noble AS runtime-intel
ARG INTEL_GPU_APT

ADD --chmod=644 https://repositories.intel.com/gpu/intel-graphics.key /tmp/intel-graphics.key
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates gnupg libibverbs1 ibverbs-providers \
    && install -d /etc/apt/keyrings \
    && gpg --batch --yes --dearmor --output /etc/apt/keyrings/intel-graphics.gpg /tmp/intel-graphics.key \
    && rm -f /tmp/intel-graphics.key \
    && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu ${INTEL_GPU_APT} unified" \
        > /etc/apt/sources.list.d/intel-gpu.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libze1 libze-intel-gpu1 intel-ocloc \
    && rm -rf /var/lib/apt/lists/* \
    && ldconfig

EXPOSE 8080
# Containers log plain lines and never probe for Tern.
ENV TERN_TSP=0
ENTRYPOINT ["tesserax"]

# Packages a prebuilt Intel binary from --build-context bin=<dir>.
FROM runtime-intel AS prebuilt-intel

COPY --from=bin /tesserax /usr/local/bin/tesserax

# GPU development image. release.yml builds it with --target dev and
# --build-context bin=<dir>. A build without --target does not build it.
# The dev-<arch> stages add the GPU SDKs for that architecture.
FROM runtime-arm64 AS dev-arm64

# runtime-amd64 holds the ROCm apt source. The pin stops apt from taking
# the older Ubuntu hipcc and rocminfo, whose version strings sort higher.
# libdw1t64 provides libdw.so.1 for rocprofv3. HIP_PLATFORM stops hipcc
# from selecting nvcc. The Intel packages match runtime-intel, so a build
# with --features intel runs in this image.
FROM runtime-amd64 AS dev-amd64
ARG INTEL_GPU_APT

COPY <<'EOF' /etc/apt/preferences.d/rocm-pin-600
Package: *
Pin: release o=repo.radeon.com
Pin-Priority: 600
EOF
ADD --chmod=644 https://repositories.intel.com/gpu/intel-graphics.key /etc/apt/keyrings/intel-graphics.asc
RUN echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/intel-graphics.asc] https://repositories.intel.com/gpu/ubuntu ${INTEL_GPU_APT} unified" \
        > /etc/apt/sources.list.d/intel-gpu.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        hip-dev hipcc rocm-llvm rocm-device-libs rocminfo rocprofiler-sdk libdw1t64 rocm-smi-lib amd-smi-lib \
        libze1 libze-intel-gpu1 libze-dev intel-ocloc intel-gpu-tools \
    && rm -rf /var/lib/apt/lists/* \
    && ldconfig
ENV PATH=/opt/rocm/bin:$PATH HIP_PLATFORM=amd

FROM dev-${TARGETARCH} AS dev
ARG CUDA_PKG
ARG NEXTEST_VERSION=0.9.152
ARG SCCACHE_VERSION=0.20.1
ARG HF_HUB_VERSION=2.5.0
ARG REALMARK_REV=957f600d20005663b14461dfe9755a047e88e105

LABEL org.opencontainers.image.title="tessera-dev" \
    org.opencontainers.image.description="CUDA toolkit, Nsight Compute, Nsight Systems, ROCm HIP SDK, rocprofv3 and Intel Level Zero on amd64, Rust, cargo-nextest, sccache, hf, realmark and tesserax for tessera GPU work" \
    ai.kindling.tessera.hf-cache="/root/.cache/huggingface: mount a volume. The image has no model weights." \
    ai.kindling.tessera.kernel-cache="/root/.cache/tessera/kernels: mount a volume. It is empty in the image." \
    ai.kindling.tessera.sccache="/root/.cache/sccache: mount a volume to keep compiled crates."

# The CUDA packages match CUDA_PKG in runtime-base.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential curl git jq less libssl-dev lld pkg-config python3 python3-venv rsync zstd \
        cuda-nvcc-${CUDA_PKG} cuda-nvrtc-dev-${CUDA_PKG} cuda-cudart-dev-${CUDA_PKG} cuda-cuobjdump-${CUDA_PKG} \
        cuda-nvdisasm-${CUDA_PKG} cuda-sanitizer-${CUDA_PKG} cuda-nsight-compute-${CUDA_PKG} cuda-nsight-systems-${CUDA_PKG} \
    && rm -rf /var/lib/apt/lists/*

# The Rust version matches rust-toolchain.toml.
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo
ENV PATH=/usr/local/cargo/bin:$PATH
COPY --from=rust:1.99.1-bookworm /usr/local/rustup /usr/local/rustup
COPY --from=rust:1.99.1-bookworm /usr/local/cargo /usr/local/cargo
RUN rustup component add rustfmt clippy \
    && rustup target add wasm32-unknown-unknown

RUN <<'EOF'
set -eux
arch=$(uname -m)
cd /tmp
nextest="cargo-nextest-$NEXTEST_VERSION-$arch-unknown-linux-gnu"
url="https://github.com/nextest-rs/nextest/releases/download/cargo-nextest-$NEXTEST_VERSION/$nextest"
curl -fsSLO "$url.tar.gz"
curl -fsSL "$url.b2" | b2sum -c
tar -xzf "$nextest.tar.gz" -C /usr/local/cargo/bin cargo-nextest
sccache="sccache-v$SCCACHE_VERSION-$arch-unknown-linux-musl"
url="https://github.com/mozilla/sccache/releases/download/v$SCCACHE_VERSION/$sccache.tar.gz"
curl -fsSLO "$url"
echo "$(curl -fsSL "$url.sha256")  $sccache.tar.gz" | sha256sum -c
tar -xzf "$sccache.tar.gz" --strip-components=1 -C /usr/local/bin "$sccache/sccache"
printf '[build]\nrustc-wrapper = "sccache"\n' > /usr/local/cargo/config.toml
rm -f /tmp/*.tar.gz
python3 -m venv /opt/hf
/opt/hf/bin/pip install --no-cache-dir "huggingface_hub==$HF_HUB_VERSION"
ln -s /opt/hf/bin/hf /usr/local/bin/hf
mkdir -p /root/.cache/huggingface /root/.cache/tessera/kernels /root/.cache/sccache /workspace
EOF

ADD --keep-git-dir=true https://github.com/kindlingai/realmark.git#${REALMARK_REV} /opt/realmark
RUN ln -s /opt/realmark/ripal.py /usr/local/bin/realmark

COPY <<'EOF' /etc/tessera-dev.txt
tessera GPU development image

tesserax is the release build with CUDA and ROCm support.
Mount these volumes to keep their contents across runs:
  -v hf:/root/.cache/huggingface           Hugging Face cache. The image has no model weights.
  -v kernels:/root/.cache/tessera/kernels  Compiled kernel cache. It is empty in the image.
  -v sccache:/root/.cache/sccache          sccache cache for cargo builds.
NVIDIA: run with --gpus all. ncu also needs --cap-add SYS_ADMIN.
AMD (amd64): run with --device /dev/kfd --device /dev/dri --group-add video.
Intel (amd64): run with --device /dev/dri. Build with --features intel.
EOF
RUN echo '[ -z "$PS1" ] || cat /etc/tessera-dev.txt' >> /etc/bash.bashrc

COPY --from=bin /tesserax /usr/local/bin/tesserax

WORKDIR /workspace
CMD ["bash"]

FROM runtime-arch AS runtime

COPY --from=builder /usr/local/bin/tesserax /usr/local/bin/tesserax

# Minimal runtime tree for nextest archive remap.
FROM ubuntu:24.04 AS hwtest-src
WORKDIR /repo
COPY . .
RUN mkdir -p /out \
    && cp --parents .cargo/config.toml .config/nextest.toml tools/scripts/test-runner.sh /out \
    && chmod 755 /out/tools/scripts/test-runner.sh \
    && find . -name Cargo.toml -exec cp --parents -t /out {} + \
    && find engine/rules -path '*/tests/cases/*' -type f -exec cp --parents -t /out {} +

# Prebuilt hardware test runner images. Built via --target hwtest-<backend>
# with --build-context bin=<dir> and --build-context archive=<dir>.
FROM runtime-base AS hwtest-cuda
ARG NEXTEST_VERSION=0.9.152
ARG TESSERA_COMMIT

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl jq \
    && rm -rf /var/lib/apt/lists/* \
    && arch=$(uname -m) \
    && nextest="cargo-nextest-${NEXTEST_VERSION}-${arch}-unknown-linux-gnu" \
    && url="https://github.com/nextest-rs/nextest/releases/download/cargo-nextest-${NEXTEST_VERSION}/${nextest}" \
    && curl -fsSLO "$url.tar.gz" \
    && curl -fsSL "$url.b2" | b2sum -c \
    && tar -xzf "${nextest}.tar.gz" -C /usr/local/bin cargo-nextest \
    && rm -f "${nextest}.tar.gz"

COPY --from=bin /tesserax /usr/local/bin/tesserax
COPY --from=archive /tests.tar.zst /opt/tessera/tests.tar.zst
COPY --from=hwtest-src /out /src
COPY --chmod=755 tools/scripts/hwtest-run.sh /usr/local/bin/tessera-hwtest

ENV TERN_TSP=0 \
    TESSERA_COMMIT=${TESSERA_COMMIT} \
    TESSERA_HWTEST_BACKEND=cuda
WORKDIR /src
ENTRYPOINT ["/usr/local/bin/tessera-hwtest"]

FROM runtime-amd64 AS hwtest-rocm
ARG NEXTEST_VERSION=0.9.152
ARG TESSERA_COMMIT

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl jq \
    && rm -rf /var/lib/apt/lists/* \
    && arch=$(uname -m) \
    && nextest="cargo-nextest-${NEXTEST_VERSION}-${arch}-unknown-linux-gnu" \
    && url="https://github.com/nextest-rs/nextest/releases/download/cargo-nextest-${NEXTEST_VERSION}/${nextest}" \
    && curl -fsSLO "$url.tar.gz" \
    && curl -fsSL "$url.b2" | b2sum -c \
    && tar -xzf "${nextest}.tar.gz" -C /usr/local/bin cargo-nextest \
    && rm -f "${nextest}.tar.gz"

COPY --from=bin /tesserax /usr/local/bin/tesserax
COPY --from=archive /tests.tar.zst /opt/tessera/tests.tar.zst
COPY --from=hwtest-src /out /src
COPY --chmod=755 tools/scripts/hwtest-run.sh /usr/local/bin/tessera-hwtest

ENV TERN_TSP=0 \
    TESSERA_COMMIT=${TESSERA_COMMIT} \
    TESSERA_HWTEST_BACKEND=rocm
WORKDIR /src
ENTRYPOINT ["/usr/local/bin/tessera-hwtest"]

FROM ubuntu:24.04 AS hwtest-intel
ARG NEXTEST_VERSION=0.9.152
ARG TESSERA_COMMIT

ADD --chmod=644 https://repositories.intel.com/gpu/intel-graphics.key /etc/apt/keyrings/intel-graphics.asc
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl jq \
    && echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/intel-graphics.asc] https://repositories.intel.com/gpu/ubuntu noble unified" \
        > /etc/apt/sources.list.d/intel-gpu.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libze1 libze-intel-gpu1 intel-ocloc \
    && rm -rf /var/lib/apt/lists/* \
    && arch=$(uname -m) \
    && nextest="cargo-nextest-${NEXTEST_VERSION}-${arch}-unknown-linux-gnu" \
    && url="https://github.com/nextest-rs/nextest/releases/download/cargo-nextest-${NEXTEST_VERSION}/${nextest}" \
    && curl -fsSLO "$url.tar.gz" \
    && curl -fsSL "$url.b2" | b2sum -c \
    && tar -xzf "${nextest}.tar.gz" -C /usr/local/bin cargo-nextest \
    && rm -f "${nextest}.tar.gz"

COPY --from=bin /tesserax /usr/local/bin/tesserax
COPY --from=archive /tests.tar.zst /opt/tessera/tests.tar.zst
COPY --from=hwtest-src /out /src
COPY --chmod=755 tools/scripts/hwtest-run.sh /usr/local/bin/tessera-hwtest

ENV TERN_TSP=0 \
    TESSERA_COMMIT=${TESSERA_COMMIT} \
    TESSERA_HWTEST_BACKEND=intel
WORKDIR /src
ENTRYPOINT ["/usr/local/bin/tessera-hwtest"]
