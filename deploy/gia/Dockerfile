# Run at the repository root, linux/amd64. Only build stages contain a shell.
ARG BUILD_IMAGE=ghcr.io/zaitrarrio/fastvideo-rs-build-base:bb-d124c1066ca42695
ARG CUDA_IMAGE=ghcr.io/zaitrarrio/fastvideo-rs-runtime:base-cuda-457e01fbacc4e05c
FROM ${BUILD_IMAGE} AS build
WORKDIR /build
ENV CUDARC_CUDA_VERSION=13000 CARGO_PROFILE_RELEASE_STRIP=symbols \
    RUSTFLAGS="-C link-arg=-fuse-ld=mold" CARGO_INCREMENTAL=0
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
COPY scripts/build-cubins.sh scripts/
COPY deploy/gia/runtime.patch ./runtime.patch
RUN git apply --check runtime.patch && git apply runtime.patch
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/build/target \
    cargo test --locked -p encoder-core -p encoder-server --no-default-features \
 && cargo build --release --locked -p encoder-server --features cuda --bin text-encoder-server \
 && install -Dm755 target/release/text-encoder-server /out/text-encoder-server
RUN sh scripts/build-cubins.sh /out/kernels 80 86 89 90 100 120

# Keep cuBLAS in a separate layer, even when Rust code changes.
FROM ${CUDA_IMAGE} AS cuda
RUN mkdir -p /gpu \
 && cp -a /usr/local/cuda-13.4/lib64/libcublas*.so* /gpu/ \
 && test -f /gpu/libcublas.so.13 && test -f /gpu/libcublasLt.so.13

# Tools and digests match Dockerfile.cuda. Only the R2 target includes them.
FROM ${BUILD_IMAGE} AS tools
ADD --checksum=sha256:baedef270fcafd7aa5cbf45a53848ac50d8ad26478a205bc1eb5c0c79155b7a6 \
    https://github.com/stunnel/static-curl/releases/download/8.24.0/curl-linux-x86_64-musl-8.24.0.tar.xz /tmp/curl.tar.xz
ADD --checksum=sha256:3c5c0dc2dc991c14e6a891234e2cab744db0f302afc88f7f1c581b1a1a2c0238 \
    https://github.com/zaitrarrio/weights-rs/releases/download/v0.5.0/weights-x86_64-linux /out/weights
RUN mkdir /tmp/curl && tar -xJf /tmp/curl.tar.xz -C /tmp/curl \
 && find /tmp/curl -type f -name curl -exec cp {} /out/curl \; \
 && echo '1163713151c5c50a9c0bca1dfc3d9a1789d84fd99177ef81c94fbc6a1b1a885c  /out/curl' | sha256sum -c - \
 && chmod 755 /out/curl /out/weights

FROM cuda AS collect
COPY --from=build /out /app
COPY deploy/gia/collect.sh /collect.sh
RUN sh /collect.sh /app/text-encoder-server /gpu/libcublas.so.13 /gpu/libcublasLt.so.13

# A model volume at /models is sufficient. The driver and libcuda come from
# RunPod. AOT kernels replace all NVRTC calls. No network weights fetch here.
FROM scratch AS common
COPY --from=cuda /gpu /gpu
COPY --from=build /out/ /app/
ENV PATH=/app:/usr/local/bin \
    LD_LIBRARY_PATH=/gpu:/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu \
    PORT=8790 PORT_HEALTH=8790 BACKEND=cuda DEVICE=cuda DTYPE=bf16 \
    ENCODER_IDS=umt5-xxl/wan@v1 EMBEDDING_DTYPE=bf16 \
    ENCODER_GPU_GB=umt5-xxl/wan@v1=11.37,t5-v1.1-xxl/default@v1=9.53 \
    MODEL_DIR=/models KERNEL_CUBIN_DIR=/app/kernels HOME=/tmp CACHE=memory \
    MAX_BATCH=4 NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER 10001:10001
EXPOSE 8790
ENTRYPOINT ["/app/text-encoder-server"]

FROM common AS mounted
COPY --from=collect /rootfs/ /

# Default, compatible with te-t5 and the current placement gateway.
FROM collect AS verify-r2
COPY --from=tools /out /tools
RUN sh /collect.sh /tools/weights /tools/curl \
 && chroot /rootfs /evidence/weights --version \
 && chroot /rootfs /evidence/curl --version \
 && rm -rf /rootfs/evidence
FROM common AS runtime
COPY --from=verify-r2 /rootfs/ /
COPY --from=tools /out/ /usr/local/bin/
COPY --from=cuda /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/
ENV CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
