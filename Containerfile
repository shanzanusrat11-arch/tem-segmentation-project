FROM python:3.11.18-slim
WORKDIR /work
RUN apt-get update && apt-get install -y --no-install-recommends make libgomp1 curl ca-certificates xz-utils && rm -rf /var/lib/apt/lists/*
RUN pip install --timeout 180 --retries 10 --no-cache-dir pandas==3.1.1 pillow==13.0.0 ncempy==1.17 h5py==3.16.0 numpy==2.4.6 safetensors==0.8.0 matplotlib==3.11.2 scikit-image==0.26.0 && \
    pip install --timeout 180 --retries 10 --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
ARG TYPST_VERSION=0.13.1
RUN set -eux; case "$(uname -m)" in aarch64) arch=aarch64;; x86_64) arch=x86_64;; *) exit 1;; esac; \
    curl -fL --retry 3 "https://github.com/typst/typst/releases/download/v${TYPST_VERSION}/typst-${arch}-unknown-linux-musl.tar.xz" -o /tmp/typst.tar.xz; \
    tar -xJf /tmp/typst.tar.xz -C /tmp; \
    install /tmp/typst-${arch}-unknown-linux-musl/typst /usr/local/bin/typst; \
    rm -rf /tmp/typst*; typst --version
