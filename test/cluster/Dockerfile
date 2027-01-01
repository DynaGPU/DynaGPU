# Test image for the cluster test: a fake GPU app with a fake NVIDIA driver,
# and a fake DRA driver. No GPU is needed for any of it.

ARG OGKM_VERSION=610.57.04

FROM ubuntu:20.04 AS c
ARG OGKM_VERSION
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      gcc libc6-dev make git ca-certificates binutils \
 && rm -rf /var/lib/apt/lists/*
RUN git clone --quiet --depth 1 --branch "$OGKM_VERSION" \
      https://github.com/NVIDIA/open-gpu-kernel-modules.git /ogkm
WORKDIR /src/shim
COPY shim/ .
# In the unit tests the fake driver is preloaded after the shim. Here the
# shim is preloaded by DynaGPU itself, so the fake driver is linked in as an
# ordinary library: the dynamic loader then puts it after the shim, exactly
# where the real driver call would be.
RUN make OGKM=/ogkm build/libfakedrv.so \
 && cc -O1 -g -std=gnu11 \
      -I/ogkm/src/common/sdk/nvidia/inc -I/ogkm/src/nvidia/arch/nvalloc/unix/include -I/ogkm/kernel-open/common/inc \
      -o build/fakeapp test/fakeapp.c \
      -ldl -Wl,--no-as-needed -Lbuild -lfakedrv -Wl,-rpath,/opt/fake

FROM golang:1.27-bookworm AS go
WORKDIR /src
COPY test/cluster/dradriver/ .
RUN CGO_ENABLED=0 go build -trimpath -o /out/fake-dra-driver .

FROM ubuntu:20.04
COPY --from=c /src/shim/build/fakeapp /src/shim/build/libfakedrv.so /opt/fake/
COPY --from=go /out/fake-dra-driver /opt/fake/fake-dra-driver
ENV FAKEDRV_STATE=/tmp/driver-state
