# The DynaGPU node agent, with the shim library it hands to GPU containers.
#
#   docker build -t dynagpu-agent .
#
# The shim is built on an old Ubuntu on purpose: a library built against an
# old C library loads in newer images too, but not the other way round, and
# it is loaded into other people's containers. Built here, it needs glibc
# 2.17 or newer.

ARG OGKM_VERSION=610.57.04

FROM ubuntu:20.04 AS shim
ARG OGKM_VERSION
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      gcc libc6-dev make git ca-certificates binutils \
 && rm -rf /var/lib/apt/lists/*
# NVIDIA's driver headers (MIT). Nothing from them ends up in the image
# except what the compiler takes from them.
RUN git clone --quiet --depth 1 --branch "$OGKM_VERSION" \
      https://github.com/NVIDIA/open-gpu-kernel-modules.git /ogkm
WORKDIR /src/shim
COPY shim/ .
ARG VERSION=dev
RUN make OGKM=/ogkm VERSION="$VERSION"

FROM golang:1.27-bookworm AS agent
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY cmd/ cmd/
COPY internal/ internal/
COPY pkg/ pkg/
ARG VERSION=dev
RUN CGO_ENABLED=0 go build -trimpath \
      -ldflags "-s -w -X github.com/DynaGPU/DynaGPU/pkg/version.Version=$VERSION" \
      -o /out/dynagpu-agent ./cmd/agent \
 && CGO_ENABLED=0 go build -trimpath \
      -ldflags "-s -w -X github.com/DynaGPU/DynaGPU/pkg/version.Version=$VERSION" \
      -o /out/dgctl ./cmd/dgctl

# The agent is one static program: it needs nothing else in its image.
# dgctl is there to ask it what it is doing:
#   kubectl exec <agent pod> -- dgctl status
FROM scratch
COPY --from=agent /out/dynagpu-agent /usr/bin/dynagpu-agent
COPY --from=agent /out/dgctl /usr/bin/dgctl
COPY --from=shim /src/shim/build/libdynagpu.so /usr/lib/dynagpu/libdynagpu.so
COPY LICENSE /LICENSE
ENTRYPOINT ["/usr/bin/dynagpu-agent"]
