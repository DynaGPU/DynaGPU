# DynaGPU top-level build.
#   make            build the Go binaries into bin/
#   make test       run Go unit tests
#   make lint       run go vet and golangci-lint
#   make shim       build the shim (needs NVIDIA's open-gpu-kernel-modules headers)
#   make shim-test  shim unit tests and end-to-end tests, with a fake driver (no GPU)
#   make spike      build the spike shim and probe used by the GPU tests in spike/
#   make check      everything CI runs except the shim

VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
LDFLAGS := -X github.com/DynaGPU/DynaGPU/pkg/version.Version=$(VERSION)
OGKM    ?= $(HOME)/open-gpu-kernel-modules

.PHONY: all build test lint shim shim-test spike check image cluster-test soak clean

all: build

build:
	go build -ldflags "$(LDFLAGS)" -o bin/dynagpu-agent ./cmd/agent
	go build -ldflags "$(LDFLAGS)" -o bin/dgctl ./cmd/dgctl

test:
	go test -race ./...

lint:
	go vet ./...
	golangci-lint run

shim:
	$(MAKE) -C shim OGKM=$(OGKM) VERSION=$(VERSION)

shim-test:
	$(MAKE) -C shim test-unit
	$(MAKE) -C shim OGKM=$(OGKM) VERSION=$(VERSION) test-e2e

spike:
	$(MAKE) -C spike OGKM=$(OGKM) shim/libdynagpu_shim.so probe/agent_probe

check: build test lint

# The agent's container image, with the shim library inside.
image:
	docker build -t dynagpu-agent:$(VERSION) --build-arg VERSION=$(VERSION) .

# DynaGPU in a real, throwaway kind cluster, with a fake GPU.
# Needs docker, kind, kubectl and helm. See test/cluster/run.sh.
cluster-test:
	test/cluster/run.sh

# The real agent for SOAK long, with apps coming and going and the agent
# killed and restarted, on the fake driver. See docs/soak.md.
SOAK ?= 5m
soak: build shim-test
	DYNAGPU_SOAK=$(SOAK) DYNAGPU_E2E_DIR=$(CURDIR)/shim/build go test -count=1 -timeout 0 -v ./test/soak

clean:
	rm -rf bin
	$(MAKE) -C shim clean
