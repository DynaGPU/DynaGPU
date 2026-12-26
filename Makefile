# DynaGPU top-level build.
#   make            build the Go binaries into bin/
#   make test       run Go unit tests
#   make lint       run go vet and golangci-lint
#   make shim       build the spike shim (needs NVIDIA's open-gpu-kernel-modules headers)
#   make check      everything CI runs except the shim

VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
LDFLAGS := -X github.com/DynaGPU/DynaGPU/pkg/version.Version=$(VERSION)
OGKM    ?= $(HOME)/open-gpu-kernel-modules

.PHONY: all build test lint shim check clean

all: build

build:
	go build -ldflags "$(LDFLAGS)" -o bin/dynagpu-agent ./cmd/agent
	go build -ldflags "$(LDFLAGS)" -o bin/dynagpu-nri-plugin ./cmd/nri-plugin

test:
	go test -race ./...

lint:
	go vet ./...
	golangci-lint run

shim:
	$(MAKE) -C spike OGKM=$(OGKM) shim/libdynagpu_shim.so probe/agent_probe

check: build test lint

clean:
	rm -rf bin
