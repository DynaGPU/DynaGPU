# DynaGPU shim.
#   make OGKM=/path/to/open-gpu-kernel-modules   build build/libdynagpu.so
#   make test-unit                               unit tests (no driver headers needed)
#   make test-e2e OGKM=...                       whole shim against a fake driver and agent
#
# OGKM is NVIDIA's open-gpu-kernel-modules source, for its headers (MIT).
# Nothing from it is copied into this repository.

OGKM    ?= $(HOME)/open-gpu-kernel-modules
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
CC      ?= cc
B       := build

INC := -I$(OGKM)/src/common/sdk/nvidia/inc \
       -I$(OGKM)/src/nvidia/arch/nvalloc/unix/include \
       -I$(OGKM)/kernel-open/common/inc

WARN   := -Wall -Wextra -Werror
CFLAGS ?= -O2 -g
SRC    := src/shim.c src/link.c src/rm.c src/track.c src/proto.c src/log.c
HDR    := $(wildcard src/*.h)
SAN    := -fsanitize=address,undefined -fno-sanitize-recover=all

.PHONY: all test-unit test-e2e clean

all: $(B)/libdynagpu.so

# Only ioctl and dynagpu_urgent are exported: everything else stays private
# to the library, so it cannot clash with the app's own symbols.
$(B)/libdynagpu.so: $(SRC) $(HDR)
	@mkdir -p $(B)
	$(CC) $(CFLAGS) $(WARN) -std=gnu11 -fPIC -shared -fvisibility=hidden \
	    -DDYNAGPU_SHIM_VERSION='"$(VERSION)"' $(INC) -Isrc -o $@ $(SRC) -ldl -lpthread
	@test "$$(nm -D --defined-only $@ | awk '$$2=="T"{print $$3}' | tr '\n' ' ')" = "dynagpu_urgent ioctl " \
	    || { echo "the shim must export ioctl, dynagpu_urgent and nothing else:"; nm -D --defined-only $@; exit 1; }

$(B)/test_track: test/test_track.c src/track.c src/track.h
	@mkdir -p $(B)
	$(CC) -O1 -g $(WARN) $(SAN) -std=gnu11 -Isrc -o $@ test/test_track.c src/track.c

$(B)/test_proto: test/test_proto.c src/proto.c src/proto.h
	@mkdir -p $(B)
	$(CC) -O1 -g $(WARN) $(SAN) -std=gnu11 -Isrc -o $@ test/test_proto.c src/proto.c

test-unit: $(B)/test_track $(B)/test_proto
	$(B)/test_track
	$(B)/test_proto

$(B)/libfakedrv.so: test/fakedrv.c
	@mkdir -p $(B)
	$(CC) -O1 -g $(WARN) -std=gnu11 -fPIC -shared $(INC) -o $@ $< -ldl -lpthread

$(B)/fakeapp: test/fakeapp.c
	@mkdir -p $(B)
	$(CC) -O1 -g $(WARN) -std=gnu11 $(INC) -o $@ $< -ldl

test-e2e: $(B)/libdynagpu.so $(B)/libfakedrv.so $(B)/fakeapp
	cd .. && DYNAGPU_E2E_DIR=$(abspath $(B)) go test -count=1 -race ./shim/test/e2e/... ./pkg/backend/nvidia/... ./cmd/agent/...

clean:
	rm -rf $(B)
