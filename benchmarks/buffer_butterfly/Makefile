# Standalone host image. No Hefra runtime, C++ extension or CUDA Runtime linkage.
SDK_INCLUDE ?= ../../include
CUDA_HOME ?= $(or $(CUDA_PATH),$(firstword $(wildcard /usr/local/cuda /opt/cuda)))
CUDA_STUB ?= $(firstword $(wildcard $(CUDA_HOME)/lib64/stubs/libcuda.so $(CUDA_HOME)/lib/stubs/libcuda.so $(CUDA_HOME)/targets/*/lib/stubs/libcuda.so))
OUT ?= build
BITS ?= 32
ARCH := $(if $(filter aarch64,$(shell uname -m)),armv8-a,x86-64)
FLAGS = -std=c11 -fvisibility=hidden -fPIC -shared -O2 -Wall -Wextra -march=$(ARCH) -Wl,-z,defs \
        -I$(SDK_INCLUDE) -DBITS=$(BITS)

.PHONY: cpu cuda
cpu: $(OUT)/cpu-$(BITS).so
cuda: $(OUT)/cuda-$(BITS).so

$(OUT)/cpu-$(BITS).so: butterfly.c $(SDK_INCLUDE)/hefra/ExtFunc.h Makefile
	mkdir -p $(@D)
	$(CC) $(FLAGS) $< -o $@

$(OUT)/cuda-$(BITS).so: butterfly.c $(SDK_INCLUDE)/hefra/ExtFunc.h Makefile
	test -f "$(CUDA_STUB)" || { echo 'Set CUDA_HOME or CUDA_STUB to locate the CUDA driver stub.' >&2; exit 1; }
	mkdir -p $(@D)
	$(CC) $(FLAGS) -DUSE_CUDA -I$(CUDA_HOME)/include $< $(CUDA_STUB) -o $@
