# Standalone research executable; never linked into Hefra or the release wheel.
POSEIDON_SRC ?= /opt/poseidon
POSEIDON_BUILD ?= $(POSEIDON_SRC)/build
APP_ROOT ?= $(POSEIDON_SRC)
CUDA_HOME ?= /usr/local/cuda
RUNTIME_BUILD ?= ../../build/runtime
HEFRA_INCLUDE ?= ../../include
RUNTIME_INCLUDE ?= ../../runtime/include
SUPEROPT ?= 0
BUILD ?= ../../build/poseidon-resnet20$(if $(filter 1,$(SUPEROPT)),-superopt,)
SM ?= $(if $(filter 1,$(SUPEROPT)),80,70)
BRIDGE ?= ../../apis/poseidon/bridge

APP := $(APP_ROOT)/bench/resnet20_s2c_first
PROBE := $(APP_ROOT)/Doc/analysis/resnet20_joint_chain_20260911
TP := $(POSEIDON_SRC)/third_party
CUPTI := $(CUDA_HOME)/extras/CUPTI
INCLUDES := -I$(HEFRA_INCLUDE) -I$(RUNTIME_INCLUDE) -I$(PROBE) -I$(APP)/support \
    -isystem $(POSEIDON_BUILD) -isystem $(POSEIDON_SRC)/src -isystem $(TP)/rmm/include \
    -isystem $(TP)/cccl/thrust -isystem $(TP)/cccl/libcudacxx/include -isystem $(TP)/cccl/cub \
    -isystem $(TP)/nvtx/c/include -isystem $(TP)/ckks-runtime -isystem $(TP)/ckks-runtime/third_party \
    -isystem $(CUPTI)/include -isystem $(CUDA_HOME)/include
DEFINES := -DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE -DSPDLOG_COMPILED_LIB -DSPDLOG_FMT_EXTERNAL \
    -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA -DTHRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP \
    -DTHRUST_DISABLE_ABI_NAMESPACE -DTHRUST_IGNORE_ABI_NAMESPACE_ERROR -DCKKS_RUNTIME_ENABLE_PROFILER=1 \
    -DPOSEIDON_GPU_RESNET20_SOURCE_DIR='"$(APP)/support"'
ifeq ($(SUPEROPT),1)
    INCLUDES += -I$(APP)
    DEFINES += -DHEFRA_R20_SUPEROPT
    DIRECT := $(APP)/main.cpp
else
    RUNTIME_LIBS := -lruntime_plan_json -lruntime_core
    DIRECT := $(PROBE)/bootstrap_network_precision.cpp
    DIRECT_FLAGS := -DPOSEIDON_S2C_FIRST_ENABLE_TIMING
endif
COMPILE := $(CXX) -std=c++20 -O1 -fopenmp -DNDEBUG -ffunction-sections -fdata-sections $(INCLUDES) $(DEFINES) $(CPPFLAGS) $(CXXFLAGS)
LIBS := $(POSEIDON_BUILD)/libposeidon_gpu.a -L$(POSEIDON_BUILD) $(RUNTIME_LIBS) \
    -lposeidon_shared -lspdlog -lfmt -lgmpxx -lgmp -lcrypto -L$(CUPTI)/lib64 -lcupti \
    -L$(CUDA_HOME)/lib64 -lcudart -lcuda -ldl -fopenmp -pthread
COMMON := $(BUILD)/weights.o $(BUILD)/plain.o $(BUILD)/timing.o
.PHONY: direct capture all
all: $(BUILD)/run
capture: $(BUILD)/capture
direct: $(BUILD)/direct
$(BUILD):
	mkdir -p $@
$(BUILD)/weights.o: $(APP)/support/resnet20_weights.cpp | $(BUILD)
	$(COMPILE) -c $< -o $@
$(BUILD)/plain.o: $(APP)/plain_resnet20_reference.cpp | $(BUILD)
	$(COMPILE) -c $< -o $@
$(BUILD)/timing.o: $(APP)/gpu_activity_timing.cpp | $(BUILD)
	$(COMPILE) -c $< -o $@
$(BUILD)/coordinates.o: $(BRIDGE)/coordinates.cu $(BRIDGE)/coordinates.h | $(BUILD)
	$(CUDA_HOME)/bin/nvcc -std=c++17 -O3 -arch=sm_$(SM) -c $< -o $@
$(BUILD)/run: run.cpp session.h network.h graphs.h $(COMMON) $(BUILD)/coordinates.o | $(BUILD)
	$(COMPILE) -I$(BRIDGE) $< $(COMMON) $(BUILD)/coordinates.o -Wl,--gc-sections $(LDFLAGS) $(LIBS) -L$(RUNTIME_BUILD) -lhefra_runtime -o $@
$(BUILD)/capture: run.cpp network.h $(COMMON) | $(BUILD)
	$(COMPILE) -DCAPTURE_ONLY $< $(COMMON) -Wl,--gc-sections $(LDFLAGS) $(LIBS) -o $@
$(BUILD)/direct: $(DIRECT) $(COMMON) | $(BUILD)
	$(COMPILE) $(DIRECT_FLAGS) $< $(COMMON) -Wl,--gc-sections $(LDFLAGS) $(LIBS) -o $@
