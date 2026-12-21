# Independent author build. No build, link or load step is run by hefra.
POSEIDON_SRC ?= /opt/poseidon
POSEIDON_BUILD ?= $(POSEIDON_SRC)/build
CUDA_HOME ?= /usr/local/cuda
SM ?= 70
BUILD ?= $(or $(POSEIDON_BRIDGE_BUILD),../../build/poseidon-sm$(SM))
PREFIX ?= $(or $(POSEIDON_PREFIX),../../build/poseidon)
HEFRA_INCLUDE ?= ../../include
NVCC ?= $(CUDA_HOME)/bin/nvcc
LOGGING_LIBS ?= -lspdlog -lfmt

TP := $(POSEIDON_SRC)/third_party
INCLUDES := -I$(HEFRA_INCLUDE) -Ibridge -isystem $(POSEIDON_BUILD) -isystem $(POSEIDON_SRC)/src \
    -isystem $(TP)/rmm/include -isystem $(TP)/cccl/thrust -isystem $(TP)/cccl/libcudacxx/include \
    -isystem $(TP)/cccl/cub -isystem $(TP)/nvtx/c/include -isystem $(CUDA_HOME)/include
DEFINES := -DLIBCUDACXX_ENABLE_EXPERIMENTAL_MEMORY_RESOURCE -DSPDLOG_COMPILED_LIB \
    -DSPDLOG_FMT_EXTERNAL -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CUDA \
    -DTHRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_CPP -DTHRUST_DISABLE_ABI_NAMESPACE -DTHRUST_IGNORE_ABI_NAMESPACE_ERROR
POSEIDON_LIBS := -L$(POSEIDON_BUILD) -lposeidon_shared $(LOGGING_LIBS) -lgmpxx -lgmp -fopenmp -lcrypto
ifneq ($(POSEIDON_DEPS),)
    INCLUDES += -isystem $(POSEIDON_DEPS)/include
    POSEIDON_LIBS := -L$(POSEIDON_DEPS)/lib $(POSEIDON_LIBS)
endif
COMPILE := $(CXX) -std=c++20 -O2 -fPIC -fopenmp -DNDEBUG -Wall -Wextra $(INCLUDES) $(DEFINES) $(CPPFLAGS) $(CXXFLAGS)
CUDA_LIBS := -L$(CUDA_HOME)/lib64 -lcudart -lcuda
BRIDGE := $(BUILD)/libposeidon_bridge.so

.PHONY: all install check-install check check-session boot-checker
all: $(BRIDGE) $(BUILD)/prepare

# Only this explicit target may fetch or build the pinned upstream project.
install:
	bash install.sh "$(PREFIX)"

# Compile a consumer using just the installed SDK. Do not put the upstream
# build or the install lib/ on LD_LIBRARY_PATH: exercise both origin RUNPATHs.
check-install:
	@set -eu; root="$(abspath $(PREFIX))"; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	    $(CXX) -std=c++20 -O2 -I"$$root/include" -I"$$root/include/poseidon_bridge" \
	        -I$(CUDA_HOME)/include tests/check.cpp -L"$$root/lib" -lposeidon_bridge \
	        -Wl,-rpath,"$$root/lib" $(CUDA_LIBS) -o "$$tmp/direct_check"; \
	    ln -s "$$root/bin/poseidon-prepare" "$$tmp/prepare"; \
	    LD_LIBRARY_PATH=$(CUDA_HOME)/lib64 python3 tests/check.py "$$tmp"

$(BUILD):
	mkdir -p $@

$(BUILD)/service.o: bridge/service.cpp bridge/service.h bridge/boot.h bridge/coordinates.h bridge/profile.h $(HEFRA_INCLUDE)/hefra/ExtFunc.h Makefile | $(BUILD)
	$(COMPILE) -MD -MP -MF $@.d -c $< -o $@

$(BUILD)/coordinates.o: bridge/coordinates.cu bridge/coordinates.h Makefile | $(BUILD)
	$(NVCC) -std=c++17 -arch=sm_$(SM) -O2 -Xcompiler=-fPIC -c $< -o $@

$(BRIDGE): $(BUILD)/service.o $(BUILD)/coordinates.o bridge/exports.map $(POSEIDON_BUILD)/libposeidon_gpu.a $(POSEIDON_BUILD)/libposeidon_shared.so
	$(CXX) -shared -Wl,-z,defs,--version-script=bridge/exports.map $(LDFLAGS) -Wl,-rpath,'$$ORIGIN' -o $@ \
	    $(filter %.o %.a,$^) $(POSEIDON_LIBS) $(CUDA_LIBS)

$(BUILD)/prepare: bridge/prepare.cpp bridge/client.h bridge/profile.h $(POSEIDON_BUILD)/libposeidon_shared.so Makefile | $(BUILD)
	$(COMPILE) -MD -MP -MF $@.d -MT $@ $< $(LDFLAGS) $(POSEIDON_LIBS) -Wl,-rpath,'$$ORIGIN/../lib' -o $@

-include $(BUILD)/service.o.d $(BUILD)/prepare.d

RUNTIME_INCLUDE ?= ../../runtime/include
RUNTIME_BUILD ?= ../../build/runtime
TEST_PATH := $(abspath $(BUILD)):$(abspath $(POSEIDON_BUILD)):$(CUDA_HOME)/lib64
$(BUILD)/direct_check: tests/check.cpp $(BRIDGE)
	$(COMPILE) $< $(LDFLAGS) -L$(BUILD) -lposeidon_bridge -Wl,-rpath-link,$(POSEIDON_BUILD) $(CUDA_LIBS) -o $@

$(BUILD)/session_check: tests/check.cpp $(BRIDGE) $(RUNTIME_BUILD)/libhefra_runtime.so
	$(COMPILE) -DTEST_SESSION -I$(RUNTIME_INCLUDE) $< $(LDFLAGS) -L$(BUILD) -lposeidon_bridge \
	    -Wl,-rpath-link,$(POSEIDON_BUILD) -L$(RUNTIME_BUILD) -lhefra_runtime $(CUDA_LIBS) -o $@

# Keep a single Poseidon GPU/RMM instance in the trusted in-process Boot test.
boot-checker: $(BUILD)/boot_check
$(BUILD)/boot_check: tests/boot.cpp bridge/client.h bridge/profile.h bridge/boot.h $(BUILD)/service.o $(BUILD)/coordinates.o $(RUNTIME_BUILD)/libhefra_runtime.so
	$(COMPILE) -I$(RUNTIME_INCLUDE) $< $(LDFLAGS) -o $@ $(filter %.o,$^) \
	    $(POSEIDON_BUILD)/libposeidon_gpu.a $(POSEIDON_LIBS) $(CUDA_LIBS) -L$(RUNTIME_BUILD) -lhefra_runtime

check: all $(BUILD)/direct_check
	LD_LIBRARY_PATH=$(TEST_PATH):$$LD_LIBRARY_PATH python3 tests/check.py $(BUILD)

check-session: all $(BUILD)/session_check
	test -n "$(EXPORT)"
	LD_LIBRARY_PATH=$(TEST_PATH):$(abspath $(RUNTIME_BUILD)):$$LD_LIBRARY_PATH python3 tests/check.py $(BUILD) $(EXPORT)
