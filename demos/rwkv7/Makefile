# RWKV-7 Megakernel Makefile
# Builds both full megakernel and standalone operation testers

# Compiler
NVCC?=nvcc

# GPU target (H100 or B200)
ifndef GPU
GPU=H100
endif

# Python version
ifndef PYTHON_VERSION
PYTHON_VERSION=3.12
endif

# Targets
TARGET_MEGAKERNEL=mk_rwkv7
TARGET_STANDALONE=test_standalone

# Source files
SRC_MEGAKERNEL=rwkv7.cu
SRC_STANDALONE=test_standalone.cu

# Common NVCC flags
NVCCFLAGS=-DNDEBUG -Xcompiler=-fPIE --expt-extended-lambda --expt-relaxed-constexpr \
          -Xcompiler=-Wno-psabi -Xcompiler=-fno-strict-aliasing --use_fast_math \
          -forward-unknown-to-host-compiler -O3 -Xnvlink=--verbose -Xptxas=--verbose \
          -Xptxas=--warn-on-spills -std=c++20 -x cu \
          -lrt -lpthread -ldl -lcuda -lcudadevrt -lcudart_static -lcublas -lineinfo

# Include paths and Python bindings
NVCCFLAGS+= -I${THUNDERKITTENS_ROOT}/include -I${MEGAKERNELS_ROOT}/include \
            $(shell python3 -m pybind11 --includes) $(shell python3-config --ldflags) \
            -shared -fPIC -lpython${PYTHON_VERSION}

# GPU-specific flags
ifeq ($(GPU),4090)
NVCCFLAGS+= -DKITTENS_4090 -arch=sm_89
else ifeq ($(GPU),A100)
NVCCFLAGS+= -DKITTENS_A100 -arch=sm_80
else ifeq ($(GPU),H100)
NVCCFLAGS+= -DKITTENS_HOPPER -arch=sm_90a
else
NVCCFLAGS+= -DKITTENS_HOPPER -DKITTENS_BLACKWELL -arch=sm_100a
endif

# Debug flags (uncomment to enable)
# NVCCFLAGS+= -DMK_DEBUG -G

# Extension suffix
EXT_SUFFIX=$(shell python3-config --extension-suffix)

# Default target: build both megakernel and standalone tester
all: megakernel standalone

# Build full megakernel with all operations
megakernel: $(SRC_MEGAKERNEL) rwkv7.cuh token_mixing.cu utils.cuh
	$(NVCC) $(SRC_MEGAKERNEL) $(NVCCFLAGS) -o $(TARGET_MEGAKERNEL)$(EXT_SUFFIX)

# Build standalone operation tester for individual testing
standalone: $(SRC_STANDALONE) rwkv7.cuh token_mixing.cu utils.cuh
	$(NVCC) $(SRC_STANDALONE) $(NVCCFLAGS) -o $(TARGET_STANDALONE)$(EXT_SUFFIX)

# Test individual operations
test: standalone
	python3 test_individual.py

# Test full megakernel integration
test-megakernel: megakernel
	python3 test_megakernel.py

# Profile with nsys
profile: megakernel
	nsys profile -o rwkv7_profile python3 test_megakernel.py

# Clean build artifacts
clean:
	rm -f $(TARGET_MEGAKERNEL)$(EXT_SUFFIX) $(TARGET_STANDALONE)$(EXT_SUFFIX)
	rm -f *.nsys-rep *.sqlite

# Help
help:
	@echo "RWKV-7 Megakernel Build System"
	@echo ""
	@echo "Targets:"
	@echo "  all              - Build both megakernel and standalone tester (default)"
	@echo "  megakernel       - Build full megakernel"
	@echo "  standalone       - Build standalone operation tester"
	@echo "  test             - Run standalone operation tests"
	@echo "  test-megakernel  - Run full megakernel integration tests"
	@echo "  profile          - Profile megakernel with nsys"
	@echo "  clean            - Remove build artifacts"
	@echo ""
	@echo "Environment Variables:"
	@echo "  GPU=<H100|B200|4090>      - Target GPU (default: H100)"
	@echo "  PYTHON_VERSION=<version>  - Python version (default: 3.12)"
	@echo ""
	@echo "Required Environment (set before building):"
	@echo "  export THUNDERKITTENS_ROOT=\$$(pwd)/../../ThunderKittens"
	@echo "  export MEGAKERNELS_ROOT=\$$(pwd)/../.."

.PHONY: all megakernel standalone test test-megakernel profile clean help
