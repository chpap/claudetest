# Set ARCH to your GPU's compute capability: sm_61 = GTX 10xx (Pascal),
# sm_75 = RTX 20xx, sm_86 = RTX 30xx, sm_89 = RTX 40xx.
ARCH ?= sm_61
NVCC ?= nvcc
CXX ?= g++
CXXFLAGS = -O3 -march=native -std=c++17 -Wall
# Apple clang on Apple Silicon rejects -march=native; it tunes for the host CPU anyway.
ifeq ($(shell uname -s),Darwin)
CXXFLAGS = -O3 -std=c++17 -Wall
endif
NVCCFLAGS = -O3 -std=c++17 -arch=$(ARCH)

all: train_cpu train_gpu gradcheck test_gpu mt_cpu mt_gpu

cpu: train_cpu gradcheck mt_cpu

train_cpu: src/train_cpu.cpp src/gpt_cpu.h src/cpu_ops.h src/gpt.h
	$(CXX) $(CXXFLAGS) -o $@ $<

gradcheck: tests/test_cpu_gradcheck.cpp src/gpt_cpu.h src/cpu_ops.h src/gpt.h
	$(CXX) $(CXXFLAGS) -o $@ $<

train_gpu: src/train_gpu.cu src/gpt_gpu.cuh src/gpu_ops.cuh src/gpt.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

test_gpu: tests/test_gpu_vs_cpu.cu src/gpt_gpu.cuh src/gpu_ops.cuh src/gpt_cpu.h src/cpu_ops.h src/gpt.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

mt_cpu: src/mt_cpu.cpp src/mt.h src/gpt_cpu.h src/cpu_ops.h src/gpt.h
	$(CXX) $(CXXFLAGS) -o $@ $<

mt_gpu: src/mt_gpu.cu src/mt.h src/gpt_gpu.cuh src/gpu_ops.cuh src/gpt.h
	$(NVCC) $(NVCCFLAGS) -o $@ $<

clean:
	rm -f train_cpu train_gpu gradcheck test_gpu mt_cpu mt_gpu

.PHONY: all cpu clean
