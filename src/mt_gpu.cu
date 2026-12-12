// mt_gpu.cu — translation training/eval on the GPU. See mt.h for how it works.
//
//   ./mt_gpu train                     # defaults: L=6, C=256, NH=8, T=256, B=16
//   ./mt_gpu eval --to el --n 500
//   echo "Good morning, everyone." | ./mt_gpu translate --to el
#include "gpt_gpu.cuh"
#include "mt.h"

int main(int argc, char** argv) {
    cudaDeviceProp prop;
    cudaCheck(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s (sm_%d%d, %.1f GB)\n", prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1e9);
    return mt::run<GPTGPU>(argc, argv);
}
