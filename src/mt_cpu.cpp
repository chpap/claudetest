// mt_cpu.cpp — translation training/eval on the CPU. Slow; use it to check
// that everything works on a tiny model, then train for real with mt_gpu.
//
//   ./mt_cpu train --steps 200 --layers 2 --embd 64 --heads 4 --ctx 128 --batch 8
#include "gpt_cpu.h"
#include "mt.h"

int main(int argc, char** argv) { return mt::run<GPTCPU>(argc, argv); }
