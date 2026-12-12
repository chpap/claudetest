// test_cpu_gradcheck.cpp — check the hand-written backward pass against
// finite differences: dL/dw ~= (L(w + h) - L(w - h)) / 2h.
// Runs a tiny model in DOUBLE precision (the CPU code is templated on the
// scalar type) so the finite differences are not drowned in float rounding.
#include <cstdio>
#include "../src/gpt_cpu.h"

int main() {
    Config cfg; cfg.vocab_size = 256; cfg.block_size = 8; cfg.n_layer = 2; cfg.n_head = 2; cfg.n_embd = 16;
    int B = 2, T = 8;
    GPTCPU_T<double> model(cfg, 99);
    Rng rng(5);
    std::vector<int> inp(B * T), tgt(B * T);
    for (int i = 0; i < B * T; i++) { inp[i] = rng.next_u32() % 64; tgt[i] = rng.next_u32() % 64; }
    // Mark some positions as "no target" (-1), as translation training does
    // for the source sentence, so the masked loss is checked too.
    for (int i = 0; i < B * T; i += 3) tgt[i] = -1;

    model.forward(inp.data(), tgt.data(), B, T);
    model.zero_grad();
    model.backward();

    const char* names[] = {"wte","wpe","ln1w","ln1b","qkvw","qkvb","attprojw","attprojb",
                           "ln2w","ln2b","fcw","fcb","fcprojw","fcprojb","lnfw","lnfb"};
    const double h = 1e-5;
    int failures = 0;
    for (int p = 0; p < NUM_PARAM_TENSORS; p++) {
        double worst = 0.0;
        for (int k = 0; k < 8; k++) {
            size_t idx = rng.next_u32() % model.psizes[p];
            if (p == P_WTE) idx = (inp[k] * cfg.n_embd + k) % model.psizes[p];  // pick used rows
            double* w = model.params.t[p] + idx;
            double orig = *w;
            *w = orig + h; model.forward(inp.data(), tgt.data(), B, T); double lp = model.mean_loss;
            *w = orig - h; model.forward(inp.data(), tgt.data(), B, T); double lm = model.mean_loss;
            *w = orig;
            double num = (lp - lm) / (2 * h);
            double ana = model.grads.t[p][idx];
            double err = fabs(num - ana) / fmax(1e-8, fabs(num) + fabs(ana));
            if (err > worst) worst = err;
        }
        bool ok = worst < 1e-4;  // a real bug shows up as ~1e-1 or worse
        failures += !ok;
        printf("%-9s worst relative error %.2e  %s\n", names[p], worst, ok ? "ok" : "FAIL");
    }
    printf(failures ? "GRADCHECK FAILED\n" : "gradcheck passed\n");
    return failures != 0;
}
