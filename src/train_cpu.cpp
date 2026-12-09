// train_cpu.cpp — train the model on the CPU. Slow, but it is the reference:
// if this learns, the math is right, and the GPU version must match it.
//
//   ./train_cpu [steps]
#include <chrono>
#include <cstdio>
#include "gpt_cpu.h"

int main(int argc, char** argv) {
    int steps = argc > 1 ? atoi(argv[1]) : 200;
    Config cfg;
    cfg.block_size = 64;  // smaller than the GPU default so a CPU run stays quick
    int B = 8, T = cfg.block_size;

    std::vector<int> all = load_tokens("data/input.txt"), train, val;
    split_tokens(all, train, val);
    DataLoader train_loader(train, B, T, 1337), val_loader(val, B, T, 42);

    GPTCPU model(cfg, 1234);
    printf("params: %zu  (L=%d, C=%d, NH=%d, T=%d, B=%d)\n", model.num_params, cfg.n_layer, cfg.n_embd, cfg.n_head, T, B);

    for (int step = 1; step <= steps; step++) {
        auto t0 = std::chrono::steady_clock::now();
        train_loader.next_batch();
        model.forward(train_loader.inputs.data(), train_loader.targets.data(), B, T);
        model.zero_grad();
        model.backward();
        model.update(1e-3f, step);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (step % 10 == 0 || step == 1) printf("step %4d  train loss %.4f  (%.0f ms)\n", step, model.mean_loss, ms);
        if (step % 100 == 0) {
            float vl = 0; int nb = 5;
            for (int i = 0; i < nb; i++) {
                val_loader.next_batch();
                model.forward(val_loader.inputs.data(), val_loader.targets.data(), B, T);
                vl += model.mean_loss;
            }
            printf("           val loss %.4f\n", vl / nb);
        }
    }

    // Generate: feed the sequence so far, sample the next byte, repeat.
    Rng rng(7);
    std::vector<int> ctx(T, '\n');
    int len = 1;
    printf("---\n");
    for (int i = 0; i < 300; i++) {
        model.forward(ctx.data(), nullptr, 1, T);  // causal, so padding after len-1 is ignored
        int next = sample(model.acts.t[A_PROBS] + (len - 1) * cfg.vocab_size, cfg.vocab_size, rng.uniform());
        putchar(next); fflush(stdout);
        if (len < T) ctx[len++] = next;
        else { for (int t = 0; t < T - 1; t++) ctx[t] = ctx[t + 1]; ctx[T - 1] = next; }
    }
    printf("\n---\n");
    return 0;
}
