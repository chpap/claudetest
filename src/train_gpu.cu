// train_gpu.cu — train the model on the GPU.
//
//   ./train_gpu [steps] [batch_size]
//
// Defaults fit comfortably in the 3 GB of a GTX 1060 (activations for B=16,
// T=128 are a few hundred MB; the attention matrices dominate).
#include <chrono>
#include <cstdio>
#include "gpt_gpu.cuh"

int main(int argc, char** argv) {
    int steps = argc > 1 ? atoi(argv[1]) : 2000;
    int B = argc > 2 ? atoi(argv[2]) : 16;
    Config cfg;  // defaults in gpt.h: L=4, C=128, NH=4, T=128, V=256
    int T = cfg.block_size;

    cudaDeviceProp prop;
    cudaCheck(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s (sm_%d%d, %.1f GB)\n", prop.name, prop.major, prop.minor, prop.totalGlobalMem / 1e9);

    std::vector<int> all = load_tokens("data/input.txt"), train, val;
    split_tokens(all, train, val);
    DataLoader train_loader(train, B, T, 1337), val_loader(val, B, T, 42);

    GPTGPU model(cfg, 1234);
    printf("params: %zu  (L=%d, C=%d, NH=%d, T=%d, B=%d)\n", model.num_params, cfg.n_layer, cfg.n_embd, cfg.n_head, T, B);

    const float max_lr = 1e-3f, min_lr = 1e-4f;
    const int warmup = 100;
    double total_ms = 0;
    for (int step = 1; step <= steps; step++) {
        // Learning-rate schedule: linear warmup, then cosine decay to min_lr.
        float lr = step <= warmup ? max_lr * step / warmup
                 : min_lr + 0.5f * (max_lr - min_lr) * (1.0f + cosf(3.14159265f * (step - warmup) / (steps - warmup)));

        auto t0 = std::chrono::steady_clock::now();
        train_loader.next_batch();
        model.forward(train_loader.inputs.data(), train_loader.targets.data(), B, T);
        model.zero_grad();
        model.backward();
        model.update(lr, step, 0.0f);
        cudaCheck(cudaDeviceSynchronize());  // so the timing below is honest
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        total_ms += ms;

        if (step % 50 == 0 || step == 1)
            printf("step %5d  loss %.4f  lr %.2e  %.1f ms  %.0f tok/s\n", step, model.mean_loss, lr, ms, B * T / (ms / 1000));
        if (step % 500 == 0 || step == steps) {
            float vl = 0; const int nb = 20;
            for (int i = 0; i < nb; i++) {
                val_loader.next_batch();
                model.forward(val_loader.inputs.data(), val_loader.targets.data(), B, T);
                vl += model.mean_loss;
            }
            printf("            val loss %.4f\n", vl / nb);
        }
    }
    printf("average step: %.1f ms\n", total_ms / steps);

    // Sampling. Inefficient on purpose (recomputes the whole window for each
    // new token); a KV cache is a nice follow-up exercise.
    Rng rng(7);
    std::vector<int> ctx(T, '\n');
    std::vector<float> probs(cfg.vocab_size);
    int len = 1;
    printf("--- sample ---\n");
    for (int i = 0; i < 500; i++) {
        model.forward(ctx.data(), nullptr, 1, T);
        model.to_host(probs.data(), model.acts.t[A_PROBS] + (long)(len - 1) * cfg.vocab_size, cfg.vocab_size);
        int next = sample(probs.data(), cfg.vocab_size, rng.uniform());
        putchar(next); fflush(stdout);
        if (len < T) ctx[len++] = next;
        else { for (int t = 0; t < T - 1; t++) ctx[t] = ctx[t + 1]; ctx[T - 1] = next; }
    }
    printf("\n--------------\n");
    return 0;
}
