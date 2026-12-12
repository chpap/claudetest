// test_gpu_vs_cpu.cu — run the CPU reference and the GPU model on the same
// weights and the same batch, then compare every intermediate result:
// activations after forward, every parameter gradient after backward, and the
// weights after a few AdamW steps. This is how you know a kernel is right.
#include <cstdio>
#include <vector>
#include "../src/gpt_cpu.h"
#include "../src/gpt_gpu.cuh"

static const char* pnames[] = {"wte","wpe","ln1w","ln1b","qkvw","qkvb","attprojw","attprojb",
                               "ln2w","ln2b","fcw","fcb","fcprojw","fcprojb","lnfw","lnfb"};
static const char* anames[] = {"encoded","ln1","ln1_mean","ln1_rstd","qkv","atty","preatt","att","attproj",
                               "residual2","ln2","ln2_mean","ln2_rstd","fch","fch_gelu","fcproj","residual3",
                               "lnf","lnf_mean","lnf_rstd","logits","probs","losses"};
static int failures = 0;

// Compare with a tolerance relative to the tensor's overall scale: float
// sums done in a different order (as GPUs do) differ in the last few bits.
static void compare(const char* what, const char* name, const float* cpu, const float* gpu_dev, size_t n, float tol) {
    std::vector<float> g(n);
    cudaCheck(cudaMemcpy(g.data(), gpu_dev, n * sizeof(float), cudaMemcpyDeviceToHost));
    double max_diff = 0, max_ref = 0;
    for (size_t i = 0; i < n; i++) {
        max_diff = fmax(max_diff, fabs((double)cpu[i] - g[i]));
        max_ref = fmax(max_ref, fabs((double)cpu[i]));
    }
    double rel = max_diff / fmax(max_ref, 1e-12);
    bool ok = rel < tol;
    failures += !ok;
    printf("%-8s %-10s max|cpu-gpu| %.2e  (scale %.2e, rel %.2e)  %s\n", what, name, max_diff, max_ref, rel, ok ? "ok" : "FAIL");
}

int main() {
    Config cfg; cfg.block_size = 64;  // small, so the CPU side is quick
    int B = 4, T = 64;
    std::vector<int> all = load_tokens("data/input.txt"), train, val;
    split_tokens(all, train, val);
    DataLoader loader(train, B, T, 1);

    GPTCPU cpu_model(cfg, 1234);
    GPTGPU gpu_model(cfg, 1234);

    for (int step = 1; step <= 3; step++) {
        loader.next_batch();
        // Step 3 ignores the first half of every row (target -1), the way
        // translation training ignores the source sentence.
        if (step == 3)
            for (int b = 0; b < B; b++) for (int t = 0; t < T / 2; t++) loader.targets[b * T + t] = -1;
        cpu_model.forward(loader.inputs.data(), loader.targets.data(), B, T);
        gpu_model.forward(loader.inputs.data(), loader.targets.data(), B, T);
        printf("== step %d: loss cpu %.6f  gpu %.6f\n", step, cpu_model.mean_loss, gpu_model.mean_loss);
        if (fabs(cpu_model.mean_loss - gpu_model.mean_loss) > 1e-3) { printf("loss mismatch FAIL\n"); failures++; }
        if (step == 1)
            for (int i = 0; i < NUM_ACT_TENSORS; i++)
                compare("act", anames[i], cpu_model.acts.t[i], gpu_model.acts.t[i], cpu_model.asizes[i], 1e-3f);

        cpu_model.zero_grad(); cpu_model.backward();
        gpu_model.zero_grad(); gpu_model.backward();
        for (int i = 0; i < NUM_PARAM_TENSORS; i++)
            compare("grad", pnames[i], cpu_model.grads.t[i], gpu_model.grads.t[i], cpu_model.psizes[i], 1e-2f);

        cpu_model.update(1e-3f, step);
        gpu_model.update(1e-3f, step);
    }
    for (int i = 0; i < NUM_PARAM_TENSORS; i++)
        compare("param", pnames[i], cpu_model.params.t[i], gpu_model.params.t[i], cpu_model.psizes[i], 1e-3f);

    printf(failures ? "\n%d CHECKS FAILED\n" : "\nall checks passed: GPU matches CPU\n", failures);
    return failures != 0;
}
