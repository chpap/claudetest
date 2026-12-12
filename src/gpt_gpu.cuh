// gpt_gpu.cuh — the GPT model on the GPU. Structurally identical to
// gpt_cpu.h: same buffers, same order of operations, but every cpu:: call is
// replaced by a kernel launch from gpu_ops.cuh.
#pragma once
#include <vector>
#include "gpt.h"
#include "gpu_ops.cuh"

struct GPTGPU {
    Config cfg;
    size_t psizes[NUM_PARAM_TENSORS];
    size_t num_params = 0;
    float *params_mem = nullptr, *grads_mem = nullptr, *m_mem = nullptr, *v_mem = nullptr;  // device
    Params params, grads;  // pointers into device memory

    int B = 0, T = 0;
    size_t asizes[NUM_ACT_TENSORS];
    size_t num_acts = 0;
    float *acts_mem = nullptr, *grad_acts_mem = nullptr;  // device
    Acts acts, grad_acts;
    int *d_inputs = nullptr, *d_targets = nullptr;
    std::vector<float> h_losses;
    float mean_loss = -1.0f;
    int n_targets = 0;  // positions with a real target (target != -1)

    // Weights are initialised on the host with the exact same code as the CPU
    // model, then copied over, so both start from identical weights.
    GPTGPU(const Config& c, uint64_t seed) : cfg(c) {
        param_sizes(cfg, psizes);
        for (size_t s : psizes) num_params += s;
        std::vector<float> host(num_params);
        Params hp;
        point_into(host.data(), psizes, NUM_PARAM_TENSORS, hp.t);
        init_params(cfg, hp, psizes, seed);

        size_t bytes = num_params * sizeof(float);
        cudaCheck(cudaMalloc(&params_mem, bytes));
        cudaCheck(cudaMalloc(&grads_mem, bytes));
        cudaCheck(cudaMalloc(&m_mem, bytes));
        cudaCheck(cudaMalloc(&v_mem, bytes));
        cudaCheck(cudaMemcpy(params_mem, host.data(), bytes, cudaMemcpyHostToDevice));
        cudaCheck(cudaMemset(m_mem, 0, bytes));
        cudaCheck(cudaMemset(v_mem, 0, bytes));
        point_into(params_mem, psizes, NUM_PARAM_TENSORS, params.t);
        point_into(grads_mem, psizes, NUM_PARAM_TENSORS, grads.t);
    }

    ~GPTGPU() {
        cudaFree(params_mem); cudaFree(grads_mem); cudaFree(m_mem); cudaFree(v_mem);
        cudaFree(acts_mem); cudaFree(grad_acts_mem); cudaFree(d_inputs); cudaFree(d_targets);
    }

    void ensure_acts(int B_, int T_) {
        if (B_ == B && T_ == T) return;
        cudaFree(acts_mem); cudaFree(grad_acts_mem); cudaFree(d_inputs); cudaFree(d_targets);
        B = B_; T = T_;
        act_sizes(cfg, B, T, asizes);
        num_acts = 0; for (size_t s : asizes) num_acts += s;
        cudaCheck(cudaMalloc(&acts_mem, num_acts * sizeof(float)));
        cudaCheck(cudaMalloc(&grad_acts_mem, num_acts * sizeof(float)));
        cudaCheck(cudaMalloc(&d_inputs, B * T * sizeof(int)));
        cudaCheck(cudaMalloc(&d_targets, B * T * sizeof(int)));
        point_into(acts_mem, asizes, NUM_ACT_TENSORS, acts.t);
        point_into(grad_acts_mem, asizes, NUM_ACT_TENSORS, grad_acts.t);
        h_losses.resize(B * T);
        printf("activation memory: %.1f MB (x2 with gradients)\n", num_acts * 4.0 / 1e6);
    }

    // inp/tgt are HOST arrays; tgt may be null for inference.
    void forward(const int* inp, const int* tgt, int B_, int T_) {
        ensure_acts(B_, T_);
        const int C = cfg.n_embd, NH = cfg.n_head, V = cfg.vocab_size, L = cfg.n_layer;
        const int BT = B * T;
        cudaCheck(cudaMemcpy(d_inputs, inp, BT * sizeof(int), cudaMemcpyHostToDevice));
        if (tgt) cudaCheck(cudaMemcpy(d_targets, tgt, BT * sizeof(int), cudaMemcpyHostToDevice));

        float** a = acts.t;
        float** p = params.t;
        const int TPB = 256;                 // threads per block for 1-thread-per-element kernels
        const int rows_grid = ceil_div((long)BT * 32, TPB);  // grid for 1-warp-per-row kernels

        gpu::encoder_forward_kernel<<<ceil_div((long)BT * C, TPB), TPB>>>(a[A_ENCODED], d_inputs, p[P_WTE], p[P_WPE], BT, T, C);

        for (int l = 0; l < L; l++) {
            const float* x = l == 0 ? a[A_ENCODED] : a[A_RESIDUAL3] + (long)(l - 1) * BT * C;
            float* ln1w = p[P_LN1W] + l * C;           float* ln1b = p[P_LN1B] + l * C;
            float* qkvw = p[P_QKVW] + l * 3 * C * C;   float* qkvb = p[P_QKVB] + l * 3 * C;
            float* apw = p[P_ATTPROJW] + l * C * C;    float* apb = p[P_ATTPROJB] + l * C;
            float* ln2w = p[P_LN2W] + l * C;           float* ln2b = p[P_LN2B] + l * C;
            float* fcw = p[P_FCW] + l * 4 * C * C;     float* fcb = p[P_FCB] + l * 4 * C;
            float* fpw = p[P_FCPROJW] + l * C * 4 * C; float* fpb = p[P_FCPROJB] + l * C;

            float* ln1 = a[A_LN1] + (long)l * BT * C;
            float* ln1m = a[A_LN1_MEAN] + l * BT;      float* ln1r = a[A_LN1_RSTD] + l * BT;
            float* qkv = a[A_QKV] + (long)l * BT * 3 * C;
            float* atty = a[A_ATTY] + (long)l * BT * C;
            float* pre = a[A_PREATT] + (long)l * B * NH * T * T;
            float* att = a[A_ATT] + (long)l * B * NH * T * T;
            float* ap = a[A_ATTPROJ] + (long)l * BT * C;
            float* r2 = a[A_RESIDUAL2] + (long)l * BT * C;
            float* ln2 = a[A_LN2] + (long)l * BT * C;
            float* ln2m = a[A_LN2_MEAN] + l * BT;      float* ln2r = a[A_LN2_RSTD] + l * BT;
            float* fch = a[A_FCH] + (long)l * BT * 4 * C;
            float* fcg = a[A_FCH_GELU] + (long)l * BT * 4 * C;
            float* fp = a[A_FCPROJ] + (long)l * BT * C;
            float* r3 = a[A_RESIDUAL3] + (long)l * BT * C;

            gpu::layernorm_forward_kernel<<<rows_grid, TPB>>>(ln1, ln1m, ln1r, x, ln1w, ln1b, BT, C);
            gpu::matmul_forward(qkv, ln1, qkvw, qkvb, BT, C, 3 * C);
            gpu::attention_forward_kernel<<<ceil_div(B * NH * T, 64), 64>>>(atty, pre, att, qkv, B, T, C, NH);
            gpu::matmul_forward(ap, atty, apw, apb, BT, C, C);
            gpu::residual_forward_kernel<<<ceil_div((long)BT * C, TPB), TPB>>>(r2, x, ap, (long)BT * C);
            gpu::layernorm_forward_kernel<<<rows_grid, TPB>>>(ln2, ln2m, ln2r, r2, ln2w, ln2b, BT, C);
            gpu::matmul_forward(fch, ln2, fcw, fcb, BT, C, 4 * C);
            gpu::gelu_forward_kernel<<<ceil_div((long)BT * 4 * C, TPB), TPB>>>(fcg, fch, (long)BT * 4 * C);
            gpu::matmul_forward(fp, fcg, fpw, fpb, BT, 4 * C, C);
            gpu::residual_forward_kernel<<<ceil_div((long)BT * C, TPB), TPB>>>(r3, r2, fp, (long)BT * C);
        }

        const float* xL = a[A_RESIDUAL3] + (long)(L - 1) * BT * C;
        gpu::layernorm_forward_kernel<<<rows_grid, TPB>>>(a[A_LNF], a[A_LNF_MEAN], a[A_LNF_RSTD], xL, p[P_LNFW], p[P_LNFB], BT, C);
        gpu::matmul_forward(a[A_LOGITS], a[A_LNF], p[P_WTE], nullptr, BT, C, V);
        gpu::softmax_crossentropy_forward_kernel<<<rows_grid, TPB>>>(a[A_PROBS], a[A_LOSSES], a[A_LOGITS],
                                                                     tgt ? d_targets : nullptr, BT, V);
        cudaCheck(cudaGetLastError());

        if (tgt) {
            // Bring the per-position losses back and average them on the host.
            cudaCheck(cudaMemcpy(h_losses.data(), a[A_LOSSES], BT * sizeof(float), cudaMemcpyDeviceToHost));
            double s = 0.0;
            n_targets = 0;
            for (int i = 0; i < BT; i++) { s += h_losses[i]; n_targets += tgt[i] >= 0; }
            mean_loss = n_targets ? (float)(s / n_targets) : 0.0f;
        } else {
            mean_loss = -1.0f;
        }
    }

    void zero_grad() {
        cudaCheck(cudaMemset(grads_mem, 0, num_params * sizeof(float)));
        cudaCheck(cudaMemset(grad_acts_mem, 0, num_acts * sizeof(float)));
    }

    void backward() {
        const int C = cfg.n_embd, NH = cfg.n_head, V = cfg.vocab_size, L = cfg.n_layer;
        const int BT = B * T;
        float** a = acts.t;  float** da = grad_acts.t;
        float** p = params.t; float** dp = grads.t;
        const int TPB = 256;
        const int rows_grid = ceil_div((long)BT * 32, TPB);

        gpu::crossentropy_softmax_backward_kernel<<<ceil_div((long)BT * V, TPB), TPB>>>(
            da[A_LOGITS], a[A_PROBS], d_targets, 1.0f / (n_targets > 0 ? n_targets : 1), BT, V);
        gpu::matmul_backward(da[A_LNF], dp[P_WTE], nullptr, da[A_LOGITS], a[A_LNF], p[P_WTE], BT, C, V);
        float* xL = a[A_RESIDUAL3] + (long)(L - 1) * BT * C;
        float* dxL = da[A_RESIDUAL3] + (long)(L - 1) * BT * C;
        gpu::layernorm_backward_kernel<<<rows_grid, TPB>>>(dxL, dp[P_LNFW], dp[P_LNFB], da[A_LNF], xL, p[P_LNFW],
                                                           a[A_LNF_MEAN], a[A_LNF_RSTD], BT, C);

        for (int l = L - 1; l >= 0; l--) {
            float* x = l == 0 ? a[A_ENCODED] : a[A_RESIDUAL3] + (long)(l - 1) * BT * C;
            float* dx = l == 0 ? da[A_ENCODED] : da[A_RESIDUAL3] + (long)(l - 1) * BT * C;

            float* ln1w = p[P_LN1W] + l * C;   float* dln1w = dp[P_LN1W] + l * C;  float* dln1b = dp[P_LN1B] + l * C;
            float* qkvw = p[P_QKVW] + l * 3 * C * C; float* dqkvw = dp[P_QKVW] + l * 3 * C * C; float* dqkvb = dp[P_QKVB] + l * 3 * C;
            float* apw = p[P_ATTPROJW] + l * C * C;  float* dapw = dp[P_ATTPROJW] + l * C * C;  float* dapb = dp[P_ATTPROJB] + l * C;
            float* ln2w = p[P_LN2W] + l * C;   float* dln2w = dp[P_LN2W] + l * C;  float* dln2b = dp[P_LN2B] + l * C;
            float* fcw = p[P_FCW] + l * 4 * C * C;     float* dfcw = dp[P_FCW] + l * 4 * C * C;     float* dfcb = dp[P_FCB] + l * 4 * C;
            float* fpw = p[P_FCPROJW] + l * C * 4 * C; float* dfpw = dp[P_FCPROJW] + l * C * 4 * C; float* dfpb = dp[P_FCPROJB] + l * C;

            float* ln1 = a[A_LN1] + (long)l * BT * C;  float* dln1 = da[A_LN1] + (long)l * BT * C;
            float* ln1m = a[A_LN1_MEAN] + l * BT; float* ln1r = a[A_LN1_RSTD] + l * BT;
            float* qkv = a[A_QKV] + (long)l * BT * 3 * C; float* dqkv = da[A_QKV] + (long)l * BT * 3 * C;
            float* atty = a[A_ATTY] + (long)l * BT * C; float* datty = da[A_ATTY] + (long)l * BT * C;
            float* att = a[A_ATT] + (long)l * B * NH * T * T;
            float* dap = da[A_ATTPROJ] + (long)l * BT * C;
            float* r2 = a[A_RESIDUAL2] + (long)l * BT * C; float* dr2 = da[A_RESIDUAL2] + (long)l * BT * C;
            float* ln2 = a[A_LN2] + (long)l * BT * C;  float* dln2 = da[A_LN2] + (long)l * BT * C;
            float* ln2m = a[A_LN2_MEAN] + l * BT; float* ln2r = a[A_LN2_RSTD] + l * BT;
            float* fch = a[A_FCH] + (long)l * BT * 4 * C; float* dfch = da[A_FCH] + (long)l * BT * 4 * C;
            float* fcg = a[A_FCH_GELU] + (long)l * BT * 4 * C; float* dfcg = da[A_FCH_GELU] + (long)l * BT * 4 * C;
            float* dfp = da[A_FCPROJ] + (long)l * BT * C;
            float* dr3 = da[A_RESIDUAL3] + (long)l * BT * C;

            gpu::residual_backward_kernel<<<ceil_div((long)BT * C, TPB), TPB>>>(dr2, dfp, dr3, (long)BT * C);
            gpu::matmul_backward(dfcg, dfpw, dfpb, dfp, fcg, fpw, BT, 4 * C, C);
            gpu::gelu_backward_kernel<<<ceil_div((long)BT * 4 * C, TPB), TPB>>>(dfch, fch, dfcg, (long)BT * 4 * C);
            gpu::matmul_backward(dln2, dfcw, dfcb, dfch, ln2, fcw, BT, C, 4 * C);
            gpu::layernorm_backward_kernel<<<rows_grid, TPB>>>(dr2, dln2w, dln2b, dln2, r2, ln2w, ln2m, ln2r, BT, C);
            gpu::residual_backward_kernel<<<ceil_div((long)BT * C, TPB), TPB>>>(dx, dap, dr2, (long)BT * C);
            gpu::matmul_backward(datty, dapw, dapb, dap, atty, apw, BT, C, C);
            gpu::attention_backward_kernel<<<ceil_div(B * NH * T, 64), 64>>>(dqkv, datty, qkv, att, B, T, C, NH);
            gpu::matmul_backward(dln1, dqkvw, dqkvb, dqkv, ln1, qkvw, BT, C, 3 * C);
            gpu::layernorm_backward_kernel<<<rows_grid, TPB>>>(dx, dln1w, dln1b, dln1, x, ln1w, ln1m, ln1r, BT, C);
        }
        gpu::encoder_backward_kernel<<<ceil_div((long)BT * C, TPB), TPB>>>(dp[P_WTE], dp[P_WPE], da[A_ENCODED], d_inputs, BT, T, C);
        cudaCheck(cudaGetLastError());
    }

    void update(float lr, int step, float wd = 0.0f) {
        const float b1 = 0.9f, b2 = 0.95f;
        float bc1 = 1.0f - powf(b1, (float)step), bc2 = 1.0f - powf(b2, (float)step);
        gpu::adamw_kernel<<<ceil_div((long)num_params, 256), 256>>>(params_mem, grads_mem, m_mem, v_mem,
                                                                   (long)num_params, lr, b1, b2, bc1, bc2, 1e-8f, wd);
        cudaCheck(cudaGetLastError());
    }

    // Probabilities for one position (row = b*T + t) after forward().
    void probs_row(int row, float* out) const { to_host(out, acts.t[A_PROBS] + (long)row * cfg.vocab_size, cfg.vocab_size); }
    void get_params(std::vector<float>& out) const { out.resize(num_params); to_host(out.data(), params_mem, num_params); }
    void set_params(const std::vector<float>& in) {
        cudaCheck(cudaMemcpy(params_mem, in.data(), num_params * sizeof(float), cudaMemcpyHostToDevice));
    }

    // Copy a device tensor to the host, e.g. for the CPU-vs-GPU test or sampling.
    void to_host(float* dst, const float* src, size_t n) const {
        cudaCheck(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost));
    }
};
