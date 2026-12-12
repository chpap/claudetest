// gpt_cpu.h — the full GPT model on the CPU: forward, backward, AdamW.
// Read this top to bottom alongside cpu_ops.h; it is the "spec" that the CUDA
// version (gpt_gpu.cuh) mirrors line for line.
#pragma once
#include <cstring>
#include <vector>
#include "cpu_ops.h"
#include "gpt.h"

template <typename F>
struct GPTCPU_T {
    Config cfg;
    size_t psizes[NUM_PARAM_TENSORS];
    size_t num_params = 0;
    std::vector<F> params_mem, grads_mem, m_mem, v_mem;
    ParamsT<F> params, grads;

    int B = 0, T = 0;
    size_t asizes[NUM_ACT_TENSORS];
    std::vector<F> acts_mem, grad_acts_mem;
    ActsT<F> acts, grad_acts;
    std::vector<int> inputs, targets;
    double mean_loss = -1.0;
    int n_targets = 0;  // positions with a real target (target != -1)

    GPTCPU_T(const Config& c, uint64_t seed) : cfg(c) {
        param_sizes(cfg, psizes);
        for (size_t s : psizes) num_params += s;
        params_mem.assign(num_params, F(0));
        grads_mem.assign(num_params, F(0));
        m_mem.assign(num_params, F(0));
        v_mem.assign(num_params, F(0));
        point_into(params_mem.data(), psizes, NUM_PARAM_TENSORS, params.t);
        point_into(grads_mem.data(), psizes, NUM_PARAM_TENSORS, grads.t);
        init_params(cfg, params, psizes, seed);
    }

    void ensure_acts(int B_, int T_) {
        if (B_ == B && T_ == T) return;
        B = B_; T = T_;
        act_sizes(cfg, B, T, asizes);
        size_t n = 0; for (size_t s : asizes) n += s;
        acts_mem.assign(n, F(0));
        grad_acts_mem.assign(n, F(0));
        point_into(acts_mem.data(), asizes, NUM_ACT_TENSORS, acts.t);
        point_into(grad_acts_mem.data(), asizes, NUM_ACT_TENSORS, grad_acts.t);
    }

    // targets may be null (inference): then no loss is computed.
    void forward(const int* inp, const int* tgt, int B_, int T_) {
        ensure_acts(B_, T_);
        const int C = cfg.n_embd, NH = cfg.n_head, V = cfg.vocab_size, L = cfg.n_layer;
        const int BT = B * T;
        inputs.assign(inp, inp + BT);
        if (tgt) targets.assign(tgt, tgt + BT);

        F** a = acts.t;
        F** p = params.t;
        cpu::encoder_forward(a[A_ENCODED], inp, p[P_WTE], p[P_WPE], B, T, C);

        for (int l = 0; l < L; l++) {
            // The residual stream entering this block.
            const F* x = l == 0 ? a[A_ENCODED] : a[A_RESIDUAL3] + (l - 1) * BT * C;
            // Per-layer slices of the parameters...
            F* ln1w = p[P_LN1W] + l * C;           F* ln1b = p[P_LN1B] + l * C;
            F* qkvw = p[P_QKVW] + l * 3 * C * C;   F* qkvb = p[P_QKVB] + l * 3 * C;
            F* apw = p[P_ATTPROJW] + l * C * C;    F* apb = p[P_ATTPROJB] + l * C;
            F* ln2w = p[P_LN2W] + l * C;           F* ln2b = p[P_LN2B] + l * C;
            F* fcw = p[P_FCW] + l * 4 * C * C;     F* fcb = p[P_FCB] + l * 4 * C;
            F* fpw = p[P_FCPROJW] + l * C * 4 * C; F* fpb = p[P_FCPROJB] + l * C;
            // ...and of the activations.
            F* ln1 = a[A_LN1] + l * BT * C;
            F* ln1m = a[A_LN1_MEAN] + l * BT;      F* ln1r = a[A_LN1_RSTD] + l * BT;
            F* qkv = a[A_QKV] + l * BT * 3 * C;
            F* atty = a[A_ATTY] + l * BT * C;
            F* pre = a[A_PREATT] + (size_t)l * B * NH * T * T;
            F* att = a[A_ATT] + (size_t)l * B * NH * T * T;
            F* ap = a[A_ATTPROJ] + l * BT * C;
            F* r2 = a[A_RESIDUAL2] + l * BT * C;
            F* ln2 = a[A_LN2] + l * BT * C;
            F* ln2m = a[A_LN2_MEAN] + l * BT;      F* ln2r = a[A_LN2_RSTD] + l * BT;
            F* fch = a[A_FCH] + l * BT * 4 * C;
            F* fcg = a[A_FCH_GELU] + l * BT * 4 * C;
            F* fp = a[A_FCPROJ] + l * BT * C;
            F* r3 = a[A_RESIDUAL3] + l * BT * C;

            // x = x + attn(ln1(x))
            cpu::layernorm_forward(ln1, ln1m, ln1r, x, ln1w, ln1b, BT, C);
            cpu::matmul_forward(qkv, ln1, qkvw, qkvb, BT, C, 3 * C);
            cpu::attention_forward(atty, pre, att, qkv, B, T, C, NH);
            cpu::matmul_forward(ap, atty, apw, apb, BT, C, C);
            cpu::residual_forward(r2, x, ap, BT * C);
            // x = x + mlp(ln2(x))
            cpu::layernorm_forward(ln2, ln2m, ln2r, r2, ln2w, ln2b, BT, C);
            cpu::matmul_forward(fch, ln2, fcw, fcb, BT, C, 4 * C);
            cpu::gelu_forward(fcg, fch, BT * 4 * C);
            cpu::matmul_forward(fp, fcg, fpw, fpb, BT, 4 * C, C);
            cpu::residual_forward(r3, r2, fp, BT * C);
        }

        const F* xL = a[A_RESIDUAL3] + (L - 1) * BT * C;
        cpu::layernorm_forward(a[A_LNF], a[A_LNF_MEAN], a[A_LNF_RSTD], xL, p[P_LNFW], p[P_LNFB], BT, C);
        // Output head reuses the token embedding matrix (weight tying), no bias.
        cpu::matmul_forward(a[A_LOGITS], a[A_LNF], p[P_WTE], (const F*)nullptr, BT, C, V);
        cpu::softmax_forward(a[A_PROBS], a[A_LOGITS], BT, V);

        if (tgt) {
            cpu::crossentropy_forward(a[A_LOSSES], a[A_PROBS], tgt, BT, V);
            double s = 0.0;
            n_targets = 0;
            for (int i = 0; i < BT; i++) { s += a[A_LOSSES][i]; n_targets += tgt[i] >= 0; }
            mean_loss = n_targets ? s / n_targets : 0.0;
        } else {
            mean_loss = -1.0;
        }
    }

    void zero_grad() {
        std::fill(grads_mem.begin(), grads_mem.end(), F(0));
        std::fill(grad_acts_mem.begin(), grad_acts_mem.end(), F(0));
    }

    // Walk the forward pass in reverse. Requires forward() with targets first.
    void backward() {
        const int C = cfg.n_embd, NH = cfg.n_head, V = cfg.vocab_size, L = cfg.n_layer;
        const int BT = B * T;
        F** a = acts.t;  F** da = grad_acts.t;
        F** p = params.t; F** dp = grads.t;

        // The loss is the MEAN over the positions that have a target (all B*T
        // of them in plain language modelling), so each one gets 1/n_targets.
        for (int i = 0; i < BT; i++) da[A_LOSSES][i] = targets[i] >= 0 ? F(1) / n_targets : F(0);
        cpu::crossentropy_softmax_backward(da[A_LOGITS], da[A_LOSSES], a[A_PROBS], targets.data(), BT, V);
        cpu::matmul_backward(da[A_LNF], dp[P_WTE], (F*)nullptr, da[A_LOGITS], a[A_LNF], p[P_WTE], BT, C, V);
        F* xL = a[A_RESIDUAL3] + (L - 1) * BT * C;
        F* dxL = da[A_RESIDUAL3] + (L - 1) * BT * C;
        cpu::layernorm_backward(dxL, dp[P_LNFW], dp[P_LNFB], da[A_LNF], xL, p[P_LNFW], a[A_LNF_MEAN], a[A_LNF_RSTD], BT, C);

        for (int l = L - 1; l >= 0; l--) {
            F* x = l == 0 ? a[A_ENCODED] : a[A_RESIDUAL3] + (l - 1) * BT * C;
            F* dx = l == 0 ? da[A_ENCODED] : da[A_RESIDUAL3] + (l - 1) * BT * C;

            F* ln1w = p[P_LN1W] + l * C;   F* dln1w = dp[P_LN1W] + l * C;  F* dln1b = dp[P_LN1B] + l * C;
            F* qkvw = p[P_QKVW] + l * 3 * C * C; F* dqkvw = dp[P_QKVW] + l * 3 * C * C; F* dqkvb = dp[P_QKVB] + l * 3 * C;
            F* apw = p[P_ATTPROJW] + l * C * C;  F* dapw = dp[P_ATTPROJW] + l * C * C;  F* dapb = dp[P_ATTPROJB] + l * C;
            F* ln2w = p[P_LN2W] + l * C;   F* dln2w = dp[P_LN2W] + l * C;  F* dln2b = dp[P_LN2B] + l * C;
            F* fcw = p[P_FCW] + l * 4 * C * C;     F* dfcw = dp[P_FCW] + l * 4 * C * C;     F* dfcb = dp[P_FCB] + l * 4 * C;
            F* fpw = p[P_FCPROJW] + l * C * 4 * C; F* dfpw = dp[P_FCPROJW] + l * C * 4 * C; F* dfpb = dp[P_FCPROJB] + l * C;

            F* ln1 = a[A_LN1] + l * BT * C;  F* dln1 = da[A_LN1] + l * BT * C;
            F* ln1m = a[A_LN1_MEAN] + l * BT; F* ln1r = a[A_LN1_RSTD] + l * BT;
            F* qkv = a[A_QKV] + l * BT * 3 * C; F* dqkv = da[A_QKV] + l * BT * 3 * C;
            F* atty = a[A_ATTY] + l * BT * C; F* datty = da[A_ATTY] + l * BT * C;
            F* att = a[A_ATT] + (size_t)l * B * NH * T * T;
            F* dap = da[A_ATTPROJ] + l * BT * C;
            F* r2 = a[A_RESIDUAL2] + l * BT * C; F* dr2 = da[A_RESIDUAL2] + l * BT * C;
            F* ln2 = a[A_LN2] + l * BT * C;  F* dln2 = da[A_LN2] + l * BT * C;
            F* ln2m = a[A_LN2_MEAN] + l * BT; F* ln2r = a[A_LN2_RSTD] + l * BT;
            F* fch = a[A_FCH] + l * BT * 4 * C; F* dfch = da[A_FCH] + l * BT * 4 * C;
            F* fcg = a[A_FCH_GELU] + l * BT * 4 * C; F* dfcg = da[A_FCH_GELU] + l * BT * 4 * C;
            F* dfp = da[A_FCPROJ] + l * BT * C;
            F* dr3 = da[A_RESIDUAL3] + l * BT * C;

            // MLP half, reversed
            cpu::residual_backward(dr2, dfp, dr3, BT * C);
            cpu::matmul_backward(dfcg, dfpw, dfpb, dfp, fcg, fpw, BT, 4 * C, C);
            cpu::gelu_backward(dfch, fch, dfcg, BT * 4 * C);
            cpu::matmul_backward(dln2, dfcw, dfcb, dfch, ln2, fcw, BT, C, 4 * C);
            cpu::layernorm_backward(dr2, dln2w, dln2b, dln2, r2, ln2w, ln2m, ln2r, BT, C);
            // attention half, reversed
            cpu::residual_backward(dx, dap, dr2, BT * C);
            cpu::matmul_backward(datty, dapw, dapb, dap, atty, apw, BT, C, C);
            cpu::attention_backward(dqkv, datty, qkv, att, B, T, C, NH);
            cpu::matmul_backward(dln1, dqkvw, dqkvb, dqkv, ln1, qkvw, BT, C, 3 * C);
            cpu::layernorm_backward(dx, dln1w, dln1b, dln1, x, ln1w, ln1m, ln1r, BT, C);
        }
        cpu::encoder_backward(dp[P_WTE], dp[P_WPE], da[A_ENCODED], inputs.data(), B, T, C);
    }

    // Probabilities for one position (row = b*T + t) after forward().
    void probs_row(int row, float* out) const {
        const F* p = acts.t[A_PROBS] + (size_t)row * cfg.vocab_size;
        for (int i = 0; i < cfg.vocab_size; i++) out[i] = (float)p[i];
    }
    void get_params(std::vector<float>& out) const { out.assign(params_mem.begin(), params_mem.end()); }
    void set_params(const std::vector<float>& in) { std::copy(in.begin(), in.end(), params_mem.begin()); }

    void update(float lr, int step, float wd = 0.0f) {
        cpu::adamw_update(params_mem.data(), grads_mem.data(), m_mem.data(), v_mem.data(), num_params,
                          F(lr), F(0.9), F(0.95), F(1e-8), F(wd), step);
    }
};

using GPTCPU = GPTCPU_T<float>;
