// gpt.h — shared pieces used by both the CPU and the CUDA implementation:
// the model config, the memory layout of parameters and activations,
// a byte-level tokenizer/data loader, a tiny RNG and the sampler.
//
// Design choice (borrowed from llm.c): every parameter tensor lives in ONE
// contiguous float buffer, and every activation tensor in another. That makes
// the optimizer a single loop, makes copying CPU <-> GPU a single memcpy, and
// makes the CPU and GPU versions trivially comparable element by element.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// ----------------------------------------------------------------------------
// Configuration

struct Config {
    int vocab_size = 256;  // byte-level tokenizer: every byte is a token
    int block_size = 128;  // max sequence length T
    int n_layer = 4;       // L
    int n_head = 4;        // NH
    int n_embd = 128;      // C (must be divisible by n_head)
};

// ----------------------------------------------------------------------------
// Parameter layout. Shapes follow GPT-2. Weight matrices are stored as
// (out_features, in_features), row-major, exactly like PyTorch's nn.Linear.

enum ParamId {
    P_WTE,      // (V, C)        token embedding, also reused as the output head ("weight tying")
    P_WPE,      // (T, C)        position embedding
    P_LN1W,     // (L, C)
    P_LN1B,     // (L, C)
    P_QKVW,     // (L, 3C, C)
    P_QKVB,     // (L, 3C)
    P_ATTPROJW, // (L, C, C)
    P_ATTPROJB, // (L, C)
    P_LN2W,     // (L, C)
    P_LN2B,     // (L, C)
    P_FCW,      // (L, 4C, C)
    P_FCB,      // (L, 4C)
    P_FCPROJW,  // (L, C, 4C)
    P_FCPROJB,  // (L, C)
    P_LNFW,     // (C)
    P_LNFB,     // (C)
    NUM_PARAM_TENSORS
};

inline void param_sizes(const Config& c, size_t s[NUM_PARAM_TENSORS]) {
    size_t V = c.vocab_size, T = c.block_size, L = c.n_layer, C = c.n_embd;
    s[P_WTE] = V * C;        s[P_WPE] = T * C;
    s[P_LN1W] = L * C;       s[P_LN1B] = L * C;
    s[P_QKVW] = L * 3 * C * C; s[P_QKVB] = L * 3 * C;
    s[P_ATTPROJW] = L * C * C; s[P_ATTPROJB] = L * C;
    s[P_LN2W] = L * C;       s[P_LN2B] = L * C;
    s[P_FCW] = L * 4 * C * C;  s[P_FCB] = L * 4 * C;
    s[P_FCPROJW] = L * C * 4 * C; s[P_FCPROJB] = L * C;
    s[P_LNFW] = C;           s[P_LNFB] = C;
}

// Pointers into one big buffer. Works for host or device memory alike.
// Templated on the scalar type so the gradient check can run in double.
template <typename F> struct ParamsT { F* t[NUM_PARAM_TENSORS]; };
using Params = ParamsT<float>;

template <typename F>
inline size_t point_into(F* base, const size_t* sizes, int n, F** out) {
    size_t off = 0;
    for (int i = 0; i < n; i++) { out[i] = base + off; off += sizes[i]; }
    return off;
}

// ----------------------------------------------------------------------------
// Activation layout: everything the forward pass computes that the backward
// pass needs. Shapes use B = batch size, T = sequence length.

enum ActId {
    A_ENCODED,   // (B, T, C)       token emb + pos emb
    A_LN1,       // (L, B, T, C)
    A_LN1_MEAN,  // (L, B, T)
    A_LN1_RSTD,  // (L, B, T)
    A_QKV,       // (L, B, T, 3C)
    A_ATTY,      // (L, B, T, C)    attention output before projection
    A_PREATT,    // (L, B, NH, T, T) raw scores q.k/sqrt(d)
    A_ATT,       // (L, B, NH, T, T) softmaxed scores
    A_ATTPROJ,   // (L, B, T, C)
    A_RESIDUAL2, // (L, B, T, C)
    A_LN2,       // (L, B, T, C)
    A_LN2_MEAN,  // (L, B, T)
    A_LN2_RSTD,  // (L, B, T)
    A_FCH,       // (L, B, T, 4C)
    A_FCH_GELU,  // (L, B, T, 4C)
    A_FCPROJ,    // (L, B, T, C)
    A_RESIDUAL3, // (L, B, T, C)    output of each block
    A_LNF,       // (B, T, C)
    A_LNF_MEAN,  // (B, T)
    A_LNF_RSTD,  // (B, T)
    A_LOGITS,    // (B, T, V)
    A_PROBS,     // (B, T, V)
    A_LOSSES,    // (B, T)
    NUM_ACT_TENSORS
};

inline void act_sizes(const Config& c, int B, int T, size_t s[NUM_ACT_TENSORS]) {
    size_t V = c.vocab_size, L = c.n_layer, C = c.n_embd, NH = c.n_head;
    size_t BT = (size_t)B * T;
    s[A_ENCODED] = BT * C;
    s[A_LN1] = L * BT * C;  s[A_LN1_MEAN] = L * BT;  s[A_LN1_RSTD] = L * BT;
    s[A_QKV] = L * BT * 3 * C;
    s[A_ATTY] = L * BT * C;
    s[A_PREATT] = L * B * NH * T * T;
    s[A_ATT] = L * B * NH * T * T;
    s[A_ATTPROJ] = L * BT * C;
    s[A_RESIDUAL2] = L * BT * C;
    s[A_LN2] = L * BT * C;  s[A_LN2_MEAN] = L * BT;  s[A_LN2_RSTD] = L * BT;
    s[A_FCH] = L * BT * 4 * C;
    s[A_FCH_GELU] = L * BT * 4 * C;
    s[A_FCPROJ] = L * BT * C;
    s[A_RESIDUAL3] = L * BT * C;
    s[A_LNF] = BT * C;  s[A_LNF_MEAN] = BT;  s[A_LNF_RSTD] = BT;
    s[A_LOGITS] = BT * V;
    s[A_PROBS] = BT * V;
    s[A_LOSSES] = BT;
}

template <typename F> struct ActsT { F* t[NUM_ACT_TENSORS]; };
using Acts = ActsT<float>;

// ----------------------------------------------------------------------------
// Random numbers: a tiny xorshift so CPU and GPU runs start from identical
// weights regardless of platform.

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next_u32() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return (uint32_t)((s * 0x2545F4914F6CDD1Dull) >> 32); }
    float uniform() { return (next_u32() >> 8) / 16777216.0f; }  // [0, 1)
    float normal() {  // Box-Muller
        float u1 = uniform(), u2 = uniform();
        if (u1 < 1e-7f) u1 = 1e-7f;
        return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
    }
};

// GPT-2 initialisation: N(0, 0.02) for weights, zeros for biases, ones for
// LayerNorm gains, and the residual projections scaled by 1/sqrt(2L) so the
// residual stream does not grow with depth.
template <typename F>
inline void init_params(const Config& c, const ParamsT<F>& p, const size_t* sizes, uint64_t seed) {
    Rng rng(seed);
    float res_std = 0.02f / sqrtf(2.0f * c.n_layer);
    for (int i = 0; i < NUM_PARAM_TENSORS; i++) {
        F* w = p.t[i];
        for (size_t j = 0; j < sizes[i]; j++) {
            switch (i) {
                case P_LN1W: case P_LN2W: case P_LNFW: w[j] = 1.0f; break;
                case P_QKVB: case P_ATTPROJB: case P_FCB: case P_FCPROJB:
                case P_LN1B: case P_LN2B: case P_LNFB: w[j] = 0.0f; break;
                case P_ATTPROJW: case P_FCPROJW: w[j] = res_std * rng.normal(); break;
                default: w[j] = 0.02f * rng.normal();
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Tokenizer + data loader. Byte-level: token id == byte value, so there is no
// vocabulary file and decoding is just casting back to char. (A BPE tokenizer
// is a good follow-up exercise; see README.)

struct DataLoader {
    std::vector<int> tokens;
    int B, T;
    size_t pos = 0;
    std::vector<int> inputs, targets;
    Rng rng;

    DataLoader(const std::vector<int>& toks, int B_, int T_, uint64_t seed)
        : tokens(toks), B(B_), T(T_), inputs(B_ * T_), targets(B_ * T_), rng(seed) {}

    // Sample B random windows of length T+1; targets are inputs shifted by one.
    void next_batch() {
        size_t max_start = tokens.size() - T - 1;
        for (int b = 0; b < B; b++) {
            size_t start = rng.next_u32() % max_start;
            for (int t = 0; t < T; t++) {
                inputs[b * T + t] = tokens[start + t];
                targets[b * T + t] = tokens[start + t + 1];
            }
        }
    }
};

inline std::vector<int> load_tokens(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "could not open %s (run data/prepare.sh)\n", path); exit(1); }
    std::vector<int> toks;
    int ch;
    while ((ch = fgetc(f)) != EOF) toks.push_back((unsigned char)ch);
    fclose(f);
    return toks;
}

// Split into train (first 90%) and validation (last 10%).
inline void split_tokens(const std::vector<int>& all, std::vector<int>& train, std::vector<int>& val) {
    size_t n = all.size() * 9 / 10;
    train.assign(all.begin(), all.begin() + n);
    val.assign(all.begin() + n, all.end());
}

// Sample a token from a probability row (already softmaxed).
template <typename F>
inline int sample(const F* probs, int V, float coin) {
    float cdf = 0.0f;
    for (int i = 0; i < V; i++) { cdf += (float)probs[i]; if (coin < cdf) return i; }
    return V - 1;
}

inline size_t count_params(const Config& c) {
    size_t s[NUM_PARAM_TENSORS]; param_sizes(c, s);
    size_t n = 0; for (int i = 0; i < NUM_PARAM_TENSORS; i++) n += s[i];
    return n;
}
