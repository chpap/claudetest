// gpu_ops.cuh — hand-written CUDA kernels, one (or two) per layer, each the
// GPU twin of a function in cpu_ops.h. They aim to be easy to read and easy
// to check, not maximally fast; ideas for making them faster are in README.md.
//
// Target: any GPU from Pascal (GTX 10xx, sm_61) onwards, fp32 everywhere.
//
// Same convention as the CPU code: backward kernels ACCUMULATE into gradient
// buffers (+=), and the caller zeroes them before each backward pass. Where
// several threads add into the same gradient element we use atomicAdd.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define cudaCheck(call)                                                                  \
    do {                                                                                 \
        cudaError_t err_ = (call);                                                       \
        if (err_ != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), __FILE__, \
                    __LINE__);                                                           \
            exit(1);                                                                     \
        }                                                                                \
    } while (0)

inline int ceil_div(long a, long b) { return (int)((a + b - 1) / b); }

namespace gpu {

// ----------------------------------------------------------------------------
// Warp-level reduction. A warp is 32 threads that execute in lockstep; the
// __shfl_xor_sync intrinsic lets them read each other's registers directly,
// so a 32-way sum takes 5 steps and no shared memory.

__device__ inline float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}
__device__ inline float warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
}

// ----------------------------------------------------------------------------
// Encoder: one thread per output element.

__global__ void encoder_forward_kernel(float* out, const int* inp, const float* wte, const float* wpe,
                                       int BT, int T, int C) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)BT * C) return;
    int bt = idx / C, i = idx % C, t = bt % T;
    out[idx] = wte[inp[bt] * C + i] + wpe[t * C + i];
}

// The same token can appear many times in a batch, so several threads may
// update the same row of dwte: atomicAdd makes that safe.
__global__ void encoder_backward_kernel(float* dwte, float* dwpe, const float* dout, const int* inp,
                                        int BT, int T, int C) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)BT * C) return;
    int bt = idx / C, i = idx % C, t = bt % T;
    atomicAdd(&dwte[inp[bt] * C + i], dout[idx]);
    atomicAdd(&dwpe[t * C + i], dout[idx]);
}

// ----------------------------------------------------------------------------
// LayerNorm: one warp per row. Each lane handles C/32 elements and the warp
// combines partial sums with warp_sum.

__global__ void layernorm_forward_kernel(float* out, float* mean, float* rstd, const float* inp,
                                         const float* w, const float* b, int N, int C) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= N) return;
    const float* x = inp + (long)row * C;
    float s = 0.0f;
    for (int i = lane; i < C; i += 32) s += x[i];
    float m = warp_sum(s) / C;
    float v = 0.0f;
    for (int i = lane; i < C; i += 32) { float d = x[i] - m; v += d * d; }
    float r = rsqrtf(warp_sum(v) / C + 1e-5f);
    float* o = out + (long)row * C;
    for (int i = lane; i < C; i += 32) o[i] = (x[i] - m) * r * w[i] + b[i];
    if (lane == 0) { mean[row] = m; rstd[row] = r; }
}

__global__ void layernorm_backward_kernel(float* dinp, float* dw, float* db, const float* dout,
                                          const float* inp, const float* w, const float* mean,
                                          const float* rstd, int N, int C) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= N) return;
    const float* x = inp + (long)row * C;
    const float* d = dout + (long)row * C;
    float m = mean[row], r = rstd[row];
    float g_sum = 0.0f, gx_sum = 0.0f;
    for (int i = lane; i < C; i += 32) {
        float xhat = (x[i] - m) * r;
        float g = d[i] * w[i];
        g_sum += g; gx_sum += g * xhat;
    }
    float g_mean = warp_sum(g_sum) / C, gx_mean = warp_sum(gx_sum) / C;
    float* dx = dinp + (long)row * C;
    for (int i = lane; i < C; i += 32) {
        float xhat = (x[i] - m) * r;
        float g = d[i] * w[i];
        dx[i] += r * (g - g_mean - xhat * gx_mean);
        // Every row contributes to dw and db, so these need atomics. (A faster
        // version would reduce in shared memory first; see README.)
        atomicAdd(&dw[i], d[i] * xhat);
        atomicAdd(&db[i], d[i]);
    }
}

// ----------------------------------------------------------------------------
// Matrix multiply — the workhorse; ~all of the FLOPs live here.
//
// out[m, n] = beta * out[m, n] + sum_k A(m, k) * B(k, n)
//
// A and B are read through strides, so the same kernel computes X @ W^T,
// dY @ W and dY^T @ X without materialising any transposes:
//   A(m, k) = A[m * a_m + k * a_k],   B(k, n) = B[k * b_k + n * b_n]
//
// Tiling: each 16x16 thread block computes a 16x16 tile of `out`. It walks
// along K in steps of 16, each time loading a 16x16 tile of A and of B into
// shared memory once, then every thread reuses those 2*16 values 16 times.
// That cuts global memory traffic by 16x compared to the naive kernel.

#define TILE 16

__global__ void matmul_kernel(float* out, const float* A, const float* B, int M, int N, int K,
                              long a_m, long a_k, long b_k, long b_n, float beta) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1];  // +1 padding avoids shared-memory bank conflicts
    int m = blockIdx.y * TILE + threadIdx.y;
    int n = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        int ka = k0 + threadIdx.x, kb = k0 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (m < M && ka < K) ? A[m * a_m + ka * a_k] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (kb < K && n < N) ? B[kb * b_k + n * b_n] : 0.0f;
        __syncthreads();  // wait until the whole tile is loaded
        for (int k = 0; k < TILE; k++) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();  // wait before overwriting the tile in the next iteration
    }
    if (m < M && n < N) {
        float* o = out + (long)m * N + n;
        *o = beta == 0.0f ? acc : beta * *o + acc;
    }
}

// out[n, o] += bias[o]
__global__ void add_bias_kernel(float* out, const float* bias, int N, int OC) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (long)N * OC) out[idx] += bias[idx % OC];
}

// dbias[o] += sum_n dout[n, o]. One thread per column; adjacent threads read
// adjacent addresses, so the loads are coalesced.
__global__ void bias_backward_kernel(float* dbias, const float* dout, int N, int OC) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= OC) return;
    float s = 0.0f;
    for (int n = 0; n < N; n++) s += dout[(long)n * OC + o];
    dbias[o] += s;
}

inline void launch_matmul(float* out, const float* A, const float* B, int M, int N, int K,
                          long a_m, long a_k, long b_k, long b_n, float beta) {
    dim3 block(TILE, TILE), grid(ceil_div(N, TILE), ceil_div(M, TILE));
    matmul_kernel<<<grid, block>>>(out, A, B, M, N, K, a_m, a_k, b_k, b_n, beta);
    cudaCheck(cudaGetLastError());
}

// Linear layer forward: out(N, OC) = inp(N, IC) @ w(OC, IC)^T + bias
inline void matmul_forward(float* out, const float* inp, const float* w, const float* bias, int N, int IC, int OC) {
    launch_matmul(out, inp, w, N, OC, IC, /*a_m*/ IC, /*a_k*/ 1, /*b_k*/ 1, /*b_n*/ IC, 0.0f);
    if (bias) add_bias_kernel<<<ceil_div((long)N * OC, 256), 256>>>(out, bias, N, OC);
}

// dinp(N, IC) += dout(N, OC) @ w(OC, IC);  dw(OC, IC) += dout^T @ inp;  dbias += colsum(dout)
inline void matmul_backward(float* dinp, float* dw, float* dbias, const float* dout, const float* inp,
                            const float* w, int N, int IC, int OC) {
    launch_matmul(dinp, dout, w, N, IC, OC, /*a_m*/ OC, /*a_k*/ 1, /*b_k*/ IC, /*b_n*/ 1, 1.0f);
    launch_matmul(dw, dout, inp, OC, IC, N, /*a_m*/ 1, /*a_k*/ OC, /*b_k*/ IC, /*b_n*/ 1, 1.0f);
    if (dbias) bias_backward_kernel<<<ceil_div(OC, 256), 256>>>(dbias, dout, N, OC);
}

// ----------------------------------------------------------------------------
// Attention: one thread per (batch, head, query position t). Simple and
// correct; a real implementation (FlashAttention) tiles this much more
// cleverly. Rows near the end of the sequence do more work than early ones.

__global__ void attention_forward_kernel(float* out, float* preatt, float* att, const float* inp,
                                         int B, int T, int C, int NH) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T) return;
    int t = idx % T, h = (idx / T) % NH, b = idx / (NH * T);
    int C3 = 3 * C, hs = C / NH;
    float scale = rsqrtf((float)hs);
    const float* q = inp + ((long)b * T + t) * C3 + h * hs;
    float* pre = preatt + (((long)b * NH + h) * T + t) * T;
    float* a = att + (((long)b * NH + h) * T + t) * T;

    float maxv = -1e30f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float* k = inp + ((long)b * T + t2) * C3 + C + h * hs;
        float dot = 0.0f;
        for (int i = 0; i < hs; i++) dot += q[i] * k[i];
        dot *= scale;
        pre[t2] = dot;
        maxv = fmaxf(maxv, dot);
    }
    float sum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) { float e = expf(pre[t2] - maxv); a[t2] = e; sum += e; }
    float inv = 1.0f / sum;
    for (int t2 = 0; t2 < T; t2++) {
        if (t2 <= t) a[t2] *= inv;
        else { a[t2] = 0.0f; pre[t2] = 0.0f; }
    }
    float* o = out + ((long)b * T + t) * C + h * hs;
    for (int i = 0; i < hs; i++) {
        float acc = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) acc += a[t2] * inp[((long)b * T + t2) * C3 + 2 * C + h * hs + i];
        o[i] = acc;
    }
}

// Each query row t writes to its own dq, but to the dk and dv of every
// earlier position t2, which other rows also write to: hence atomicAdd.
__global__ void attention_backward_kernel(float* dinp, const float* dout, const float* inp, const float* att,
                                          int B, int T, int C, int NH) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T) return;
    int t = idx % T, h = (idx / T) % NH, b = idx / (NH * T);
    int C3 = 3 * C, hs = C / NH;
    float scale = rsqrtf((float)hs);
    const float* a = att + (((long)b * NH + h) * T + t) * T;
    const float* d = dout + ((long)b * T + t) * C + h * hs;
    const float* q = inp + ((long)b * T + t) * C3 + h * hs;
    float* dq = dinp + ((long)b * T + t) * C3 + h * hs;

    // dot_sum = sum_t2 att[t2] * datt[t2], needed by the softmax backward
    float dot_sum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float* v = inp + ((long)b * T + t2) * C3 + 2 * C + h * hs;
        float* dv = dinp + ((long)b * T + t2) * C3 + 2 * C + h * hs;
        float datt = 0.0f;
        for (int i = 0; i < hs; i++) { datt += d[i] * v[i]; atomicAdd(&dv[i], a[t2] * d[i]); }
        dot_sum += a[t2] * datt;
    }
    for (int t2 = 0; t2 <= t; t2++) {
        const float* v = inp + ((long)b * T + t2) * C3 + 2 * C + h * hs;
        const float* k = inp + ((long)b * T + t2) * C3 + C + h * hs;
        float* dk = dinp + ((long)b * T + t2) * C3 + C + h * hs;
        float datt = 0.0f;  // recomputed rather than stored: trades FLOPs for memory
        for (int i = 0; i < hs; i++) datt += d[i] * v[i];
        float dpre = a[t2] * (datt - dot_sum) * scale;
        for (int i = 0; i < hs; i++) { dq[i] += dpre * k[i]; atomicAdd(&dk[i], dpre * q[i]); }
    }
}

// ----------------------------------------------------------------------------
// Elementwise kernels.

__global__ void gelu_forward_kernel(float* out, const float* inp, long N) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float x = inp[i];
    out[i] = 0.5f * x * (1.0f + tanhf(0.7978845608f /* sqrt(2/pi) */ * (x + 0.044715f * x * x * x)));
}

__global__ void gelu_backward_kernel(float* dinp, const float* inp, const float* dout, long N) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float x = inp[i];
    float th = tanhf(0.7978845608f * (x + 0.044715f * x * x * x));
    float du = 0.7978845608f * (1.0f + 3.0f * 0.044715f * x * x);
    dinp[i] += dout[i] * (0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * du);
}

__global__ void residual_forward_kernel(float* out, const float* a, const float* b, long N) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

__global__ void residual_backward_kernel(float* da, float* db, const float* dout, long N) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) { da[i] += dout[i]; db[i] += dout[i]; }
}

// ----------------------------------------------------------------------------
// Softmax + cross-entropy: one warp per row of V logits.

__global__ void softmax_crossentropy_forward_kernel(float* probs, float* losses, const float* logits,
                                                    const int* targets, int N, int V) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= N) return;
    const float* l = logits + (long)row * V;
    float* p = probs + (long)row * V;
    float m = -1e30f;
    for (int i = lane; i < V; i += 32) m = fmaxf(m, l[i]);
    m = warp_max(m);
    float s = 0.0f;
    for (int i = lane; i < V; i += 32) { float e = expf(l[i] - m); p[i] = e; s += e; }
    float inv = 1.0f / warp_sum(s);
    for (int i = lane; i < V; i += 32) p[i] *= inv;
    if (targets && lane == 0) losses[row] = targets[row] < 0 ? 0.0f : -logf(p[targets[row]]);  // -1 = ignored
}

// dlogits += (probs - onehot(target)) * dloss, with dloss = 1/(number of real
// targets) for every row that has one, and nothing for ignored rows (target -1).
__global__ void crossentropy_softmax_backward_kernel(float* dlogits, const float* probs, const int* targets,
                                                     float dloss, int N, int V) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)N * V) return;
    int n = idx / V, i = idx % V;
    if (targets[n] < 0) return;
    dlogits[idx] += (probs[idx] - (i == targets[n] ? 1.0f : 0.0f)) * dloss;
}

// ----------------------------------------------------------------------------
// AdamW, one thread per parameter.

__global__ void adamw_kernel(float* params, const float* grads, float* m, float* v, long n, float lr,
                             float beta1, float beta2, float bc1, float bc2, float eps, float wd) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grads[i];
    float mi = beta1 * m[i] + (1.0f - beta1) * g;
    float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
    m[i] = mi; v[i] = vi;
    params[i] -= lr * ((mi / bc1) / (sqrtf(vi / bc2) + eps) + wd * params[i]);
}

}  // namespace gpu
