// cpu_ops.h — the reference implementation of every layer, forward and
// backward, as plain loops. Slow but obvious. The CUDA kernels in gpu_ops.cuh
// are checked against these functions.
//
// All functions are templated on the scalar type F: float for training,
// double for the finite-difference gradient check (tests/).
//
// Convention: backward functions ACCUMULATE (+=) into gradient buffers, so the
// caller must zero gradients before each backward pass. This matters because
// some tensors feed into two places (e.g. the residual stream) and their
// gradients must be summed.
#pragma once
#include <cmath>
#include <cstring>

namespace cpu {

// out[b,t,:] = wte[token] + wpe[t]
template <typename F>
inline void encoder_forward(F* out, const int* inp, const F* wte, const F* wpe, int B, int T, int C) {
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++) {
            F* o = out + (b * T + t) * C;
            const F* we = wte + inp[b * T + t] * C;
            const F* pe = wpe + t * C;
            for (int i = 0; i < C; i++) o[i] = we[i] + pe[i];
        }
}

template <typename F>
inline void encoder_backward(F* dwte, F* dwpe, const F* dout, const int* inp, int B, int T, int C) {
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++) {
            const F* d = dout + (b * T + t) * C;
            F* dwe = dwte + inp[b * T + t] * C;
            F* dpe = dwpe + t * C;
            for (int i = 0; i < C; i++) { dwe[i] += d[i]; dpe[i] += d[i]; }
        }
}

// LayerNorm: y = (x - mean) / sqrt(var + eps) * w + b, over the last dim.
// We cache mean and rstd = 1/sqrt(var+eps) for the backward pass.
template <typename F>
inline void layernorm_forward(F* out, F* mean, F* rstd, const F* inp,
                              const F* w, const F* b, int N, int C) {
    const F eps = F(1e-5);
    for (int n = 0; n < N; n++) {
        const F* x = inp + n * C;
        F m = F(0);
        for (int i = 0; i < C; i++) m += x[i];
        m /= C;
        F v = F(0);
        for (int i = 0; i < C; i++) { F d = x[i] - m; v += d * d; }
        v /= C;
        F s = F(1) / std::sqrt(v + eps);
        F* o = out + n * C;
        for (int i = 0; i < C; i++) o[i] = (x[i] - m) * s * w[i] + b[i];
        mean[n] = m; rstd[n] = s;
    }
}

// With xhat = (x - mean) * rstd and g = dout * w:
//   dx = rstd * (g - mean(g) - xhat * mean(g * xhat))
//   dw += dout * xhat,  db += dout
template <typename F>
inline void layernorm_backward(F* dinp, F* dw, F* db, const F* dout, const F* inp,
                               const F* w, const F* mean, const F* rstd, int N, int C) {
    for (int n = 0; n < N; n++) {
        const F* x = inp + n * C;
        const F* d = dout + n * C;
        F m = mean[n], s = rstd[n];
        F g_mean = F(0), gx_mean = F(0);
        for (int i = 0; i < C; i++) {
            F xhat = (x[i] - m) * s;
            F g = d[i] * w[i];
            g_mean += g; gx_mean += g * xhat;
        }
        g_mean /= C; gx_mean /= C;
        F* dx = dinp + n * C;
        for (int i = 0; i < C; i++) {
            F xhat = (x[i] - m) * s;
            F g = d[i] * w[i];
            db[i] += d[i];
            dw[i] += d[i] * xhat;
            dx[i] += s * (g - g_mean - xhat * gx_mean);
        }
    }
}

// Linear layer: out[n, o] = bias[o] + sum_i inp[n, i] * w[o, i]
// inp is (N, IC), w is (OC, IC), out is (N, OC).
template <typename F>
inline void matmul_forward(F* out, const F* inp, const F* w, const F* bias, int N, int IC, int OC) {
    for (int n = 0; n < N; n++)
        for (int o = 0; o < OC; o++) {
            F acc = bias ? bias[o] : F(0);
            const F* x = inp + n * IC;
            const F* wr = w + o * IC;
            for (int i = 0; i < IC; i++) acc += x[i] * wr[i];
            out[n * OC + o] = acc;
        }
}

// dinp = dout @ w ;  dw = dout^T @ inp ;  dbias = sum over rows of dout
template <typename F>
inline void matmul_backward(F* dinp, F* dw, F* dbias, const F* dout, const F* inp,
                            const F* w, int N, int IC, int OC) {
    for (int n = 0; n < N; n++)
        for (int o = 0; o < OC; o++) {
            F d = dout[n * OC + o];
            const F* wr = w + o * IC;
            F* dx = dinp + n * IC;
            for (int i = 0; i < IC; i++) dx[i] += d * wr[i];
        }
    for (int o = 0; o < OC; o++) {
        F* dwr = dw + o * IC;
        for (int n = 0; n < N; n++) {
            F d = dout[n * OC + o];
            const F* x = inp + n * IC;
            for (int i = 0; i < IC; i++) dwr[i] += d * x[i];
            if (dbias) dbias[o] += d;
        }
    }
}

// Causal multi-head self-attention.
// inp is qkv (B, T, 3C) laid out as [q | k | v]; each of q, k, v is split into
// NH heads of size hs = C / NH. For each head and query position t:
//   preatt[t2] = q_t . k_t2 / sqrt(hs)     for t2 <= t (causal mask)
//   att = softmax(preatt)
//   out_t = sum_t2 att[t2] * v_t2
template <typename F>
inline void attention_forward(F* out, F* preatt, F* att, const F* inp, int B, int T, int C, int NH) {
    int C3 = 3 * C, hs = C / NH;
    F scale = F(1) / std::sqrt(F(hs));
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            for (int h = 0; h < NH; h++) {
                const F* q = inp + (b * T + t) * C3 + h * hs;
                F* pre = preatt + ((b * NH + h) * T + t) * T;
                F* a = att + ((b * NH + h) * T + t) * T;
                F maxv = F(-1e30);
                for (int t2 = 0; t2 <= t; t2++) {
                    const F* k = inp + (b * T + t2) * C3 + C + h * hs;
                    F dot = F(0);
                    for (int i = 0; i < hs; i++) dot += q[i] * k[i];
                    dot *= scale;
                    pre[t2] = dot;
                    if (dot > maxv) maxv = dot;
                }
                F sum = F(0);
                for (int t2 = 0; t2 <= t; t2++) { F e = std::exp(pre[t2] - maxv); a[t2] = e; sum += e; }
                for (int t2 = 0; t2 < T; t2++) {
                    if (t2 <= t) a[t2] /= sum;
                    else { a[t2] = F(0); pre[t2] = F(0); }  // masked: keep buffers deterministic
                }
                F* o = out + (b * T + t) * C + h * hs;
                for (int i = 0; i < hs; i++) o[i] = F(0);
                for (int t2 = 0; t2 <= t; t2++) {
                    const F* v = inp + (b * T + t2) * C3 + 2 * C + h * hs;
                    for (int i = 0; i < hs; i++) o[i] += a[t2] * v[i];
                }
            }
}

// Backward through the three steps above, in reverse:
//   datt[t2] = dout_t . v_t2,   dv_t2 += att[t2] * dout_t
//   softmax backward: dpre[t2] = att[t2] * (datt[t2] - sum_j att[j] * datt[j])
//   dq_t += sum dpre[t2] * k_t2 * scale,   dk_t2 += dpre[t2] * q_t * scale
template <typename F>
inline void attention_backward(F* dinp, const F* dout, const F* inp, const F* att,
                               int B, int T, int C, int NH) {
    int C3 = 3 * C, hs = C / NH;
    F scale = F(1) / std::sqrt(F(hs));
    F* datt = new F[T];
    for (int b = 0; b < B; b++)
        for (int t = 0; t < T; t++)
            for (int h = 0; h < NH; h++) {
                const F* a = att + ((b * NH + h) * T + t) * T;
                const F* d = dout + (b * T + t) * C + h * hs;
                const F* q = inp + (b * T + t) * C3 + h * hs;
                F* dq = dinp + (b * T + t) * C3 + h * hs;
                F dot_sum = F(0);
                for (int t2 = 0; t2 <= t; t2++) {
                    const F* v = inp + (b * T + t2) * C3 + 2 * C + h * hs;
                    F* dv = dinp + (b * T + t2) * C3 + 2 * C + h * hs;
                    F s = F(0);
                    for (int i = 0; i < hs; i++) { s += d[i] * v[i]; dv[i] += a[t2] * d[i]; }
                    datt[t2] = s;
                    dot_sum += a[t2] * s;
                }
                for (int t2 = 0; t2 <= t; t2++) {
                    F dpre = a[t2] * (datt[t2] - dot_sum) * scale;
                    const F* k = inp + (b * T + t2) * C3 + C + h * hs;
                    F* dk = dinp + (b * T + t2) * C3 + C + h * hs;
                    for (int i = 0; i < hs; i++) { dq[i] += dpre * k[i]; dk[i] += dpre * q[i]; }
                }
            }
    delete[] datt;
}

// GELU, tanh approximation (as in GPT-2).
template <typename F>
inline void gelu_forward(F* out, const F* inp, int N) {
    for (int i = 0; i < N; i++) {
        F x = inp[i];
        out[i] = F(0.5) * x * (F(1) + std::tanh(F(0.7978845608) /* sqrt(2/pi) */ * (x + F(0.044715) * x * x * x)));
    }
}

template <typename F>
inline void gelu_backward(F* dinp, const F* inp, const F* dout, int N) {
    for (int i = 0; i < N; i++) {
        F x = inp[i];
        F u = F(0.7978845608) * (x + F(0.044715) * x * x * x);
        F th = std::tanh(u);
        F sech2 = F(1) - th * th;
        F du = F(0.7978845608) * (F(1) + F(3) * F(0.044715) * x * x);
        dinp[i] += dout[i] * (F(0.5) * (F(1) + th) + F(0.5) * x * sech2 * du);
    }
}

template <typename F>
inline void residual_forward(F* out, const F* a, const F* b, int N) {
    for (int i = 0; i < N; i++) out[i] = a[i] + b[i];
}

// The gradient of a sum flows unchanged into both inputs.
template <typename F>
inline void residual_backward(F* da, F* db, const F* dout, int N) {
    for (int i = 0; i < N; i++) { da[i] += dout[i]; db[i] += dout[i]; }
}

template <typename F>
inline void softmax_forward(F* probs, const F* logits, int N, int V) {
    for (int n = 0; n < N; n++) {
        const F* l = logits + n * V;
        F* p = probs + n * V;
        F maxv = F(-1e30);
        for (int i = 0; i < V; i++) if (l[i] > maxv) maxv = l[i];
        F sum = F(0);
        for (int i = 0; i < V; i++) { p[i] = std::exp(l[i] - maxv); sum += p[i]; }
        for (int i = 0; i < V; i++) p[i] /= sum;
    }
}

template <typename F>
// A target of -1 means "no target here" (PyTorch calls this ignore_index):
// the position gets loss 0 and no gradient. Translation training uses it so
// the model is only graded on the translation, not on the source sentence.
inline void crossentropy_forward(F* losses, const F* probs, const int* targets, int N, int V) {
    for (int n = 0; n < N; n++) losses[n] = targets[n] < 0 ? F(0) : -std::log(probs[n * V + targets[n]]);
}

// Softmax + cross-entropy together have the famously simple gradient
//   dlogits = (probs - onehot(target)) * dloss
template <typename F>
inline void crossentropy_softmax_backward(F* dlogits, const F* dlosses, const F* probs,
                                          const int* targets, int N, int V) {
    for (int n = 0; n < N; n++) {
        if (targets[n] < 0) continue;  // ignored position: no gradient
        const F* p = probs + n * V;
        F* dl = dlogits + n * V;
        for (int i = 0; i < V; i++) dl[i] += (p[i] - (i == targets[n] ? F(1) : F(0))) * dlosses[n];
    }
}

// AdamW. m and v are running averages of the gradient and squared gradient;
// weight decay is applied directly to the weights ("decoupled").
template <typename F>
inline void adamw_update(F* params, const F* grads, F* m, F* v, size_t n, F lr,
                         F beta1, F beta2, F eps, F wd, int step) {
    F bc1 = F(1) - std::pow(beta1, F(step));
    F bc2 = F(1) - std::pow(beta2, F(step));
    for (size_t i = 0; i < n; i++) {
        F g = grads[i];
        m[i] = beta1 * m[i] + (F(1) - beta1) * g;
        v[i] = beta2 * v[i] + (F(1) - beta2) * g * g;
        F mhat = m[i] / bc1, vhat = v[i] / bc2;
        params[i] -= lr * (mhat / (std::sqrt(vhat) + eps) + wd * params[i]);
    }
}

}  // namespace cpu
