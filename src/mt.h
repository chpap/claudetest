// mt.h — machine translation on top of the same tiny GPT.
//
// The idea: a decoder-only language model can translate if every training
// example looks like
//
//     <to-lang tag> source sentence <SEP> translated sentence <EOS>
//
// and the loss only counts the bytes AFTER <SEP>. The model reads the source
// "for free" and is graded only on producing the translation. At inference
// time we feed "<tag> source <SEP>" and let it continue until it emits <EOS>.
// This is exactly how instruction-tuned LLMs are trained to translate, just
// without the pretraining and at a tiny scale.
//
// The special tokens are control bytes that never occur in cleaned text, so
// the byte-level vocabulary (V = 256) does not need to grow.
//
// This header is shared by the CPU (mt_cpu) and GPU (mt_gpu) programs; it is
// templated on the model type, which only needs forward/backward/update plus
// probs_row/get_params/set_params.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include "gpt.h"

namespace mt {

// ----------------------------------------------------------------------------
// Special tokens (control bytes)

constexpr int TOK_TO_A = 0x01;  // "translate into language A" (column 1 of the TSV)
constexpr int TOK_TO_B = 0x02;  // "translate into language B" (column 2)
constexpr int TOK_SEP = 0x1D;   // ASCII "group separator": end of the source
constexpr int TOK_EOS = 0x04;   // ASCII "end of transmission": end of the translation

// ----------------------------------------------------------------------------
// Data: a TSV of sentence pairs, "language A <TAB> language B", one per line,
// written by data/prepare_translation.py.

struct Pair { std::string a, b; };

inline std::vector<Pair> load_pairs(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "could not open %s (run data/prepare_translation.py)\n", path.c_str()); exit(1); }
    std::vector<Pair> pairs;
    std::string line;
    int ch;
    auto flush = [&]() {
        size_t tab = line.find('\t');
        if (tab != std::string::npos && tab > 0 && tab + 1 < line.size())
            pairs.push_back({line.substr(0, tab), line.substr(tab + 1)});
        line.clear();
    };
    while ((ch = fgetc(f)) != EOF) {
        if (ch == '\n') flush();
        else if (ch != '\r') line.push_back((char)ch);
    }
    flush();
    fclose(f);
    return pairs;
}

// Language names for messages and --to, from data/translate/langs.txt ("en el").
inline void load_langs(const std::string& dir, std::string& la, std::string& lb) {
    la = "A"; lb = "B";
    FILE* f = fopen((dir + "/langs.txt").c_str(), "r");
    if (!f) return;
    char a[32], b[32];
    if (fscanf(f, "%31s %31s", a, b) == 2) { la = a; lb = b; }
    fclose(f);
}

// Cut a string to at most n bytes without splitting a UTF-8 character.
inline std::string utf8_truncate(const std::string& s, size_t n) {
    if (s.size() <= n) return s;
    while (n > 0 && ((unsigned char)s[n] & 0xC0) == 0x80) n--;  // continuation byte
    return s.substr(0, n);
}

// The prompt the model sees before it starts translating: <tag> src <SEP>.
inline std::vector<int> make_prompt(const std::string& src, bool to_b) {
    std::vector<int> p;
    p.push_back(to_b ? TOK_TO_B : TOK_TO_A);
    for (unsigned char c : src) p.push_back(c);
    p.push_back(TOK_SEP);
    return p;
}

// Fill one row (length T) of inputs/targets with a training example.
// Positions up to and including the source get target -1 (ignored); the
// positions from <SEP> onwards must predict the translation and then <EOS>.
// Returns false if the example does not fit in T.
inline bool make_example(const Pair& pr, bool to_b, int T, int* inp, int* tgt) {
    const std::string& src = to_b ? pr.a : pr.b;
    const std::string& dst = to_b ? pr.b : pr.a;
    std::vector<int> seq = make_prompt(src, to_b);
    size_t sep = seq.size() - 1;  // index of <SEP>
    for (unsigned char c : dst) seq.push_back(c);
    seq.push_back(TOK_EOS);
    if ((int)seq.size() > T + 1) return false;
    for (int t = 0; t < T; t++) {
        bool in = t + 1 < (int)seq.size();
        inp[t] = in ? seq[t] : TOK_EOS;  // padding; causal attention never looks ahead, so it is harmless
        tgt[t] = in && (size_t)t >= sep ? seq[t + 1] : -1;
    }
    return true;
}

// dir: 0 = into A only, 1 = into B only, 2 = both (a random direction per example).
struct PairBatcher {
    const std::vector<Pair>& pairs;
    int B, T, dir;
    std::vector<int> inputs, targets;
    Rng rng;
    size_t skipped = 0;
    PairBatcher(const std::vector<Pair>& p, int B_, int T_, int dir_, uint64_t seed)
        : pairs(p), B(B_), T(T_), dir(dir_), inputs(B_ * T_), targets(B_ * T_), rng(seed) {}
    void next_batch() {
        for (int b = 0; b < B; b++) {
            for (int tries = 0;; tries++) {
                if (tries == 10000) { fprintf(stderr, "no sentence pair fits in T=%d; use a larger --ctx\n", T); exit(1); }
                const Pair& pr = pairs[rng.next_u32() % pairs.size()];
                bool to_b = dir == 2 ? (rng.next_u32() & 1) : dir == 1;
                if (make_example(pr, to_b, T, &inputs[b * T], &targets[b * T])) break;
                skipped++;
            }
        }
    }
};

// ----------------------------------------------------------------------------
// Checkpoints: a small header (magic + config) followed by the flat parameter
// buffer, exactly as it sits in memory.

inline void save_checkpoint(const std::string& path, const Config& c, const std::vector<float>& params) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "could not write %s\n", path.c_str()); return; }
    int hdr[8] = {0x544D4754 /* "TGMT" */, 1, c.vocab_size, c.block_size, c.n_layer, c.n_head, c.n_embd, 0};
    fwrite(hdr, sizeof(int), 8, f);
    fwrite(params.data(), sizeof(float), params.size(), f);
    fclose(f);
}

inline bool load_checkpoint(const std::string& path, Config& c, std::vector<float>& params) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    int hdr[8];
    if (fread(hdr, sizeof(int), 8, f) != 8 || hdr[0] != 0x544D4754) { fclose(f); return false; }
    c.vocab_size = hdr[2]; c.block_size = hdr[3]; c.n_layer = hdr[4]; c.n_head = hdr[5]; c.n_embd = hdr[6];
    params.resize(count_params(c));
    size_t n = fread(params.data(), sizeof(float), params.size(), f);
    fclose(f);
    return n == params.size();
}

// ----------------------------------------------------------------------------
// Greedy decoding, several sentences at once: each row of the batch holds one
// prompt, and every forward pass extends every unfinished row by one byte (the
// most likely one). Like sample() in train_gpu.cu it recomputes the whole
// window per byte; a KV cache would make this much faster.

template <class Model>
std::vector<std::string> translate_batch(Model& model, const Config& cfg, int B, const std::vector<std::string>& srcs, bool to_b) {
    const int T = cfg.block_size, V = cfg.vocab_size;
    std::vector<std::string> outs(srcs.size());
    std::vector<int> ctx(B * T);
    std::vector<float> probs(V);
    for (size_t start = 0; start < srcs.size(); start += B) {
        int n = (int)std::min<size_t>(B, srcs.size() - start);
        std::vector<int> len(B, 0);
        std::vector<bool> done(B, true);
        std::fill(ctx.begin(), ctx.end(), TOK_EOS);
        for (int b = 0; b < n; b++) {
            // Leave at least half the window for the translation.
            std::vector<int> p = make_prompt(utf8_truncate(srcs[start + b], (T - 2) / 2), to_b);
            std::copy(p.begin(), p.end(), &ctx[b * T]);
            len[b] = (int)p.size();
            done[b] = false;
        }
        for (;;) {
            bool any = false;
            for (int b = 0; b < n; b++) any |= !done[b];
            if (!any) break;
            model.forward(ctx.data(), nullptr, B, T);
            for (int b = 0; b < n; b++) {
                if (done[b]) continue;
                model.probs_row(b * T + len[b] - 1, probs.data());
                int next = (int)(std::max_element(probs.begin(), probs.end()) - probs.begin());
                if (next == TOK_EOS || next < 0x09) { done[b] = true; continue; }
                outs[start + b].push_back((char)next);
                ctx[b * T + len[b]] = next;
                if (++len[b] >= T) done[b] = true;
            }
        }
    }
    return outs;
}

// ----------------------------------------------------------------------------
// chrF: the character n-gram F-score (Popović 2015), the usual metric for
// character-level models and morphologically rich languages like Greek.
// For n = 1..6 we count character n-grams shared by hypothesis and reference,
// summed over the whole test set, then combine precision P and recall R as
// F_beta = (1 + b^2) P R / (b^2 P + R) with beta = 2 (recall counts double),
// averaged over n. Whitespace is ignored, as in sacreBLEU's default. Scores
// are 0..100; numbers should be close to sacreBLEU's chrF, not identical.

inline std::u32string utf8_to_chars(const std::string& s) {
    std::u32string out;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = s[i];
        char32_t cp; int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c >> 5) == 6) { cp = c & 0x1F; len = 2; }
        else if ((c >> 4) == 14) { cp = c & 0x0F; len = 3; }
        else if ((c >> 3) == 30) { cp = c & 0x07; len = 4; }
        else { i++; continue; }  // stray byte: skip
        for (int k = 1; k < len && i + k < s.size(); k++) cp = (cp << 6) | (s[i + k] & 0x3F);
        i += len;
        if (cp != ' ' && cp != '\t' && cp != '\n') out.push_back(cp);
    }
    return out;
}

struct ChrF {
    static constexpr int N = 6;
    double hyp[N] = {}, ref[N] = {}, match[N] = {};
    void add(const std::string& h, const std::string& r) {
        std::u32string hc = utf8_to_chars(h), rc = utf8_to_chars(r);
        for (int n = 1; n <= N; n++) {
            std::unordered_map<std::u32string, int> cnt;
            for (size_t i = 0; i + n <= rc.size(); i++) cnt[rc.substr(i, n)]++;
            ref[n - 1] += rc.size() >= (size_t)n ? rc.size() - n + 1 : 0;
            hyp[n - 1] += hc.size() >= (size_t)n ? hc.size() - n + 1 : 0;
            for (size_t i = 0; i + n <= hc.size(); i++) {
                auto it = cnt.find(hc.substr(i, n));
                if (it != cnt.end() && it->second > 0) { it->second--; match[n - 1]++; }
            }
        }
    }
    double score() const {
        const double b2 = 4.0, eps = 1e-16;
        double f = 0;
        for (int n = 0; n < N; n++) {
            double p = hyp[n] > 0 ? match[n] / hyp[n] : eps;
            double r = ref[n] > 0 ? match[n] / ref[n] : eps;
            double d = b2 * p + r;
            f += d > 0 ? (1 + b2) * p * r / d : eps;
        }
        return 100.0 * f / N;
    }
};

// ----------------------------------------------------------------------------
// Command line

struct Args {
    std::string cmd = "train";
    std::string data = "data/translate";
    std::string ckpt = "mt.bin";
    std::string to;               // translate/eval: target language name (default: B)
    std::string dir = "both";     // train: a2b | b2a | both
    int steps = 20000, B = 16, T = 256, L = 6, NH = 8, C = 256;
    int eval_every = 500, n_eval = 200;
    float lr = 6e-4f, wd = 0.0f;
    bool resume = false;
};

inline void usage(const char* prog) {
    fprintf(stderr,
        "usage:\n"
        "  %s train     [--steps N] [--batch B] [--ctx T] [--layers L] [--heads NH] [--embd C]\n"
        "               [--lr X] [--wd X] [--dir a2b|b2a|both] [--eval-every N] [--resume] [--ckpt FILE] [--data DIR]\n"
        "  %s eval      [--to LANG] [--n N] [--ckpt FILE]     chrF on N test pairs (N=0: all)\n"
        "  %s translate [--to LANG] [--ckpt FILE]             translate lines from stdin\n",
        prog, prog, prog);
    exit(1);
}

inline Args parse_args(int argc, char** argv) {
    Args a;
    int i = 1;
    if (i < argc && argv[i][0] != '-') a.cmd = argv[i++];
    if (a.cmd != "train" && a.cmd != "eval" && a.cmd != "translate") usage(argv[0]);
    for (; i < argc; i++) {
        std::string k = argv[i];
        auto val = [&]() -> const char* { if (i + 1 >= argc) usage(argv[0]); return argv[++i]; };
        if (k == "--steps") a.steps = atoi(val());
        else if (k == "--batch") a.B = atoi(val());
        else if (k == "--ctx") a.T = atoi(val());
        else if (k == "--layers") a.L = atoi(val());
        else if (k == "--heads") a.NH = atoi(val());
        else if (k == "--embd") a.C = atoi(val());
        else if (k == "--lr") a.lr = atof(val());
        else if (k == "--wd") a.wd = atof(val());
        else if (k == "--dir") a.dir = val();
        else if (k == "--eval-every") a.eval_every = atoi(val());
        else if (k == "--n") a.n_eval = atoi(val());
        else if (k == "--to") a.to = val();
        else if (k == "--ckpt") a.ckpt = val();
        else if (k == "--data") a.data = val();
        else if (k == "--resume") a.resume = true;
        else usage(argv[0]);
    }
    return a;
}

// Make the model, from a checkpoint if one is wanted.
template <class Model>
Model* make_model(const Args& a, Config& cfg, bool from_ckpt) {
    std::vector<float> params;
    if (from_ckpt) {
        if (!load_checkpoint(a.ckpt, cfg, params)) { fprintf(stderr, "could not load checkpoint %s\n", a.ckpt.c_str()); exit(1); }
    } else {
        cfg.block_size = a.T; cfg.n_layer = a.L; cfg.n_head = a.NH; cfg.n_embd = a.C;
        if (cfg.n_embd % cfg.n_head) { fprintf(stderr, "--embd must be divisible by --heads\n"); exit(1); }
    }
    Model* m = new Model(cfg, 1234);
    if (from_ckpt) m->set_params(params);
    printf("model: %.2fM params (L=%d, C=%d, NH=%d, T=%d)\n", count_params(cfg) / 1e6, cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.block_size);
    return m;
}

template <class Model>
double eval_chrf(Model& model, const Config& cfg, int B, const std::vector<Pair>& test, bool to_b, int n, bool show) {
    std::vector<std::string> srcs, refs;
    for (int i = 0; i < (int)test.size() && (n <= 0 || i < n); i++) {
        srcs.push_back(to_b ? test[i].a : test[i].b);
        refs.push_back(to_b ? test[i].b : test[i].a);
    }
    std::vector<std::string> hyps = translate_batch(model, cfg, B, srcs, to_b);
    ChrF chrf;
    for (size_t i = 0; i < hyps.size(); i++) chrf.add(hyps[i], refs[i]);
    if (show)
        for (size_t i = 0; i < std::min<size_t>(3, hyps.size()); i++)
            printf("    src: %s\n    ref: %s\n    out: %s\n\n", srcs[i].c_str(), refs[i].c_str(), hyps[i].c_str());
    return chrf.score();
}

template <class Model>
int run(int argc, char** argv) {
    Args a = parse_args(argc, argv);
    std::string la, lb;
    load_langs(a.data, la, lb);
    bool to_b = a.to.empty() || a.to == lb || a.to == "b";
    if (!a.to.empty() && !to_b && a.to != la && a.to != "a") { fprintf(stderr, "--to must be %s or %s\n", la.c_str(), lb.c_str()); return 1; }
    Config cfg;

    if (a.cmd == "translate") {
        Model* m = make_model<Model>(a, cfg, true);
        fprintf(stderr, "translating into %s; type a sentence per line (Ctrl-D to stop)\n", to_b ? lb.c_str() : la.c_str());
        char buf[4096];
        while (fgets(buf, sizeof buf, stdin)) {
            std::string s(buf);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            if (s.empty()) continue;
            printf("%s\n", translate_batch(*m, cfg, 1, {s}, to_b)[0].c_str());
            fflush(stdout);
        }
        delete m;
        return 0;
    }

    if (a.cmd == "eval") {
        Model* m = make_model<Model>(a, cfg, true);
        std::vector<Pair> test = load_pairs(a.data + "/test.tsv");
        double s = eval_chrf(*m, cfg, a.B, test, to_b, a.n_eval, true);
        printf("chrF %s->%s on %d test pairs: %.1f\n", to_b ? la.c_str() : lb.c_str(), to_b ? lb.c_str() : la.c_str(),
               a.n_eval > 0 ? std::min<int>(a.n_eval, test.size()) : (int)test.size(), s);
        delete m;
        return 0;
    }

    // ---- train
    int dir = a.dir == "a2b" ? 1 : a.dir == "b2a" ? 0 : 2;
    std::vector<Pair> train = load_pairs(a.data + "/train.tsv"), val = load_pairs(a.data + "/val.tsv");
    printf("data: %zu train pairs, %zu val pairs (%s <-> %s)\n", train.size(), val.size(), la.c_str(), lb.c_str());
    Model* m = make_model<Model>(a, cfg, a.resume);
    int T = cfg.block_size, B = a.B;
    PairBatcher tl(train, B, T, dir, 1337), vl(val, B, T, dir, 42);

    const float max_lr = a.lr, min_lr = a.lr / 10;
    const int warmup = std::min(500, a.steps / 10 + 1);
    std::vector<float> host_params;
    double tok_ms = 0; long tok = 0;
    for (int step = 1; step <= a.steps; step++) {
        float lr = step <= warmup ? max_lr * step / warmup
                 : min_lr + 0.5f * (max_lr - min_lr) * (1.0f + cosf(3.14159265f * (step - warmup) / std::max(1, a.steps - warmup)));
        auto t0 = std::chrono::steady_clock::now();
        tl.next_batch();
        m->forward(tl.inputs.data(), tl.targets.data(), B, T);
        m->zero_grad();
        m->backward();
        m->update(lr, step, a.wd);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        tok_ms += ms; tok += m->n_targets;
        if (step % 50 == 0 || step == 1) {
            printf("step %6d  loss %.4f  lr %.2e  %.0f ms/step  %.0f target bytes/s\n", step, (double)m->mean_loss, lr,
                   tok_ms / (step == 1 ? 1 : 50), tok / (tok_ms / 1000));
            fflush(stdout);
            tok_ms = 0; tok = 0;
        }
        if (step % a.eval_every == 0 || step == a.steps) {
            double v = 0; const int nb = 10;
            for (int i = 0; i < nb; i++) { vl.next_batch(); m->forward(vl.inputs.data(), vl.targets.data(), B, T); v += m->mean_loss; }
            printf("            val loss %.4f (nats per byte of translation)\n", v / nb);
            bool eval_b = dir != 0;
            double c = eval_chrf(*m, cfg, B, val, eval_b, std::min(a.n_eval, 64), true);
            printf("            val chrF %s->%s (64 pairs, greedy): %.1f\n", eval_b ? la.c_str() : lb.c_str(), eval_b ? lb.c_str() : la.c_str(), c);
            m->get_params(host_params);
            save_checkpoint(a.ckpt, cfg, host_params);
            printf("            saved %s\n", a.ckpt.c_str());
            fflush(stdout);
        }
    }
    if (tl.skipped) printf("note: skipped %zu pairs that did not fit in T=%d\n", tl.skipped, T);
    delete m;
    return 0;
}

}  // namespace mt
