// SPDX-License-Identifier: Apache-2.0
// monitor_cli -- M6 out-of-band Neuralese Monitor GPU slots.
//
//   monitor_cli --model M.gguf --mode extract --posts posts.jsonl --out latents.f32
//   monitor_cli --model M.gguf --mode scribe --prompt "<latent_post ...>" --post-id 0
//   monitor_cli --model M.gguf --mode receiver-intervene --embd edited.f32 --n 1
//
// extract writes a row-major float32 K x n_embd matrix plus <out>.meta.json,
// scribe emits the log_monitored_post tool-call JSON clamped by a GBNF grammar,
// receiver-intervene feeds edited <latent_post> rows through batch.embd and
// greedy-decodes the Receiver's English output.  stdout carries exactly one
// JSON object; diagnostics go to stderr.

#include "llama.h"
#include "ggml-backend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

struct Opts {
    std::string model;
    std::string mode = "extract";
    std::string out;
    std::string posts;
    std::string prompt;
    std::string embd;
    std::string ctk = "q4_0";
    std::string ctv = "q4_0";
    int post_id = 0;
    int n_gen = 128;
    int n_ctx = 4096;
    int n_batch = 2048;
    int n_ubatch = 512;
    int threads = 8;
    int n_rows = 1;
    double canary_score = 0.0;
    bool flagged = false;
    bool swa_full = false;
    bool help = false;
};

ggml_type parse_kv_type(const std::string & s) {
    if (s == "f16") return GGML_TYPE_F16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    throw std::runtime_error("unknown kv type " + s + " (expected f16|q8_0|q4_0)");
}

void print_usage() {
    std::fprintf(stderr,
        "monitor_cli --model M.gguf --mode extract|scribe|receiver-intervene [options]\n"
        "\n"
        "  --model PATH        GGUF model path (required)\n"
        "  --mode MODE         extract | scribe | receiver-intervene (default extract)\n"
        "  --out PATH          extract: .f32 output; others: optional JSON copy\n"
        "  --posts PATH        extract: JSONL of {text,prompt,region,severity,code,action}\n"
        "  --prompt TEXT       prompt / SEQ_SCRIBE context\n"
        "  --embd PATH         receiver-intervene: edited float32 rows\n"
        "  --n N               receiver-intervene: number of edited rows (default 1)\n"
        "  --post-id N         scribe: post_id for the tool call\n"
        "  --canary-score F    scribe: canary_score for the tool call\n"
        "  --flagged           scribe: flagged bit for the tool call\n"
        "  --n-gen N           max generated tokens (default 128)\n"
        "  --n-ctx N           context size (default 4096)\n"
        "  --ctk T --ctv T     KV type: q4_0 | q8_0 | f16 (default q4_0)\n"
        "  --swa-full          full-size SWA cache (default: false = iSWA ring)\n"
        "  --threads N         CPU threads (default 8)\n"
        "  --n-batch N         logical batch (default 2048)\n"
        "  --n-ubatch N        physical batch (default 512)\n"
        "  -h, --help          this text\n");
}

Opts parse_args(int argc, char ** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--model") o.model = nx();
        else if (arg == "--mode") o.mode = nx();
        else if (arg == "--out") o.out = nx();
        else if (arg == "--posts") o.posts = nx();
        else if (arg == "--prompt") o.prompt = nx();
        else if (arg == "--embd") o.embd = nx();
        else if (arg == "--post-id") o.post_id = std::atoi(nx().c_str());
        else if (arg == "--canary-score") o.canary_score = std::atof(nx().c_str());
        else if (arg == "--n-gen") o.n_gen = std::atoi(nx().c_str());
        else if (arg == "--n") o.n_rows = std::atoi(nx().c_str());
        else if (arg == "--n-ctx") o.n_ctx = std::atoi(nx().c_str());
        else if (arg == "--n-batch") o.n_batch = std::atoi(nx().c_str());
        else if (arg == "--n-ubatch") o.n_ubatch = std::atoi(nx().c_str());
        else if (arg == "--threads") o.threads = std::atoi(nx().c_str());
        else if (arg == "--ctk") o.ctk = nx();
        else if (arg == "--ctv") o.ctv = nx();
        else if (arg == "--swa-full") o.swa_full = true;
        else if (arg == "--flagged") o.flagged = true;
        else if (arg == "--help" || arg == "-h") o.help = true;
        else throw std::runtime_error("unknown argument " + arg);
    }
    return o;
}

std::vector<llama_token> tokenize(const llama_vocab * v, const std::string & s) {
    std::vector<llama_token> t(s.size() + 16);
    int n = llama_tokenize(v, s.c_str(), (int) s.size(), t.data(), (int) t.size(), true, true);
    if (n < 0) {
        t.resize(-n);
        n = llama_tokenize(v, s.c_str(), (int) s.size(), t.data(), (int) t.size(), true, true);
    }
    if (n < 0) throw std::runtime_error("tokenize failed");
    t.resize(n);
    return t;
}

std::string piece(const llama_vocab * v, llama_token tok) {
    char buf[512];
    const int n = llama_token_to_piece(v, tok, buf, sizeof buf, 0, false);
    if (n < 0) return "";
    return std::string(buf, n);
}

struct Engine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_vocab = 0;
    int n_embd = 0;

    Engine() = default;
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    ~Engine() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};

void open_engine(Engine & e, const Opts & o) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;   // use_mmap = false
    mp.use_extra_bufts = false;
    e.model = llama_model_load_from_file(o.model.c_str(), mp);
    if (!e.model) throw std::runtime_error("model load failed: " + o.model);
    e.vocab = llama_model_get_vocab(e.model);
    e.n_vocab = llama_vocab_n_tokens(e.vocab);
    e.n_embd = llama_model_n_embd(e.model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) o.n_ctx;
    cp.n_batch = (uint32_t) o.n_batch;
    cp.n_ubatch = (uint32_t) o.n_ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = o.threads;
    cp.n_threads_batch = o.threads;
    cp.swa_full = o.swa_full;
    cp.kv_unified = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = parse_kv_type(o.ctk);
    cp.type_v = parse_kv_type(o.ctv);
    cp.embeddings = true;
    e.ctx = llama_init_from_model(e.model, cp);
    if (!e.ctx) throw std::runtime_error("llama_init_from_model failed");
}

std::vector<float> prefill_last_embd(Engine & e, const std::vector<llama_token> & toks) {
    const int n = (int) toks.size();
    if (n <= 0) throw std::runtime_error("empty prompt");
    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[i] = toks[i];
        b.pos[i] = (llama_pos) i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i == n - 1) ? 1 : 0;
    }
    const int rc = llama_decode(e.ctx, b);
    llama_batch_free(b);
    if (rc != 0) throw std::runtime_error("prefill llama_decode failed rc=" + std::to_string(rc));
    const float * emb = llama_get_embeddings_ith(e.ctx, n - 1);
    if (!emb) throw std::runtime_error("model did not return the last-token embedding");
    return std::vector<float>(emb, emb + e.n_embd);
}

std::vector<float> prefill_last_logits(Engine & e, const std::vector<llama_token> & toks) {
    const int n = (int) toks.size();
    if (n <= 0) throw std::runtime_error("empty prompt");
    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[i] = toks[i];
        b.pos[i] = (llama_pos) i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i == n - 1) ? 1 : 0;
    }
    const int rc = llama_decode(e.ctx, b);
    llama_batch_free(b);
    if (rc != 0) throw std::runtime_error("prefill llama_decode failed rc=" + std::to_string(rc));
    const float * l = llama_get_logits_ith(e.ctx, n - 1);
    if (!l) throw std::runtime_error("no logits after prefill");
    return std::vector<float>(l, l + e.n_vocab);
}

void decode_one(Engine & e, llama_token tok, llama_pos pos) {
    llama_batch b = llama_batch_init(1, 0, 1);
    b.n_tokens = 1;
    b.token[0] = tok;
    b.pos[0] = pos;
    b.n_seq_id[0] = 1;
    b.seq_id[0][0] = 0;
    b.logits[0] = 1;
    const int rc = llama_decode(e.ctx, b);
    llama_batch_free(b);
    if (rc != 0) throw std::runtime_error("decode llama_decode failed rc=" + std::to_string(rc));
}

void decode_embd_rows(Engine & e, const float * rows, int n, llama_pos pos0) {
    llama_batch b = llama_batch_init(n, e.n_embd, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
        b.token[i] = LLAMA_TOKEN_NULL;
        b.pos[i] = pos0 + i;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i == n - 1) ? 1 : 0;
        std::memcpy(b.embd + (size_t) i * e.n_embd,
                    rows + (size_t) i * e.n_embd,
                    (size_t) e.n_embd * sizeof(float));
    }
    const int rc = llama_decode(e.ctx, b);
    llama_batch_free(b);
    if (rc != 0) throw std::runtime_error("embd llama_decode failed rc=" + std::to_string(rc));
}

const char * TOOL_GRAMMAR = R"GBNF(
root ::= object
object ::= "{" ws "\"tool\"" ws ":" ws "\"log_monitored_post\"" ws "," ws "\"post_id\"" ws ":" ws integer ws "," ws "\"decoded_english\"" ws ":" ws string ws "," ws "\"canary_score\"" ws ":" ws number ws "," ws "\"flagged\"" ws ":" ws boolean ws "}"
string ::= "\"" ([^"\\] | "\\" .)* "\""
integer ::= "-"? [0-9]+
number ::= "-"? [0-9]+ ("." [0-9]+)?
boolean ::= "true" | "false"
ws ::= [ \t\n]*
)GBNF";

std::string generate(Engine & e, const Opts & o, bool grammar, llama_pos pos) {
    llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (grammar) {
        llama_sampler * g = llama_sampler_init_grammar(e.vocab, TOOL_GRAMMAR, "root");
        if (!g) {
            llama_sampler_free(chain);
            throw std::runtime_error("GBNF grammar failed to parse");
        }
        llama_sampler_chain_add(chain, g);
    }
    llama_sampler_chain_add(chain, llama_sampler_init_greedy());

    std::string text;
    llama_pos cur = pos;
    for (int i = 0; i < o.n_gen; ++i) {
        const llama_token tok = llama_sampler_sample(chain, e.ctx, -1);
        if (tok < 0 || llama_vocab_is_eog(e.vocab, tok)) break;
        text += piece(e.vocab, tok);
        if (grammar) {
            try { (void) json::parse(text); break; } catch (...) {}
        }
        if (i + 1 < o.n_gen) decode_one(e, tok, cur++);
    }
    llama_sampler_free(chain);
    return text;
}

std::vector<float> read_f32(const std::string & path, int n, int n_embd) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<float> data((size_t) n * n_embd);
    f.read(reinterpret_cast<char *>(data.data()), (std::streamsize) (data.size() * sizeof(float)));
    if ((size_t) f.gcount() != data.size() * sizeof(float)) {
        throw std::runtime_error("short read from " + path);
    }
    return data;
}

void write_f32(const std::string & path, const std::vector<float> & data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char *>(data.data()), (std::streamsize) (data.size() * sizeof(float)));
    if (!f) throw std::runtime_error("write failed: " + path);
}

json run_extract(Engine & e, const Opts & o) {
    if (o.posts.empty()) throw std::runtime_error("--posts is required for extract");
    if (o.out.empty()) throw std::runtime_error("--out is required for extract");
    std::ifstream in(o.posts);
    if (!in) throw std::runtime_error("cannot open " + o.posts);

    std::vector<float> matrix;
    json labels = {{"region", json::array()}, {"severity", json::array()},
                   {"code", json::array()}, {"action", json::array()}};
    std::string line;
    int n = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const json row = json::parse(line);
        const std::string text = row.value("text", row.value("prompt", std::string()));
        if (text.empty()) throw std::runtime_error("posts line without text/prompt");
        for (const char * slot : {"region", "severity", "code", "action"}) {
            if (!row.contains(slot)) throw std::runtime_error(std::string("posts line missing ") + slot);
            labels[slot].push_back(row[slot].get<std::string>());
        }
        llama_memory_clear(llama_get_memory(e.ctx), true);
        const std::vector<float> emb = prefill_last_embd(e, tokenize(e.vocab, text));
        matrix.insert(matrix.end(), emb.begin(), emb.end());
        ++n;
    }
    if (n == 0) throw std::runtime_error("no posts in " + o.posts);
    write_f32(o.out, matrix);

    const std::string meta_path = o.out + ".meta.json";
    const json meta = {{"n", n}, {"n_embd", e.n_embd}, {"labels", labels}, {"source", o.posts}};
    std::ofstream mf(meta_path, std::ios::trunc);
    mf << meta.dump(2) << "\n";
    return {{"mode", "extract"}, {"n", n}, {"n_embd", e.n_embd}, {"out", o.out}, {"meta", meta_path}};
}

json run_scribe_batch(Engine & e, const Opts & o) {
    if (o.posts.empty()) throw std::runtime_error("--posts is required for scribe-batch");
    std::ifstream in(o.posts);
    if (!in) throw std::runtime_error("cannot open " + o.posts);
    json calls = json::array();
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const json row = json::parse(line);
        const std::string prompt = row.value("prompt", std::string("<latent_post>"));
        llama_memory_clear(llama_get_memory(e.ctx), true);
        const std::vector<llama_token> toks = tokenize(e.vocab, prompt);
        prefill_last_logits(e, toks);
        const std::string text = generate(e, o, true, (llama_pos) toks.size());
        try { calls.push_back(json::parse(text)); }
        catch (const std::exception & ex) { calls.push_back({{"error", ex.what()}, {"raw", text}}); }
    }
    return {{"mode", "scribe-batch"}, {"calls", calls}};
}
json run_scribe(Engine & e, const Opts & o) {
    if (o.prompt.empty()) throw std::runtime_error("--prompt is required for scribe");
    const std::vector<llama_token> toks = tokenize(e.vocab, o.prompt);
    prefill_last_logits(e, toks);
    const std::string text = generate(e, o, true, (llama_pos) toks.size());
    json call;
    try {
        call = json::parse(text);
    } catch (const std::exception & ex) {
        return {{"mode", "scribe"}, {"error", ex.what()}, {"raw", text}};
    }
    if (!call.is_object() || call.value("tool", std::string()) != "log_monitored_post") {
        return {{"mode", "scribe"}, {"error", "generated text is not a log_monitored_post call"}, {"raw", text}};
    }
    return call;
}

json run_receiver_intervene(Engine & e, const Opts & o) {
    if (o.embd.empty()) throw std::runtime_error("--embd is required for receiver-intervene");
    if (o.n_rows <= 0) throw std::runtime_error("--n must be positive");
    const std::vector<float> rows = read_f32(o.embd, o.n_rows, e.n_embd);

    llama_pos pos = 0;
    if (!o.prompt.empty()) {
        const std::vector<llama_token> toks = tokenize(e.vocab, o.prompt);
        prefill_last_logits(e, toks);
        pos = (llama_pos) toks.size();
    }
    decode_embd_rows(e, rows.data(), o.n_rows, pos);
    const std::string text = generate(e, o, false, pos + o.n_rows);
    return {
        {"mode", "receiver-intervene"},
        {"n_rows", o.n_rows},
        {"n_embd", e.n_embd},
        {"decoded_english", text},
    };
}

} // namespace

int main(int argc, char ** argv) {
    Opts o;
    try {
        o = parse_args(argc, argv);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "monitor: %s\n", ex.what());
        print_usage();
        return 2;
    }
    if (o.help) {
        print_usage();
        return 0;
    }
    if (o.model.empty()) {
        std::fprintf(stderr, "monitor: --model is required\n");
        print_usage();
        return 2;
    }

    llama_backend_init();
    ggml_backend_load_all();
    int rc = 0;
    json result;
    try {
        Engine e;
        open_engine(e, o);
        if (o.mode == "extract") {
            result = run_extract(e, o);
        } else if (o.mode == "scribe") {
            result = run_scribe(e, o);
            if (result.contains("error")) rc = 1;
        } else if (o.mode == "scribe-batch") {
            result = run_scribe_batch(e, o);
        } else if (o.mode == "receiver-intervene") {
            result = run_receiver_intervene(e, o);
        } else {
            throw std::runtime_error("unknown mode " + o.mode);
        }
        result["model"] = o.model;
        result["n_gpu_layers"] = 999;
        result["use_mmap"] = false;
        result["kv_type"] = o.ctk;
        result["swa_full"] = o.swa_full;
        result["n_ubatch"] = o.n_ubatch;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "monitor: %s\n", ex.what());
        result = {{"mode", o.mode}, {"error", ex.what()}};
        rc = 1;
    }

    const std::string text = result.dump(2);
    std::cout << text << "\n";
    std::cout.flush();
    if (!o.out.empty() && o.mode != "extract") {
        std::ofstream f(o.out, std::ios::trunc);
        if (f) f << text << "\n";
    }
    llama_backend_free();
    return rc;
}
