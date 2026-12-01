// SPDX-License-Identifier: Apache-2.0
// Streaming multi-tensor requantizer: copy a GGUF with every tensor that matches a rule converted to the rule's
// type, in one pass, holding only a few row-block buffers in RAM (never a whole tensor or the model).
//
// usage: gguf_stream_requant_multi <in.gguf> <out.gguf> [--dry-run] <regex>=<type> [<regex>=<type> ...]
//
// A rule's regex must match the whole tensor name (std::regex_match); the first matching rule wins.  Metadata
// (KV pairs, tensor infos) is copied from the input with only the matched tensors' types changed, and offsets
// are recomputed in input order.  Every other tensor is copied byte for byte through a 16 MiB buffer.  A
// converted tensor goes 256 rows at a time: dequantise with the source type's to_float, requantise with
// ggml_quantize_chunk (no importance matrix).  Prints each conversion and the process's peak working set.

#include "ggml.h"
#include "gguf.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <regex>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#endif

static int64_t fseek64(FILE * f, int64_t off) {
#ifdef _WIN32
    return _fseeki64(f, off, SEEK_SET);
#else
    return fseeko(f, off, SEEK_SET);
#endif
}

static bool read_at(FILE * f, int64_t off, void * dst, size_t n) {
    return fseek64(f, off) == 0 && fread(dst, 1, n, f) == n;
}

static void peak_ws(const char * when) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        printf("%s: peak_working_set_mib=%.1f working_set_mib=%.1f\n", when, pmc.PeakWorkingSetSize / 1048576.0,
               pmc.WorkingSetSize / 1048576.0);
        fflush(stdout);
    }
#else
    (void) when;
#endif
}

static ggml_type type_by_name(const std::string & s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * tn = ggml_type_name((ggml_type) t);
        if (tn && _stricmp(tn, s.c_str()) == 0) {
            return (ggml_type) t;
        }
    }
    return GGML_TYPE_COUNT;
}

struct Rule {
    std::string pattern;
    std::regex re;
    ggml_type type;
};

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <in.gguf> <out.gguf> [--dry-run] <regex>=<type> [...]\n", argv[0]);
        return 2;
    }
    const char * in_path = argv[1];
    const char * out_path = argv[2];
    bool dry = false;
    std::vector<Rule> rules;
    for (int a = 3; a < argc; ++a) {
        const std::string s = argv[a];
        if (s == "--dry-run") {
            dry = true;
            continue;
        }
        const size_t eq = s.rfind('=');
        if (eq == std::string::npos) {
            fprintf(stderr, "bad rule %s\n", s.c_str());
            return 2;
        }
        const ggml_type t = type_by_name(s.substr(eq + 1));
        if (t == GGML_TYPE_COUNT) {
            fprintf(stderr, "unknown type in %s\n", s.c_str());
            return 2;
        }
        rules.push_back({ s.substr(0, eq), std::regex(s.substr(0, eq)), t });
    }

    // metadata only: no tensor data is read or allocated
    gguf_init_params ip = { /*no_alloc =*/ true, /*ctx =*/ nullptr };
    gguf_context * gin = gguf_init_from_file(in_path, ip);
    gguf_context * gout = gguf_init_from_file(in_path, ip);
    ggml_context * meta = nullptr;
    gguf_init_params ip2 = { /*no_alloc =*/ true, /*ctx =*/ &meta };
    gguf_context * gshape = gguf_init_from_file(in_path, ip2);
    if (!gin || !gout || !gshape) {
        fprintf(stderr, "cannot read %s\n", in_path);
        return 1;
    }
    const int64_t n_t = gguf_get_n_tensors(gin);
    std::vector<ggml_type> to(n_t, GGML_TYPE_COUNT);
    // recompute every offset in input order (tensor 0 to its own type), then change the matched tensors
    gguf_set_tensor_type(gout, gguf_get_tensor_name(gout, 0), gguf_get_tensor_type(gout, 0));
    int n_conv = 0;
    size_t in_conv = 0;
    for (int64_t i = 0; i < n_t; ++i) {
        const char * nm = gguf_get_tensor_name(gin, i);
        for (const Rule & r : rules) {
            if (std::regex_match(nm, r.re)) {
                if (r.type != gguf_get_tensor_type(gin, i)) {
                    to[i] = r.type;
                    gguf_set_tensor_type(gout, nm, r.type);
                    ++n_conv;
                    in_conv += gguf_get_tensor_size(gin, i);
                }
                break;
            }
        }
    }
    size_t out_conv = 0;
    for (int64_t i = 0; i < n_t; ++i) {
        if (to[i] == GGML_TYPE_COUNT) {
            continue;
        }
        const ggml_tensor * t = ggml_get_tensor(meta, gguf_get_tensor_name(gin, i));
        out_conv += gguf_get_tensor_size(gout, i);
        printf("convert %s: %s -> %s ne0=%" PRId64 " rows=%" PRId64 " in_bytes=%zu out_bytes=%zu\n",
               gguf_get_tensor_name(gin, i), ggml_type_name(gguf_get_tensor_type(gin, i)), ggml_type_name(to[i]),
               t->ne[0], ggml_nrows(t), gguf_get_tensor_size(gin, i), gguf_get_tensor_size(gout, i));
    }
    printf("plan: tensors=%" PRId64 " converted=%d in_bytes=%zu out_bytes=%zu\n", n_t, n_conv, in_conv, out_conv);
    fflush(stdout);
    if (n_conv == 0) {
        fprintf(stderr, "no tensor matched a rule\n");
        return 1;
    }
    if (dry) {
        peak_ws("dry-run");
        return 0;
    }

    FILE * fi = fopen(in_path, "rb");
    FILE * fo = fopen(out_path, "wb");
    if (!fi || !fo) {
        fprintf(stderr, "cannot open files\n");
        return 1;
    }
    int rc = 0;
    {
        const size_t meta_size = gguf_get_meta_size(gout);
        std::vector<uint8_t> mbuf(meta_size);
        gguf_get_meta_data(gout, mbuf.data());
        if (fwrite(mbuf.data(), 1, meta_size, fo) != meta_size) {
            rc = 1;
        }
        const size_t din = gguf_get_data_offset(gin);
        const size_t dout = gguf_get_data_offset(gout);
        if (dout != meta_size) {
            fprintf(stderr, "data offset %zu != meta size %zu\n", dout, meta_size);
            rc = 1;
        }

        const size_t CH = 16u << 20;
        std::vector<uint8_t> buf(CH);
        std::vector<uint8_t> zeros(64, 0);
        const int64_t rows_per_block = 256;
        std::vector<uint8_t> qin;
        std::vector<float> f32;
        std::vector<uint8_t> qout;

        size_t pos = dout;
        for (int64_t i = 0; i < n_t && rc == 0; ++i) {
            const size_t off_out = dout + gguf_get_tensor_offset(gout, i);
            if (off_out < pos || off_out - pos > zeros.size()) {
                fprintf(stderr, "unexpected padding at tensor %" PRId64 "\n", i);
                rc = 1;
                break;
            }
            fwrite(zeros.data(), 1, off_out - pos, fo);
            pos = off_out;
            const int64_t off_in = (int64_t) (din + gguf_get_tensor_offset(gin, i));
            if (to[i] == GGML_TYPE_COUNT) {
                const size_t n = gguf_get_tensor_size(gin, i);
                for (size_t done = 0; done < n; done += CH) {
                    const size_t k = n - done < CH ? n - done : CH;
                    if (!read_at(fi, off_in + (int64_t) done, buf.data(), k) || fwrite(buf.data(), 1, k, fo) != k) {
                        rc = 1;
                        break;
                    }
                }
                pos += n;
                continue;
            }
            const ggml_type old_type = gguf_get_tensor_type(gin, i);
            const ggml_type new_type = to[i];
            const ggml_tensor * src_t = ggml_get_tensor(meta, gguf_get_tensor_name(gin, i));
            const int64_t ne0 = src_t->ne[0];
            const int64_t nrows = ggml_nrows(src_t);
            const ggml_type_traits * tr_old = ggml_get_type_traits(old_type);
            const size_t in_row = ggml_row_size(old_type, ne0);
            const size_t out_row = ggml_row_size(new_type, ne0);
            qin.resize(in_row * rows_per_block);
            f32.resize((size_t) ne0 * rows_per_block);
            qout.resize(out_row * rows_per_block);
            for (int64_t r = 0; r < nrows && rc == 0; r += rows_per_block) {
                const int64_t nr = nrows - r < rows_per_block ? nrows - r : rows_per_block;
                if (!read_at(fi, off_in + (int64_t) (r * in_row), qin.data(), nr * in_row)) {
                    rc = 1;
                    break;
                }
                if (old_type == GGML_TYPE_F32) {
                    memcpy(f32.data(), qin.data(), nr * in_row);
                } else {
                    tr_old->to_float(qin.data(), f32.data(), nr * ne0);
                }
                const size_t w = ggml_quantize_chunk(new_type, f32.data(), qout.data(), 0, nr, ne0, nullptr);
                if (w != (size_t) nr * out_row || fwrite(qout.data(), 1, w, fo) != w) {
                    rc = 1;
                }
            }
            pos += gguf_get_tensor_size(gout, i);
            printf("done %s\n", gguf_get_tensor_name(gin, i));
            peak_ws("  so far");
        }
    }
    fclose(fi);
    if (fclose(fo) != 0) {
        rc = 1;
    }
    peak_ws("done");
    printf("STREAM_REQUANT_%s\n", rc == 0 ? "OK" : "FAIL");
    gguf_free(gin);
    gguf_free(gout);
    gguf_free(gshape);
    ggml_free(meta);
    return rc;
}
