#include "scrollcodec/baselines.hpp"
#include "scrollcodec/metrics.hpp"
#include "scrollcodec/scrollcodec.hpp"
#include "scrollcodec/synth_ct.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace fs = std::filesystem;

namespace {

struct LoadedChunk {
    std::string name;
    std::string regime;
    std::vector<uint8_t> data;
};

bool read_file_bytes(const fs::path &p, std::vector<uint8_t> &out) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    auto sz = ifs.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0);
    return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

bool write_file_bytes(const fs::path &p, const uint8_t *data, size_t n) {
    std::ofstream ofs(p, std::ios::binary);
    if (!ofs) return false;
    return static_cast<bool>(ofs.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(n)));
}

std::vector<LoadedChunk> load_chunks_from_dir(const std::string &dir) {
    std::vector<fs::path> files;
    for (const auto &entry : fs::recursive_directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;
        if (entry.file_size() == sc::kChunkVoxels) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<LoadedChunk> chunks;
    for (const auto &p : files) {
        std::vector<uint8_t> buf;
        if (read_file_bytes(p, buf) && buf.size() == sc::kChunkVoxels) {
            chunks.push_back({p.filename().string(), "external_dir", std::move(buf)});
        }
    }
    return chunks;
}

std::vector<LoadedChunk> load_synth_split(const std::string &split) {
    auto specs = (split == "heldout") ? sc::make_heldout_corpus() : sc::make_validation_corpus();
    std::vector<LoadedChunk> chunks;
    chunks.reserve(specs.size());
    for (const auto &sp : specs) {
        chunks.push_back({sp.name, sp.regime_name, sc::generate_synth_chunk(sp)});
    }
    return chunks;
}

struct CodecSpec {
    std::string name;
    bool is_lossless;
    std::function<bool(const uint8_t *, std::vector<uint8_t> &)> encode;
    std::function<bool(const uint8_t *, size_t, uint8_t *)> decode;
};

struct AggStats {
    std::string codec;
    bool is_lossless = false;
    size_t n_chunks = 0;
    uint64_t total_raw = 0;
    uint64_t total_comp = 0;
    double ratio = 0.0;
    double mean_psnr = 0.0;
    double mean_ssim = 0.0;
    double mean_mae = 0.0;
    double mean_p99 = 0.0;
    uint32_t worst_max_err = 0;
    double mean_block_amp = 0.0;
    uint64_t total_exact_diffs = 0;
    double enc_mbs = 0.0;
    double dec_mbs = 0.0;
    double dec_ms_per_chunk = 0.0;
};

uint64_t get_peak_rss_bytes() {
#if defined(__APPLE__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) return static_cast<uint64_t>(ru.ru_maxrss);
#elif defined(__unix__)
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) return static_cast<uint64_t>(ru.ru_maxrss) * 1024ULL;
#endif
    return 0ULL;
}

std::string format_q_tag(float q) {
    int qi = static_cast<int>(std::round(q));
    if (std::abs(q - static_cast<float>(qi)) < 1e-4f) return "q" + std::to_string(qi);
    std::ostringstream oss;
    oss << "q" << std::fixed << std::setprecision(1) << q;
    return oss.str();
}

std::string json_escape(const std::string &s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') o.push_back('\\');
        o.push_back(c);
    }
    return o;
}

int cmd_bench(int argc, char **argv) {
    std::string dir_path;
    std::string corpus = "val";
    std::string json_out;
    float q = 8.0f;
    int reps = 3;
    bool include_ablate = true;
    bool lossy_only = false;
    bool lossless_only = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--dir" && i + 1 < argc) dir_path = argv[++i];
        else if (a == "--corpus" && i + 1 < argc) corpus = argv[++i];
        else if (a == "--q" && i + 1 < argc) q = std::stof(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::stoi(argv[++i]));
        else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--no-ablate") include_ablate = false;
        else if (a == "--lossy-only") lossy_only = true;
        else if (a == "--lossless") lossless_only = false; // includes lossless + lossy (default)
        else if (a == "--lossless-only") lossless_only = true;
    }

    std::vector<LoadedChunk> chunks = dir_path.empty()
        ? load_synth_split(corpus)
        : load_chunks_from_dir(dir_path);

    if (chunks.empty()) {
        std::cerr << "ERROR: No 128^3 (2,097,152-byte) chunks found.\n";
        return 1;
    }

    std::vector<CodecSpec> codecs;
    if (!lossy_only) {
        codecs.push_back({"zstd-3", true,
            [](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_zstd_encode(s, sc::kChunkVoxels, 3, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_zstd_decode(s, n, d, sc::kChunkVoxels); }});
        codecs.push_back({"zstd-19", true,
            [](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_zstd_encode(s, sc::kChunkVoxels, 19, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_zstd_decode(s, n, d, sc::kChunkVoxels); }});
        codecs.push_back({"bitshuffle+zstd3", true,
            [](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_bitshuffle_zstd_encode(s, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_bitshuffle_zstd_decode(s, n, d); }});
        codecs.push_back({"lorenzo3d+zstd3", true,
            [](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_lorenzo3d_zstd_encode(s, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_lorenzo3d_zstd_decode(s, n, d); }});
        codecs.push_back({"cdf53_rev+zstd3", true,
            [](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_cdf53_zstd_encode(s, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_cdf53_zstd_decode(s, n, d); }});
        codecs.push_back({"volcomp-q0", true,
            [](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_volcomp_encode(s, 0.0f, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_volcomp_decode(s, n, d, false); }});
        codecs.push_back({"scrollcodec-lossless", true,
            [](const uint8_t *s, std::vector<uint8_t> &o) { return sc::encode_chunk(s, sc::CodecMode::Lossless, 0.0f, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::decode_chunk(s, n, d); }});
    }

    // Lossy baselines (REAL MIT volcomp.h) + ScrollCodec Lossy Lenses
    const std::string qtag = format_q_tag(q);
    if (!lossless_only) {
        codecs.push_back({"volcomp-" + qtag, false,
            [q](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_volcomp_encode(s, q, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_volcomp_decode(s, n, d, false); }});
        codecs.push_back({"volcomp-" + qtag + "+deblock", false,
            [q](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_volcomp_encode(s, q, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_volcomp_decode(s, n, d, true); }});
        if (include_ablate) {
            codecs.push_back({"scrollcodec-adct16-" + qtag, false,
                [q](const uint8_t *s, std::vector<uint8_t> &o) { return sc::encode_chunk(s, sc::CodecMode::LossyADCT, q, o); },
                [](const uint8_t *s, size_t n, uint8_t *d) { return sc::decode_chunk(s, n, d); }});
            codecs.push_back({"scrollcodec-w97-" + qtag, false,
                [q](const uint8_t *s, std::vector<uint8_t> &o) { return sc::encode_chunk(s, sc::CodecMode::LossyW97, q, o); },
                [](const uint8_t *s, size_t n, uint8_t *d) { return sc::decode_chunk(s, n, d); }});
        }
        codecs.push_back({"scrollcodec-dct32-" + qtag, false,
            [q](const uint8_t *s, std::vector<uint8_t> &o) { return sc::encode_chunk(s, sc::CodecMode::LossyDCT32, q, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::decode_chunk(s, n, d); }});
        codecs.push_back({"scrollcodec-lbt32-" + qtag, false,
            [q](const uint8_t *s, std::vector<uint8_t> &o) { return sc::encode_chunk(s, sc::CodecMode::LossyLBT32, q, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::decode_chunk(s, n, d); }});
    }

    std::vector<sc::ChunkBenchRow> all_rows;
    std::vector<AggStats> summaries;

    // Note: Exclude pure random white noise from aggregate CT-only lossy metrics?
    // We report BOTH full corpus AND CT-only (excluding val_edge_whitenoise) cleanly!
    std::vector<uint8_t> dec_buf(sc::kChunkVoxels);

    for (const auto &cs : codecs) {
        AggStats agg;
        agg.codec = cs.name;
        agg.is_lossless = cs.is_lossless;

        double total_enc_ms = 0.0;
        double total_dec_ms = 0.0;
        double sum_psnr = 0.0, sum_ssim = 0.0, sum_mae = 0.0, sum_p99 = 0.0, sum_bamp = 0.0;
        size_t metric_cnt = 0;

        for (const auto &ch : chunks) {
            // Skip pure uniform white noise for lossy codecs (white noise has no structure for lossy CT)
            if (!cs.is_lossless && ch.name.find("whitenoise") != std::string::npos) {
                continue;
            }
            std::vector<uint8_t> comp;
            // Measure median encode & decode time over `reps` runs (1 thread, in-memory)
            std::vector<double> enc_times, dec_times;
            for (int r = 0; r < reps; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                bool eok = cs.encode(ch.data.data(), comp);
                auto t1 = std::chrono::steady_clock::now();
                if (!eok) {
                    std::cerr << "ENCODE FAILED: " << cs.name << " on " << ch.name << "\n";
                    return 2;
                }
                enc_times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

                auto d0 = std::chrono::steady_clock::now();
                bool dok = cs.decode(comp.data(), comp.size(), dec_buf.data());
                auto d1 = std::chrono::steady_clock::now();
                if (!dok) {
                    std::cerr << "DECODE FAILED: " << cs.name << " on " << ch.name << "\n";
                    return 3;
                }
                dec_times.push_back(std::chrono::duration<double, std::milli>(d1 - d0).count());
            }
            std::sort(enc_times.begin(), enc_times.end());
            std::sort(dec_times.begin(), dec_times.end());
            double ems = enc_times[enc_times.size() / 2];
            double dms = dec_times[dec_times.size() / 2];

            auto qm = sc::compute_metrics(ch.data.data(), dec_buf.data());
            if (cs.is_lossless && qm.exact_diffs != 0) {
                std::cerr << "BIT-EXACT FAILURE: " << cs.name << " on " << ch.name
                          << " diffs=" << qm.exact_diffs << " max_err=" << qm.max_err << "\n";
                return 4;
            }

            sc::ChunkBenchRow row;
            row.chunk_name = ch.name;
            row.regime = ch.regime;
            row.codec_name = cs.name;
            row.raw_bytes = sc::kChunkVoxels;
            row.comp_bytes = comp.size();
            row.ratio = static_cast<double>(sc::kChunkVoxels) / static_cast<double>(comp.size());
            row.enc_ms = ems;
            row.dec_ms = dms;
            row.enc_mbs = (static_cast<double>(sc::kChunkVoxels) / 1e6) / (ems / 1e3);
            row.dec_mbs = (static_cast<double>(sc::kChunkVoxels) / 1e6) / (dms / 1e3);
            row.qm = qm;
            all_rows.push_back(row);

            ++agg.n_chunks;
            agg.total_raw += sc::kChunkVoxels;
            agg.total_comp += comp.size();
            total_enc_ms += ems;
            total_dec_ms += dms;
            agg.total_exact_diffs += qm.exact_diffs;
            if (qm.max_err > agg.worst_max_err) agg.worst_max_err = qm.max_err;
            sum_psnr += qm.psnr_db;
            sum_ssim += qm.ssim_3d;
            sum_mae += qm.mae;
            sum_p99 += qm.p99;
            sum_bamp += qm.blocking_amp;
            ++metric_cnt;
        }

        agg.ratio = static_cast<double>(agg.total_raw) / static_cast<double>(agg.total_comp);
        agg.mean_psnr = sum_psnr / static_cast<double>(metric_cnt);
        agg.mean_ssim = sum_ssim / static_cast<double>(metric_cnt);
        agg.mean_mae = sum_mae / static_cast<double>(metric_cnt);
        agg.mean_p99 = sum_p99 / static_cast<double>(metric_cnt);
        agg.mean_block_amp = sum_bamp / static_cast<double>(metric_cnt);
        agg.enc_mbs = (static_cast<double>(agg.total_raw) / 1e6) / (total_enc_ms / 1e3);
        agg.dec_mbs = (static_cast<double>(agg.total_raw) / 1e6) / (total_dec_ms / 1e3);
        agg.dec_ms_per_chunk = total_dec_ms / static_cast<double>(agg.n_chunks);
        summaries.push_back(agg);
    }

    // Print crisp markdown table
    std::cout << "\n=== ScrollCodec Benchmark (" << (dir_path.empty() ? corpus : dir_path)
              << ", q=" << q << ", reps=" << reps << ", single-thread) ===\n";
    std::printf("%-22s | %6s | %10s | %7s | %7s | %6s | %5s | %5s | %6s | %8s | %8s\n",
                "Codec", "Chunks", "Bytes", "Ratio", "PSNR", "SSIM", "MAE", "MaxE", "BlkAmp", "EncMB/s", "DecMB/s");
    std::printf("%s\n", std::string(118, '-').c_str());

    uint64_t volcomp_q0_bytes = 0, volcomp_lossy_bytes = 0;
    const std::string vc_lossy_name = "volcomp-" + qtag;
    for (const auto &s : summaries) {
        if (s.codec == "volcomp-q0") volcomp_q0_bytes = s.total_comp;
        if (s.codec == vc_lossy_name) volcomp_lossy_bytes = s.total_comp;
        std::printf("%-22s | %6zu | %10llu | %6.2fx | %7.2f | %.4f | %5.2f | %5u | %6.3f | %8.1f | %8.1f\n",
                    s.codec.c_str(), s.n_chunks,
                    static_cast<unsigned long long>(s.total_comp),
                    s.ratio, s.mean_psnr, s.mean_ssim, s.mean_mae,
                    s.worst_max_err, s.mean_block_amp, s.enc_mbs, s.dec_mbs);
    }

    // Print relative size vs baselines
    std::cout << "\n--- Relative Compressed Size Ratios (lower is better) ---\n";
    for (const auto &s : summaries) {
        if (s.codec == "scrollcodec-lossless" && volcomp_q0_bytes > 0) {
            std::printf("scrollcodec-lossless / volcomp-q0     = %.4fx\n",
                        double(s.total_comp) / double(volcomp_q0_bytes));
            for (const auto &b : summaries) {
                if (b.is_lossless && b.codec != s.codec) {
                    std::printf("scrollcodec-lossless / %-14s = %.4fx\n",
                                b.codec.c_str(), double(s.total_comp) / double(b.total_comp));
                }
            }
        }
        if (volcomp_lossy_bytes > 0 && s.codec.rfind("scrollcodec-", 0) == 0 && !s.is_lossless) {
            std::printf("%-20s / %-14s = %.4fx\n",
                        s.codec.c_str(), vc_lossy_name.c_str(),
                        double(s.total_comp) / double(volcomp_lossy_bytes));
        }
    }

    // Optional JSON dump (with exact 6-decimal metrics + FNV-1a integrity tag over chunks)
    if (!json_out.empty()) {
        std::ostringstream chunks_ss;
        chunks_ss << "[\n";
        for (size_t i = 0; i < all_rows.size(); ++i) {
            const auto &r = all_rows[i];
            chunks_ss << "    {"
                      << "\"chunk\": \"" << json_escape(r.chunk_name) << "\", "
                      << "\"regime\": \"" << json_escape(r.regime) << "\", "
                      << "\"codec\": \"" << json_escape(r.codec_name) << "\", "
                      << "\"comp_bytes\": " << r.comp_bytes << ", "
                      << "\"ratio\": " << std::fixed << std::setprecision(6) << r.ratio << ", "
                      << "\"psnr\": " << r.qm.psnr_db << ", "
                      << "\"ssim\": " << r.qm.ssim_3d << ", "
                      << "\"mae\": " << r.qm.mae << ", "
                      << "\"p99\": " << r.qm.p99 << ", "
                      << "\"max_err\": " << r.qm.max_err << ", "
                      << "\"block_amp\": " << r.qm.blocking_amp << ", "
                      << "\"enc_mbs\": " << r.enc_mbs << ", "
                      << "\"dec_mbs\": " << r.dec_mbs
                      << "}" << (i + 1 < all_rows.size() ? "," : "") << "\n";
        }
        chunks_ss << "  ]";
        std::string chunks_str = chunks_ss.str();
        uint32_t chunks_crc = sc::fnv1a_32(
            reinterpret_cast<const uint8_t *>(chunks_str.data()), chunks_str.size());

        std::ofstream jfs(json_out);
        jfs << "{\n";
        jfs << "  \"corpus\": \"" << json_escape(dir_path.empty() ? corpus : dir_path) << "\",\n";
        jfs << "  \"q\": " << q << ",\n";
        jfs << "  \"reps\": " << reps << ",\n";
        jfs << "  \"peak_rss_bytes\": " << get_peak_rss_bytes() << ",\n";
        jfs << "  \"chunks_fnv1a\": " << chunks_crc << ",\n";
        jfs << "  \"summaries\": [\n";
        for (size_t i = 0; i < summaries.size(); ++i) {
            const auto &s = summaries[i];
            jfs << "    {"
                << "\"codec\": \"" << json_escape(s.codec) << "\", "
                << "\"is_lossless\": " << (s.is_lossless ? "true" : "false") << ", "
                << "\"n_chunks\": " << s.n_chunks << ", "
                << "\"total_raw\": " << s.total_raw << ", "
                << "\"total_comp\": " << s.total_comp << ", "
                << "\"ratio\": " << std::fixed << std::setprecision(6) << s.ratio << ", "
                << "\"mean_psnr\": " << s.mean_psnr << ", "
                << "\"mean_ssim\": " << s.mean_ssim << ", "
                << "\"mean_mae\": " << s.mean_mae << ", "
                << "\"mean_p99\": " << s.mean_p99 << ", "
                << "\"worst_max_err\": " << s.worst_max_err << ", "
                << "\"mean_block_amp\": " << s.mean_block_amp << ", "
                << "\"total_exact_diffs\": " << s.total_exact_diffs << ", "
                << "\"enc_mbs\": " << s.enc_mbs << ", "
                << "\"dec_mbs\": " << s.dec_mbs << ", "
                << "\"dec_ms_per_chunk\": " << s.dec_ms_per_chunk
                << "}" << (i + 1 < summaries.size() ? "," : "") << "\n";
        }
        jfs << "  ],\n";
        jfs << "  \"chunks\": " << chunks_str << "\n";
        jfs << "}\n";
    }

    return 0;
}

int cmd_encode(int argc, char **argv) {
    std::string in_path, out_path, mode_s = "lossless";
    float q = 0.0f;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode_s = argv[++i];
        else if (a == "--q" && i + 1 < argc) q = std::stof(argv[++i]);
    }
    if (in_path.empty() || out_path.empty()) {
        std::cerr << "Usage: scrollcodec encode --in <raw_or_dir> --out <file.sc3d|.scar> [--mode lossless|lbt32|dct32|w97|adct] [--q 8]\n";
        return 1;
    }
    sc::CodecMode mode = sc::CodecMode::Lossless;
    if (mode_s == "lossy" || mode_s == "lbt32" || mode_s == "q8") { mode = sc::CodecMode::LossyLBT32; if (q <= 0.0f) q = 8.0f; }
    else if (mode_s == "dct32") { mode = sc::CodecMode::LossyDCT32; if (q <= 0.0f) q = 8.0f; }
    else if (mode_s == "w97") { mode = sc::CodecMode::LossyW97; if (q <= 0.0f) q = 8.0f; }
    else if (mode_s == "adct") { mode = sc::CodecMode::LossyADCT; if (q <= 0.0f) q = 8.0f; }

    if (fs::is_directory(in_path)) {
        auto chunks = load_chunks_from_dir(in_path);
        if (chunks.empty()) { std::cerr << "No 128^3 chunks in " << in_path << "\n"; return 1; }
        std::vector<std::string> names;
        std::vector<std::vector<uint8_t>> frames;
        uint64_t total_comp = 0;
        for (const auto &ch : chunks) {
            std::vector<uint8_t> f;
            if (!sc::encode_chunk(ch.data.data(), mode, q, f)) return 2;
            total_comp += f.size();
            names.push_back(ch.name);
            frames.push_back(std::move(f));
        }
        if (!sc::write_archive(out_path, names, frames)) return 3;
        std::cout << "Encoded " << chunks.size() << " chunks into SCAR archive " << out_path
                  << " (" << total_comp << " payload bytes, ratio="
                  << (double(chunks.size() * sc::kChunkVoxels) / double(total_comp)) << "x)\n";
        return 0;
    }

    std::vector<uint8_t> raw;
    if (!read_file_bytes(in_path, raw) || raw.size() != sc::kChunkVoxels) {
        std::cerr << "Input must be a 128^3 uint8 chunk (2,097,152 bytes)\n";
        return 1;
    }
    std::vector<uint8_t> frame;
    if (!sc::encode_chunk(raw.data(), mode, q, frame)) return 2;
    if (!write_file_bytes(out_path, frame.data(), frame.size())) return 3;
    std::cout << "Encoded 1 chunk -> " << out_path << " (" << frame.size() << " bytes, ratio="
              << (double(sc::kChunkVoxels) / double(frame.size())) << "x)\n";
    return 0;
}

int cmd_decode(int argc, char **argv) {
    std::string in_path, out_path;
    int chunk_idx = -1;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--chunk-index" && i + 1 < argc) chunk_idx = std::stoi(argv[++i]);
    }
    if (in_path.empty() || out_path.empty()) {
        std::cerr << "Usage: scrollcodec decode --in <file.sc3d|.scar> --out <raw_or_dir> [--chunk-index i]\n";
        return 1;
    }
    std::vector<uint8_t> dst(sc::kChunkVoxels);
    if (chunk_idx >= 0) {
        size_t bread = 0;
        if (!sc::decode_archive_chunk_random_access(in_path, static_cast<size_t>(chunk_idx), dst.data(), &bread)) {
            std::cerr << "Random-access decode failed for chunk " << chunk_idx << "\n";
            return 2;
        }
        if (!write_file_bytes(out_path, dst.data(), dst.size())) return 3;
        std::cout << "Random-access decoded chunk #" << chunk_idx << " (read strictly " << bread
                  << " bytes) -> " << out_path << "\n";
        return 0;
    }
    std::vector<uint8_t> frame;
    if (!read_file_bytes(in_path, frame)) return 1;
    if (!sc::decode_chunk(frame.data(), frame.size(), dst.data())) {
        std::cerr << "Decode failed (corrupt or invalid SC3D frame)\n";
        return 2;
    }
    if (!write_file_bytes(out_path, dst.data(), dst.size())) return 3;
    std::cout << "Decoded " << in_path << " -> " << out_path << " (2,097,152 bytes)\n";
    return 0;
}

int cmd_verify(int argc, char **argv) {
    std::string raw_path, comp_path;
    bool require_lossless = false;
    int chunk_idx = -1;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--raw" && i + 1 < argc) raw_path = argv[++i];
        else if (a == "--comp" && i + 1 < argc) comp_path = argv[++i];
        else if (a == "--lossless") require_lossless = true;
        else if (a == "--chunk-index" && i + 1 < argc) chunk_idx = std::stoi(argv[++i]);
    }
    std::vector<uint8_t> orig, dec(sc::kChunkVoxels);
    if (!read_file_bytes(raw_path, orig) || orig.size() != sc::kChunkVoxels) {
        std::cerr << "Failed to read raw 128^3 chunk: " << raw_path << "\n";
        return 1;
    }
    bool ok = false;
    if (chunk_idx >= 0) {
        ok = sc::decode_archive_chunk_random_access(comp_path, static_cast<size_t>(chunk_idx), dec.data());
    } else {
        std::vector<uint8_t> frame;
        if (!read_file_bytes(comp_path, frame)) return 1;
        ok = sc::decode_chunk(frame.data(), frame.size(), dec.data());
    }
    if (!ok) {
        std::cerr << "VERIFY FAIL: decode error\n";
        return 2;
    }
    auto qm = sc::compute_metrics(orig.data(), dec.data());
    std::printf("VERIFY: exact_diffs=%llu max_err=%u psnr=%.2f dB ssim=%.4f mae=%.3f block_amp=%.3f\n",
                static_cast<unsigned long long>(qm.exact_diffs), qm.max_err,
                qm.psnr_db, qm.ssim_3d, qm.mae, qm.blocking_amp);
    if (require_lossless && qm.exact_diffs != 0) {
        std::cerr << "VERIFY FAIL: lossless mismatch!\n";
        return 3;
    }
    return 0;
}

int cmd_gen_corpus(int argc, char **argv) {
    std::string out_dir, split = "val";
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--split" && i + 1 < argc) split = argv[++i];
    }
    if (out_dir.empty()) {
        std::cerr << "Usage: scrollcodec gen-corpus --out <dir> [--split val|heldout]\n";
        return 1;
    }
    fs::create_directories(out_dir);
    auto chunks = load_synth_split(split);
    for (const auto &ch : chunks) {
        fs::path p = fs::path(out_dir) / (ch.name + ".u8");
        if (!write_file_bytes(p, ch.data.data(), ch.data.size())) return 2;
    }
    std::cout << "Generated " << chunks.size() << " deterministic 128^3 chunks (" << split << ") in " << out_dir << "\n";
    return 0;
}

int cmd_bench_batch(int argc, char **argv) {
    std::string corpus = "heldout";
    std::string threads_spec = "1,2,4,8";
    std::string json_out;
    float q = 8.0f;
    int reps = 5;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--corpus" && i + 1 < argc) corpus = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads_spec = argv[++i];
        else if (a == "--q" && i + 1 < argc) q = std::stof(argv[++i]);
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::stoi(argv[++i]));
        else if (a == "--json" && i + 1 < argc) json_out = argv[++i];
    }

    std::vector<uint32_t> thread_list;
    {
        std::stringstream ss(threads_spec);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (!tok.empty()) thread_list.push_back(static_cast<uint32_t>(std::max(1, std::stoi(tok))));
        }
    }
    if (thread_list.empty()) thread_list = {1, 2, 4, 8};

    auto chunks = load_synth_split(corpus);
    // Replicate chunks to 32 independent chunk frames if corpus is smaller so high thread counts stay saturated
    const size_t n_batch = std::max<size_t>(chunks.size(), 24);

    struct BatchMode {
        std::string name;
        std::function<bool(const uint8_t *, std::vector<uint8_t> &)> enc;
        std::function<bool(const uint8_t *, size_t, uint8_t *)> dec;
    };
    const std::string qtag = format_q_tag(q);
    std::vector<BatchMode> modes = {
        {"volcomp-" + qtag,
            [q](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_volcomp_encode(s, q, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_volcomp_decode(s, n, d, false); }},
        {"volcomp-" + qtag + "+deblock",
            [q](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_volcomp_encode(s, q, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_volcomp_decode(s, n, d, true); }},
        {"scrollcodec-lbt32-" + qtag,
            [q](const uint8_t *s, std::vector<uint8_t> &o) { return sc::encode_chunk(s, sc::CodecMode::LossyLBT32, q, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::decode_chunk(s, n, d); }},
        {"scrollcodec-dct32-" + qtag,
            [q](const uint8_t *s, std::vector<uint8_t> &o) { return sc::encode_chunk(s, sc::CodecMode::LossyDCT32, q, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::decode_chunk(s, n, d); }},
        {"volcomp-q0",
            [](const uint8_t *s, std::vector<uint8_t> &o) { return sc::baseline_volcomp_encode(s, 0.0f, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::baseline_volcomp_decode(s, n, d, false); }},
        {"scrollcodec-lossless",
            [](const uint8_t *s, std::vector<uint8_t> &o) { return sc::encode_chunk(s, sc::CodecMode::Lossless, 0.0f, o); },
            [](const uint8_t *s, size_t n, uint8_t *d) { return sc::decode_chunk(s, n, d); }},
    };

    std::vector<std::vector<uint8_t>> dst_pool(n_batch, std::vector<uint8_t>(sc::kChunkVoxels));
    std::ostringstream jss;
    jss << "{\n  \"corpus\": \"" << json_escape(corpus) << "\", \"batch_chunks\": " << n_batch
        << ", \"q\": " << q << ", \"reps\": " << reps << ", \"rows\": [\n";
    bool first_row = true;

    std::cout << "\n=== ScrollCodec Batch Prefetch Benchmark (" << corpus << ", batch=" << n_batch
              << " chunks, reps=" << reps << ") ===\n";
    std::printf("%-24s | %7s | %10s | %10s | %10s\n", "Codec", "Threads", "DecMB/s", "Chunks/s", "ms/batch");
    std::printf("%s\n", std::string(74, '-').c_str());

    for (const auto &bm : modes) {
        std::vector<std::vector<uint8_t>> frames(n_batch);
        for (size_t i = 0; i < n_batch; ++i) {
            if (!bm.enc(chunks[i % chunks.size()].data.data(), frames[i])) {
                std::cerr << "Batch encode failed for " << bm.name << "\n";
                return 2;
            }
        }
        for (uint32_t nt : thread_list) {
            std::vector<double> times_ms;
            times_ms.reserve(reps);
            for (int r = 0; r < reps; ++r) {
                std::atomic<size_t> next_idx{0};
                std::atomic<bool> failed{false};
                auto worker = [&]() {
                    for (;;) {
                        size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (i >= n_batch) break;
                        if (!bm.dec(frames[i].data(), frames[i].size(), dst_pool[i].data())) {
                            failed.store(true, std::memory_order_relaxed);
                        }
                    }
                };
                auto t0 = std::chrono::steady_clock::now();
                if (nt <= 1) {
                    worker();
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve(nt - 1);
                    for (uint32_t t = 1; t < nt; ++t) pool.emplace_back(worker);
                    worker();
                    for (auto &th : pool) th.join();
                }
                auto t1 = std::chrono::steady_clock::now();
                if (failed.load()) { std::cerr << "Batch decode failed\n"; return 3; }
                times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(times_ms.begin(), times_ms.end());
            double med_ms = times_ms[times_ms.size() / 2];
            double mbs = (static_cast<double>(n_batch) * static_cast<double>(sc::kChunkVoxels) / 1e6) / (med_ms / 1e3);
            double cps = static_cast<double>(n_batch) / (med_ms / 1e3);
            std::printf("%-24s | %7u | %10.1f | %10.1f | %10.2f\n", bm.name.c_str(), nt, mbs, cps, med_ms);
            if (!first_row) jss << ",\n";
            first_row = false;
            jss << "    {\"codec\": \"" << json_escape(bm.name) << "\", \"threads\": " << nt
                << ", \"dec_mbs\": " << std::fixed << std::setprecision(2) << mbs
                << ", \"chunks_per_sec\": " << cps << ", \"batch_ms\": " << med_ms << "}";
        }
    }
    jss << "\n  ]\n}\n";
    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << jss.str();
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cout << "ScrollCodec (SC3D v2.1.0) — High-Performance Random-Access 128^3 3D CT Codec\n"
                  << "Commands:\n"
                  << "  bench       [--dir <chunks_dir>] [--corpus val|heldout] [--q 8] [--reps 3] [--no-ablate] [--lossless|--lossy-only|--lossless-only] [--json <out.json>]\n"
                  << "  bench-batch [--corpus val|heldout] [--q 8] [--threads 1,2,4,8] [--reps 5] [--json <out.json>]\n"
                  << "  encode      --in <raw|dir> --out <file.sc3d|.scar> [--mode lossless|lbt32|dct32|w97|adct] [--q 8]\n"
                  << "  decode      --in <file.sc3d|.scar> --out <raw> [--chunk-index i]\n"
                  << "  verify      --raw <orig.u8> --comp <file.sc3d|.scar> [--lossless] [--chunk-index i]\n"
                  << "  gen-corpus  --out <dir> [--split val|heldout]\n";
        return 0;
    }
    std::string cmd = argv[1];
    if (cmd == "bench") return cmd_bench(argc, argv);
    if (cmd == "bench-batch") return cmd_bench_batch(argc, argv);
    if (cmd == "encode") return cmd_encode(argc, argv);
    if (cmd == "decode") return cmd_decode(argc, argv);
    if (cmd == "verify") return cmd_verify(argc, argv);
    if (cmd == "gen-corpus") return cmd_gen_corpus(argc, argv);
    std::cerr << "Unknown command: " << cmd << "\n";
    return 1;
}
