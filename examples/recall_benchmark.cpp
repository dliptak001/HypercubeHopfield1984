// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak
//
// How the Hopfield class handles graded exemplars, scored on magnitudes:
// cosine and RMS error of the latch against the stored pattern. Patterns are
// 1024 floats: the first 50 are the real exemplars, any beyond that are
// synthesized uniform in [-1, 1] from a fixed seed. At dim above 10 each
// pattern is tiled onto every copy of the low-10-bit cube. Four modes:
//   tune  dim [P] [d]   gain x input_gain x eta grid around the scaling rule
//   table dim [P]       the scaling-rule point at every distance, P from 1 up
//   scale dim [P] [d]   a wide gain x input_gain grid at one distance
//   time  dim [P] [d]   one network at the scaling-rule point, on one thread:
//                       seconds spent in Train, Energy, and Latch, and a hash
//                       of the weights and of every latch; then the same
//                       training as one many-exposure Train call
// A fifth argument names the exemplar file; the default is kPath. If the
// file cannot be opened every pattern is synthesized and the banner says so.
// Columns: stored is a stored pattern latched as itself; repair is a pattern
// with 25% of its sites randomized, cosine to the pattern before and after the
// settle, and how often the latch is nearest the right pattern; novel is a
// never-stored pattern, cosine to its own input and to the nearest stored one.
// Grid cells are independent (one Hopfield each) and run on a pool of
// hardware_concurrency - 1 threads; rows print in grid order when all are done.
// The time mode uses no pool. It runs the whole measurement kTimeRepeats times
// on the calling thread and reports the fastest; the hashes are equal between
// two builds exactly when the weights and the latches are bit-for-bit equal.

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "Hopfield.h"
#include "Rng.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

constexpr size_t kE = 1024;
constexpr size_t kReal = 50;
// HOPFIELD_DATA_DIR is the repository's data/ directory, set by CMake.
constexpr char kPath[] = HOPFIELD_DATA_DIR "/exemplars.bin";
constexpr int kPasses = 50;
constexpr double kCorrupt = 0.25;
constexpr int kTrials = 3;
constexpr int kTimeRepeats = 3;

using Pat = std::vector<float>;
using Clock = std::chrono::steady_clock;

static double Since(Clock::time_point t0)
{
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

constexpr uint64_t kHashStart = 14695981039346656037ull;

// FNV-1a over the bytes of @p x, continuing from @p h.
static uint64_t Hash(std::span<const float> x, uint64_t h = kHashStart)
{
    const auto* p = reinterpret_cast<const unsigned char*>(x.data());
    for (size_t i = 0; i < x.size() * sizeof(float); ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

// What the time mode records about the latches of one Measure.
struct LatchStats
{
    double seconds = 0;
    size_t latches = 0, sweeps = 0, at_rest = 0;
    uint64_t hash = kHashStart;
};

// net.Latch(e). With @p st, also times the call and adds its sweeps and its
// cube to the record.
static std::span<const float> Latch(Hopfield& net, std::span<const float> e, LatchStats* st)
{
    if (st == nullptr)
        return net.Latch(e);
    const auto t0 = Clock::now();
    const std::span<const float> cube = net.Latch(e);
    st->seconds += Since(t0);
    ++st->latches;
    st->sweeps += net.SweepCount();
    st->at_rest += net.AtRest() ? 1 : 0;
    st->hash = Hash(cube, st->hash);
    return cube;
}

// Pins the calling thread to one fast core where Windows reports cores of
// different speeds, so the scheduler cannot move a timed run onto a slow one.
// Does nothing where the cores are all alike or the system is not Windows.
// Returns true if the thread was pinned.
static bool PinToFastCore()
{
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0)
        return false;
    std::vector<unsigned char> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len))
        return false;
    // Each record is one core. A higher efficiency class is a faster core.
    int best = -1, worst = 256;
    const PROCESSOR_RELATIONSHIP* pick = nullptr;
    for (DWORD off = 0; off < len;) {
        const auto* rec = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (rec->Size == 0)
            break;
        if (rec->Relationship == RelationProcessorCore && rec->Processor.GroupCount > 0) {
            const int cls = static_cast<int>(rec->Processor.EfficiencyClass);
            worst = std::min(worst, cls);
            if (cls > best) { best = cls; pick = &rec->Processor; }
        }
        off += rec->Size;
    }
    if (pick == nullptr || best == worst)
        return false;
    GROUP_AFFINITY ga{};
    ga.Mask = pick->GroupMask[0].Mask;
    ga.Group = pick->GroupMask[0].Group;
    return SetThreadGroupAffinity(GetCurrentThread(), &ga, nullptr) != 0;
#else
    return false;
#endif
}

// Compiler, the widest vector instructions it was allowed to use, and whether
// fast-math and optimization were on: what a time has to be read against.
static std::string BuildInfo()
{
#if defined(__clang__)
    std::string s = "clang " __clang_version__;
#elif defined(__GNUC__)
    std::string s = "gcc " __VERSION__;
#elif defined(_MSC_VER)
    std::string s = "msvc " + std::to_string(_MSC_VER);
#else
    std::string s = "unknown compiler";
#endif
#if defined(__AVX512F__)
    s += ", AVX-512";
#elif defined(__AVX2__)
    s += ", AVX2";
#elif defined(__SSE4_2__)
    s += ", SSE4.2";
#endif
#if defined(__FAST_MATH__)
    s += ", fast-math";
#endif
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__OPTIMIZE__)
    s += ", NOT OPTIMIZED (use a Release build)";
#endif
    return s;
}

static HopfieldConfig Cfg(size_t dim, size_t distance, float input_gain, float gain, float eta)
{
    return {.dim = dim, .gain = gain, .sweep_budget = 64, .rest_tolerance = 0.01f,
            .eta = eta, .input_gain = input_gain, .seed = 0, .distance = distance};
}

// The scaling rule, normalized to the measured dim 10 point (degree 252:
// gain 0.03, input_gain 20).
static float RuleGain(size_t degree) { return 7.56f / static_cast<float>(degree); }
static float RuleInputGain(size_t degree) { return static_cast<float>(degree) / 12.6f; }

// cube has length N; e has length 2^k and is tiled the way Latch tiles it.
static double Cos(std::span<const float> cube, std::span<const float> e)
{
    const size_t m = e.size() - 1;
    double ab = 0, aa = 0, bb = 0;
    for (size_t v = 0; v < cube.size(); ++v) {
        const double x = cube[v], y = e[v & m];
        ab += x * y; aa += x * x; bb += y * y;
    }
    return (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 0.0;
}

static double Rms(std::span<const float> cube, std::span<const float> e)
{
    const size_t m = e.size() - 1;
    double s = 0;
    for (size_t v = 0; v < cube.size(); ++v) { const double d = cube[v] - e[v & m]; s += d * d; }
    return std::sqrt(s / cube.size());
}

static size_t Nearest(std::span<const float> cube, const std::vector<Pat>& ps)
{
    size_t best = 0; double bc = -2;
    for (size_t j = 0; j < ps.size(); ++j) { const double c = Cos(cube, ps[j]); if (c > bc) { bc = c; best = j; } }
    return best;
}

// Reads up to min(P, kReal) real patterns from @p path and synthesizes the
// rest. @p real receives how many were actually read, which is what the
// banner must report: a missing or short file falls through to synthesis.
static std::vector<Pat> LoadPatterns(size_t P, const char* path, size_t& real)
{
    std::vector<Pat> ps;
    std::ifstream in(path, std::ios::binary);
    if (!in)
        std::fprintf(stderr, "cannot open %s; every pattern will be synthesized\n", path);
    Pat p(kE);
    while (ps.size() < std::min(P, kReal) && in.read(reinterpret_cast<char*>(p.data()), kE * sizeof(float)))
        ps.push_back(p);
    real = ps.size();
    std::mt19937_64 rng(1234);
    while (ps.size() < P) {
        for (auto& x : p) x = static_cast<float>(RngUniform11(rng));
        ps.push_back(p);
    }
    return ps;
}

struct Row { double stored_cos, stored_rms, in_cos, out_cos, id, novel_self, novel_max; };

// @p st, when given, receives the time and record of every Latch call; the
// scoring between the calls is not timed.
static Row Measure(Hopfield& net, const std::vector<Pat>& ps, std::mt19937_64& rng,
                   LatchStats* st = nullptr)
{
    Row r{};
    const size_t P = ps.size();
    for (auto& e : ps) {
        auto latch = Latch(net, e, st);
        r.stored_cos += Cos(latch, e);
        r.stored_rms += Rms(latch, e);
    }
    r.stored_cos /= P; r.stored_rms /= P;

    int tot = 0;
    for (size_t i = 0; i < P; ++i)
        for (int t = 0; t < kTrials; ++t, ++tot) {
            Pat q = ps[i];
            for (auto& x : q) if (RngUniform01(rng) < kCorrupt) x = static_cast<float>(RngUniform11(rng));
            r.in_cos += Cos(q, ps[i]);
            auto latch = Latch(net, q, st);
            r.out_cos += Cos(latch, ps[i]);
            r.id += Nearest(latch, ps) == i;
        }
    r.in_cos /= tot; r.out_cos /= tot; r.id = 100.0 * r.id / tot;

    for (int t = 0; t < 5; ++t) {
        Pat q(kE);
        for (auto& x : q) x = static_cast<float>(RngUniform11(rng));
        auto latch = Latch(net, q, st);
        r.novel_self += Cos(latch, q);
        double mx = -2; for (auto& e : ps) mx = std::max(mx, Cos(latch, e));
        r.novel_max += mx;
    }
    r.novel_self /= 5; r.novel_max /= 5;
    return r;
}

static Row Run(size_t dim, size_t d, float ig, float gain, float eta, const std::vector<Pat>& ps)
{
    Hopfield net(Cfg(dim, d, ig, gain, eta));
    for (int it = 0; it < kPasses; ++it) for (auto& e : ps) net.Train(e);
    std::mt19937_64 rng(7);
    return Measure(net, ps, rng);
}

static void PrintRow(const Row& r)
{
    std::printf("%.3f / %.3f  | %.3f -> %.3f  %3.0f%%  | %.3f  %.3f\n",
                r.stored_cos, r.stored_rms, r.in_cos, r.out_cos, r.id, r.novel_self, r.novel_max);
}

// A grid cell: its row label and the work that produces its Row.
struct Cell { std::string label; std::function<Row()> run; };

// Run every cell on a worker pool, then print them in order.
static void RunCells(const std::vector<Cell>& cells)
{
    std::vector<Row> rows(cells.size());
    std::atomic<size_t> next{0}, done{0};
    const unsigned cores = std::thread::hardware_concurrency();   // 0 when the system cannot say
    const unsigned workers = cores > 1 ? cores - 1 : 1;
    std::vector<std::thread> pool;
    for (size_t w = 0; w < std::min<size_t>(workers, cells.size()); ++w)
        pool.emplace_back([&] {
            for (size_t i = next++; i < cells.size(); i = next++) {
                rows[i] = cells[i].run();
                std::fprintf(stderr, "  cell %zu/%zu done\n", ++done, cells.size());
            }
        });
    for (auto& t : pool) t.join();
    for (size_t i = 0; i < cells.size(); ++i) { std::printf("%s", cells[i].label.c_str()); PrintRow(rows[i]); }
    std::fflush(stdout);
}

static std::string Fmt(const char* f, auto... a)
{
    char b[128]; std::snprintf(b, sizeof b, f, a...); return b;
}

int main(int argc, char** argv)
{
    const std::string_view mode = argc > 1 ? argv[1] : "table";
    const size_t dim = argc > 2 ? static_cast<size_t>(std::atoi(argv[2])) : 10;
    const int p_arg = argc > 3 ? std::atoi(argv[3]) : 50;
    if (p_arg < 1) { std::printf("P must be 1 or more\n"); return 1; }
    const size_t P = static_cast<size_t>(p_arg);
    const size_t dmid = std::max<size_t>(1, dim / 2);
    const size_t d = argc > 4 ? static_cast<size_t>(std::atoi(argv[4])) : dmid;
    const char* path = argc > 5 ? argv[5] : kPath;
    if (dim < 10 || dim > 31) { std::printf("dim must be 10..31 (patterns are 1024 floats)\n"); return 1; }
    // Checked here, on the main thread: a throw inside a pool worker would terminate without a message.
    if (d < 1 || d > dmid) { std::printf("d must be 1..%zu for dim %zu\n", dmid, dim); return 1; }

    size_t real = 0;
    const std::vector<Pat> ps = LoadPatterns(P, path, real);
    std::printf("dim %zu, %zu patterns (%zu real from %s, %zu synthesized), %d passes, %.0f%% corrupted\n",
                dim, P, real, path, P - real, kPasses, 100 * kCorrupt);

    if (mode == "time") {
        const size_t degree = Hopfield(Cfg(dim, d, 1.f, 1.f, 1.f)).Degree();
        const float gain = RuleGain(degree), ig = RuleInputGain(degree), eta = 0.003f;
        const HopfieldConfig cfg = Cfg(dim, d, ig, gain, eta);
        const bool pinned = PinToFastCore();
        std::printf("time: distance %zu, degree %zu, gain %.4f, input_gain %.1f, eta %.4f, "
                    "sweep_budget %zu, rest_tolerance %.2f, zero start\n",
                    d, degree, gain, ig, eta, cfg.sweep_budget, cfg.rest_tolerance);
        std::printf("build: %s; 1 thread, %s; %d repeats\n", BuildInfo().c_str(),
                    pinned ? "pinned to a fast core" : "not pinned", kTimeRepeats);

        // An edge is one neighbor pair, N * degree / 2 of them; a sweep reads every tap of every vertex.
        const double edges = static_cast<double>(size_t{1} << dim) * static_cast<double>(degree) / 2.0;
        const size_t trains = static_cast<size_t>(kPasses) * ps.size();
        double best_train = 1e300, best_energy = 1e300, best_latch = 1e300, energy_sum = 0;
        LatchStats stats;
        Row row{};
        for (int rep = 0; rep < kTimeRepeats; ++rep) {
            Hopfield net(cfg);
            auto t0 = Clock::now();
            for (int it = 0; it < kPasses; ++it) for (auto& e : ps) net.Train(e);
            const double train_s = Since(t0);
            const uint64_t weight_hash = Hash(net.Weights());

            t0 = Clock::now();
            energy_sum = 0;
            for (auto& e : ps) energy_sum += net.Energy(e);
            const double energy_s = Since(t0);

            std::mt19937_64 rng(7);
            stats = LatchStats{};
            row = Measure(net, ps, rng, &stats);

            std::printf("run %d: train %.3f s | energy %.4f s | latch %.3f s | weights %016llx | latches %016llx\n",
                        rep + 1, train_s, energy_s, stats.seconds,
                        static_cast<unsigned long long>(weight_hash),
                        static_cast<unsigned long long>(stats.hash));
            std::fflush(stdout);
            best_train = std::min(best_train, train_s);
            best_energy = std::min(best_energy, energy_s);
            best_latch = std::min(best_latch, stats.seconds);
        }

        // The same training as one many-exposure Train call, on a fresh
        // network each time. Its weights hash must equal the loop's.
        std::vector<float> all;
        for (auto& e : ps) all.insert(all.end(), e.begin(), e.end());
        double best_batch = 1e300;
        for (int rep = 0; rep < kTimeRepeats; ++rep) {
            Hopfield net(cfg);
            const auto t0 = Clock::now();
            net.Train(all, ps.size(), static_cast<size_t>(kPasses));
            const double batch_s = Since(t0);
            std::printf("one-call run %d: train %.3f s | weights %016llx\n", rep + 1, batch_s,
                        static_cast<unsigned long long>(Hash(net.Weights())));
            std::fflush(stdout);
            best_batch = std::min(best_batch, batch_s);
        }

        std::printf("best one-call train %8.3f s: 1 call, %.3f ns per edge per step\n",
                    best_batch, 1e9 * best_batch / (static_cast<double>(trains) * edges));
        std::printf("best train  %8.3f s: %zu calls, %.4f ms per call, %.3f ns per edge\n",
                    best_train, trains, 1e3 * best_train / static_cast<double>(trains),
                    1e9 * best_train / (static_cast<double>(trains) * edges));
        std::printf("best energy %8.4f s: %zu calls, %.4f ms per call, %.3f ns per edge, sum %.6f\n",
                    best_energy, ps.size(), 1e3 * best_energy / static_cast<double>(ps.size()),
                    1e9 * best_energy / (static_cast<double>(ps.size()) * edges), energy_sum);
        std::printf("best latch  %8.3f s: %zu latches, %zu sweeps, %zu at rest, %.4f ms per sweep, %.3f ns per tap\n",
                    best_latch, stats.latches, stats.sweeps, stats.at_rest,
                    1e3 * best_latch / static_cast<double>(stats.sweeps),
                    1e9 * best_latch / (static_cast<double>(stats.sweeps) * 2.0 * edges));
        std::printf("stored cos %.6f rms %.6f | repair %.6f -> %.6f id %.1f%% | novel self %.6f max %.6f\n",
                    row.stored_cos, row.stored_rms, row.in_cos, row.out_cos, row.id,
                    row.novel_self, row.novel_max);
        return 0;
    }

    if (mode == "tune") {
        const size_t degree = Hopfield(Cfg(dim, d, 1.f, 1.f, 1.f)).Degree();
        const float g0 = RuleGain(degree), i0 = RuleInputGain(degree);
        std::printf("tune: distance %zu, degree %zu, rule gain %.4f input_gain %.1f\n", d, degree, g0, i0);
        std::printf("%7s %8s %8s | %-16s | %-24s | %s\n", "eta", "gain", "in_gain", "stored cos / rms", "repair in->out  id%", "novel self  max");
        std::vector<Cell> cells;
        for (float eta : {0.0015f, 0.003f})
            for (float gf : {0.5f, 1.f, 2.f})
                for (float igf : {0.5f, 1.f, 2.f}) {
                    const float gain = g0 * gf, ig = i0 * igf;
                    cells.push_back({Fmt("%7.4f %8.4f %8.1f | ", eta, gain, ig),
                                     [=, &ps] { return Run(dim, d, ig, gain, eta, ps); }});
                }
        RunCells(cells);
        return 0;
    }

    if (mode == "scale") {
        const size_t degree = Hopfield(Cfg(dim, d, 1.f, 1.f, 1.f)).Degree();
        std::printf("scale: distance %zu, degree %zu, eta 0.003\n", d, degree);
        std::printf("%8s %8s | %-16s | %-24s | %s\n", "gain", "in_gain", "stored cos / rms", "repair in->out  id%", "novel self  max");
        std::vector<Cell> cells;
        for (float gain : {1.5f, 0.5f, 0.15f, 0.05f, 0.015f, 0.005f})
            for (float ig : {1.f, 5.f, 20.f, 100.f})
                cells.push_back({Fmt("%8.4f %8.1f | ", gain, ig),
                                 [=, &ps] { return Run(dim, d, ig, gain, 0.003f, ps); }});
        RunCells(cells);
        return 0;
    }

    std::printf("table: scaling-rule point at every distance, eta 0.003\n");
    std::printf("%2s %6s %4s | %-16s | %-24s | %s\n", "d", "degree", "P", "stored cos / rms", "repair in->out  id%", "novel self  max");
    std::vector<Cell> cells;
    for (size_t dd = 1; dd <= dmid; ++dd) {
        const size_t degree = Hopfield(Cfg(dim, dd, 1.f, 1.f, 1.f)).Degree();
        for (size_t p : {size_t{1}, size_t{2}, size_t{5}, size_t{10}, size_t{20}, size_t{50}, size_t{100}, size_t{200}}) {
            if (p > ps.size()) break;
            cells.push_back({Fmt("%2zu %6zu %4zu | ", dd, degree, p), [=, &ps] {
                std::vector<Pat> sub(ps.begin(), ps.begin() + p);
                return Run(dim, dd, RuleInputGain(degree), RuleGain(degree), 0.003f, sub);
            }});
        }
    }
    RunCells(cells);
    return 0;
}
