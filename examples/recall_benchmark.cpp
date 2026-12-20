// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak
//
// Measures how the Hopfield class stores and repairs graded patterns, and
// how long it takes. Patterns are 1024 floats: the first 50 are the bundled
// exemplars, any beyond that are synthesized uniform in [-1, 1] from a fixed
// seed. At dim above 10 the cube holds each pattern several times over.
// Usage: hopfield_recall_benchmark [mode [dim [patterns [distance [file]]]]];
// "help" as the mode prints the arguments. Four modes:
//   table  the rule's settings at every distance, storing 1 pattern and up
//   tune   eta, gain, and input gain around the rule, at one distance
//   scale  a wide grid of gain and input gain, at one distance
//   time   seconds spent in Train, Energy, and Latch on one thread, and a
//          hash of the weights and of every latch; then the same training
//          as one Train call and the same latches as many-exposure Latch calls
// The rule is gain = 7.56 / degree, input gain = degree / 12.6, eta 0.003.
// Every mode prints what it measured, what each column means, and a reading
// of the result. Scores: stored is a stored pattern latched as itself;
// repair is a pattern with 25% of its values replaced by noise, cosine to
// the pattern before and after the settle, and how often the settled cube is
// closest to the right pattern; never stored is a random pattern, cosine of
// the settled cube to the pattern itself and to its closest stored pattern.
// The three grid modes train one Hopfield per row on a pool of
// hardware_concurrency - 1 threads and print the rows in order when all are
// done. The time mode uses no pool: it runs the whole measurement
// kTimeRepeats times on the calling thread and reports the fastest. Two
// builds print equal hashes exactly when their weights and latches are equal
// bit for bit.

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
#include <cstddef>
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
// Damaged copies of each pattern, and never-stored patterns, that Measure latches.
constexpr int kTrials = 3;
constexpr int kNovel = 5;
constexpr int kTimeRepeats = 3;
// Exposures the time mode hands to one many-exposure Latch call.
constexpr size_t kLatchBatch = 32;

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
    std::vector<float> exposures;   // every exposure latched, one after another
};

// net.Latch(e). With @p st, also times the call and adds its sweeps and its
// cube to the record.
static std::span<const float> Latch(Hopfield& net, std::span<const float> e, LatchStats* st)
{
    if (st == nullptr)
        return net.Latch(e);
    st->exposures.insert(st->exposures.end(), e.begin(), e.end());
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
    return {.dim = dim, .gain = gain, .sweep_budget = 10, .rest_tolerance = 0.01f,
            .eta = eta, .input_gain = input_gain, .seed = 0, .distance = distance};
}

// Neighbors per vertex, C(dim, distance), as Hopfield::Degree() gives it.
static size_t Degree(size_t dim, size_t distance)
{
    uint64_t c = 1;   // exact at every step for dim <= 31
    for (uint64_t i = 1; i <= distance; ++i)
        c = c * (dim - distance + i) / i;
    return static_cast<size_t>(c);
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

    for (int t = 0; t < kNovel; ++t) {
        Pat q(kE);
        for (auto& x : q) x = static_cast<float>(RngUniform11(rng));
        auto latch = Latch(net, q, st);
        r.novel_self += Cos(latch, q);
        double mx = -2; for (auto& e : ps) mx = std::max(mx, Cos(latch, e));
        r.novel_max += mx;
    }
    r.novel_self /= kNovel; r.novel_max /= kNovel;
    return r;
}

// The patterns one after another, as the many-exposure Train takes them.
static std::vector<float> Flatten(const std::vector<Pat>& ps)
{
    std::vector<float> all;
    all.reserve(ps.size() * kE);
    for (auto& e : ps) all.insert(all.end(), e.begin(), e.end());
    return all;
}

static Row Run(size_t dim, size_t d, float ig, float gain, float eta, const std::vector<Pat>& ps)
{
    Hopfield net(Cfg(dim, d, ig, gain, eta));
    net.Train(Flatten(ps), ps.size(), static_cast<size_t>(kPasses));
    std::mt19937_64 rng(7);
    return Measure(net, ps, rng);
}

static std::string Fmt(const char* f, auto... a)
{
    char b[160]; std::snprintf(b, sizeof b, f, a...); return b;
}

// One row of a grid: the text of its leading columns, the work that produces
// its scores, and the block of rows it is printed with.
struct Cell { std::string label; std::function<Row()> run; size_t group = 0; };

// Runs every cell on a worker pool and returns the rows in cell order.
static std::vector<Row> RunCells(const std::vector<Cell>& cells)
{
    std::vector<Row> rows(cells.size());
    std::atomic<size_t> next{0};
    const unsigned cores = std::thread::hardware_concurrency();   // 0 when the system cannot say
    const size_t workers = std::min<size_t>(cores > 1 ? cores - 1 : 1, cells.size());
    std::printf("Training and scoring %zu networks, one for each row, on %zu threads.\n",
                cells.size(), workers);
    std::fflush(stdout);
    const auto t0 = Clock::now();
    std::vector<std::thread> pool;
    for (size_t w = 0; w < workers; ++w)
        pool.emplace_back([&] {
            for (size_t i = next++; i < cells.size(); i = next++)
                rows[i] = cells[i].run();
        });
    for (auto& t : pool) t.join();
    std::printf("Done in %.1f s.\n\n", Since(t0));
    return rows;
}

// The two heading lines of a grid. @p top and @p bottom head the leading
// columns and are as wide as a cell's label.
static void PrintHeadings(const std::string& top, const std::string& bottom)
{
    std::printf("%s| %-17s| %-25s| %s\n", top.c_str(), "stored", "repair", "never stored");
    std::printf("%s| %7s %7s  | %7s %7s %7s  | %7s %8s\n", bottom.c_str(),
                "cosine", "RMS", "before", "after", "right", "itself", "closest");
}

// The rows, a blank line between groups. @p marks holds a note for the end
// of each row, or is empty.
static void PrintRows(const std::vector<Cell>& cells, const std::vector<Row>& rows,
                      const std::vector<std::string>& marks = {})
{
    for (size_t i = 0; i < cells.size(); ++i) {
        if (i > 0 && cells[i].group != cells[i - 1].group) std::printf("\n");
        const Row& r = rows[i];
        std::printf("%s| %7.3f %7.3f  | %7.3f %7.3f %6.0f%%  | %7.3f %8.3f%s\n", cells[i].label.c_str(),
                    r.stored_cos, r.stored_rms, r.in_cos, r.out_cos, r.id, r.novel_self, r.novel_max,
                    marks.empty() ? "" : marks[i].c_str());
    }
    std::fflush(stdout);
}

// The row whose repair ends closest to the pattern.
static size_t HighestRepair(const std::vector<Row>& rows)
{
    size_t best = 0;
    for (size_t i = 1; i < rows.size(); ++i) if (rows[i].out_cos > rows[best].out_cos) best = i;
    return best;
}

// What is being measured: the cube, the patterns, and the training.
// @p degree is 0 for a mode that covers every distance.
static void Banner(const char* title, size_t dim, size_t P, size_t real, const char* path,
                   size_t d, size_t degree)
{
    const size_t n = size_t{1} << dim;
    std::printf("Recall benchmark: %s\n\n", title);
    if (degree > 0)
        std::printf("  cube        dim %zu: %zu vertices, each tied to the %zu at distance %zu\n", dim, n, degree, d);
    else
        std::printf("  cube        dim %zu: %zu vertices\n", dim, n);
    std::printf("  patterns    %zu, of %zu values each", P, kE);
    if (n > kE) std::printf("; the cube holds each one %zu times over", n / kE);
    std::printf("\n");
    if (real > 0) std::printf("              %zu read from %s\n", real, path);
    if (P > real) std::printf("              %zu made from seed 1234\n", P - real);
}

// The three scores every grid row carries.
static void ExplainScores()
{
    std::printf(
        "Each row is one network, trained and then scored three ways. A cosine of 1\n"
        "means two patterns match; 0 means they have nothing in common.\n\n"
        "  stored        Each stored pattern, shown as it was stored. Cosine of the\n"
        "                settled cube to the pattern, and the RMS error; 1 and 0 are exact.\n"
        "  repair        Each stored pattern with %.0f%% of its values replaced by noise,\n"
        "                %d copies of each. Cosine to the pattern before the settle and\n"
        "                after it: the rise is what the memory put back. \"right\" is how\n"
        "                often the settled cube is closest to its own pattern.\n"
        "  never stored  %d random patterns the network was not trained on. Cosine of\n"
        "                the settled cube to the pattern itself and to its closest stored\n"
        "                pattern; near 0 there means it was not pulled onto one.\n\n",
        100 * kCorrupt, kTrials, kNovel);
}

static int Usage(std::FILE* out, const char* why)
{
    if (why != nullptr) std::fprintf(out, "hopfield_recall_benchmark: %s\n\n", why);
    std::fprintf(out,
        "usage: hopfield_recall_benchmark [mode [dim [patterns [distance [file]]]]]\n\n"
        "  mode      what to measure; table when left out\n"
        "              table  the rule's settings at every distance, storing 1 pattern and up\n"
        "              tune   eta at 0.0015 and 0.003, gain and input gain at half, one,\n"
        "                     and two times the rule, at one distance\n"
        "              scale  a wide grid of gain and input gain, at one distance\n"
        "              time   seconds spent in Train, Energy, and Latch on one thread,\n"
        "                     at the rule's settings\n"
        "  dim       10 to 31; 10 when left out. The cube has 2^dim vertices.\n"
        "  patterns  how many to store; 50 when left out. The first %zu come from the\n"
        "            file, the rest from a fixed seed.\n"
        "  distance  how many bits apart two tied vertices are: 1 to dim / 2, and\n"
        "            dim / 2 when left out. The table mode covers them all.\n"
        "  file      patterns of %zu float32 values; the bundled data/exemplars.bin\n"
        "            when left out\n\n"
        "The rule: gain = 7.56 / degree, input gain = degree / 12.6, eta 0.003, where\n"
        "degree is how many vertices each vertex is tied to.\n", kReal, kE);
    return why != nullptr ? 1 : 0;
}

int main(int argc, char** argv)
{
    const std::string_view mode = argc > 1 ? argv[1] : "table";
    if (mode == "help" || mode == "-h" || mode == "--help") return Usage(stdout, nullptr);
    if (mode != "table" && mode != "tune" && mode != "scale" && mode != "time")
        return Usage(stderr, "the mode must be table, tune, scale, or time");
    const size_t dim = argc > 2 ? static_cast<size_t>(std::atoi(argv[2])) : 10;
    const int p_arg = argc > 3 ? std::atoi(argv[3]) : 50;
    if (p_arg < 1) return Usage(stderr, "patterns must be 1 or more");
    const size_t P = static_cast<size_t>(p_arg);
    const size_t dmid = std::max<size_t>(1, dim / 2);
    const size_t d = argc > 4 ? static_cast<size_t>(std::atoi(argv[4])) : dmid;
    const char* path = argc > 5 ? argv[5] : kPath;
    if (dim < 10 || dim > 31) return Usage(stderr, "dim must be 10 to 31, since a pattern has 1024 values");
    // Checked here, on the main thread: a throw inside a pool worker would terminate without a message.
    if (d < 1 || d > dmid) return Usage(stderr, "distance must be 1 to dim / 2");

    size_t real = 0;
    const std::vector<Pat> ps = LoadPatterns(P, path, real);
    const float eta0 = 0.003f;

    if (mode == "time") {
        const size_t degree = Degree(dim, d);
        const float gain = RuleGain(degree), ig = RuleInputGain(degree);
        const HopfieldConfig cfg = Cfg(dim, d, ig, gain, eta0);
        const bool pinned = PinToFastCore();
        Banner("how long training and latching take", dim, P, real, path, d, degree);
        std::printf("  settings    gain %.4f, input gain %.1f, eta %.4f, sweep budget %zu, rest tolerance %.2f\n",
                    gain, ig, eta0, cfg.sweep_budget, cfg.rest_tolerance);
        std::printf("  build       %s\n", BuildInfo().c_str());
        std::printf("  thread      one, %s\n\n", pinned ? "pinned to a fast core" : "not pinned");

        // An edge is one neighbor pair, N * degree / 2 of them; a sweep reads every tap of every vertex.
        const double edges = static_cast<double>(size_t{1} << dim) * static_cast<double>(degree) / 2.0;
        const size_t trains = static_cast<size_t>(kPasses) * P;
        const size_t latches = P * static_cast<size_t>(1 + kTrials) + static_cast<size_t>(kNovel);
        double best_train = 1e300, best_energy = 1e300, best_latch = 1e300, energy_sum = 0;
        uint64_t weight_hash = 0;
        bool agreed = true;
        LatchStats stats;
        Row row{};

        std::printf("Seconds for each run. A run builds a new network, trains it with %zu Train\n"
                    "calls (%d passes over the patterns), takes the energy of each pattern, and\n"
                    "latches %zu times.\n\n", trains, kPasses, latches);
        std::printf("  %3s %10s %10s %10s\n", "run", "Train", "Energy", "Latch");
        for (int rep = 0; rep < kTimeRepeats; ++rep) {
            Hopfield net(cfg);
            auto t0 = Clock::now();
            for (int it = 0; it < kPasses; ++it) for (auto& e : ps) net.Train(e);
            const double train_s = Since(t0);
            const uint64_t wh = Hash(net.Weights());

            t0 = Clock::now();
            double es = 0;
            for (auto& e : ps) es += net.Energy(e);
            const double energy_s = Since(t0);

            std::mt19937_64 rng(7);
            LatchStats st;
            row = Measure(net, ps, rng, &st);

            if (rep > 0 && (wh != weight_hash || st.hash != stats.hash || es != energy_sum)) agreed = false;
            weight_hash = wh; stats = st; energy_sum = es;
            std::printf("  %3d %10.3f %10.4f %10.3f\n", rep + 1, train_s, energy_s, st.seconds);
            std::fflush(stdout);
            best_train = std::min(best_train, train_s);
            best_energy = std::min(best_energy, energy_s);
            best_latch = std::min(best_latch, st.seconds);
        }

        // The same training as one many-exposure Train call, on a fresh
        // network each time. Its weights must equal the loop's.
        const std::vector<float> all = Flatten(ps);
        double best_batch = 1e300;
        uint64_t batch_hash = 0;
        std::printf("\nSeconds for the same training as one Train call, on a new network each time.\n\n");
        std::printf("  %3s %10s\n", "run", "Train");
        for (int rep = 0; rep < kTimeRepeats; ++rep) {
            Hopfield net(cfg);
            const auto t0 = Clock::now();
            net.Train(all, P, static_cast<size_t>(kPasses));
            const double batch_s = Since(t0);
            const uint64_t bh = Hash(net.Weights());
            if (rep > 0 && bh != batch_hash) agreed = false;
            batch_hash = bh;
            std::printf("  %3d %10.3f\n", rep + 1, batch_s);
            std::fflush(stdout);
            best_batch = std::min(best_batch, batch_s);
        }

        // The same latches through the many-exposure Latch, kLatchBatch
        // exposures to a call. Its cubes must equal the loop's.
        double best_many = 1e300;
        uint64_t many_hash = 0;
        size_t many_sweeps = 0;
        {
            Hopfield net(cfg);
            net.Train(all, P, static_cast<size_t>(kPasses));
            const size_t n = net.N();
            std::vector<float> cubes(kLatchBatch * n);
            std::vector<size_t> swept(kLatchBatch);
            std::printf("\nSeconds for the same %zu latches as many-exposure Latch calls, %zu exposures\n"
                        "to a call.\n\n", stats.latches, kLatchBatch);
            std::printf("  %3s %10s\n", "run", "Latch");
            for (int rep = 0; rep < kTimeRepeats; ++rep) {
                double many_s = 0;
                uint64_t mh = kHashStart;
                size_t ms = 0;
                for (size_t i0 = 0; i0 < stats.latches; i0 += kLatchBatch) {
                    const size_t nb = std::min(kLatchBatch, stats.latches - i0);
                    const std::span<const float> ex(stats.exposures.data() + i0 * kE, nb * kE);
                    const std::span<float> out(cubes.data(), nb * n);
                    const auto t0 = Clock::now();
                    net.Latch(ex, nb, out, std::span<size_t>(swept.data(), nb));
                    many_s += Since(t0);
                    mh = Hash(out, mh);
                    for (size_t j = 0; j < nb; ++j) ms += swept[j];
                }
                if (rep > 0 && (mh != many_hash || ms != many_sweeps)) agreed = false;
                many_hash = mh; many_sweeps = ms;
                std::printf("  %3d %10.3f\n", rep + 1, many_s);
                std::fflush(stdout);
                best_many = std::min(best_many, many_s);
            }
        }

        const double steps = static_cast<double>(trains) * edges;
        std::printf("\nThe fastest of the %d runs, and what it comes to for each unit of work.\n\n", kTimeRepeats);
        std::printf("  %-22s %9s %12s   %s\n", "", "seconds", "each call", "each unit of work");
        std::printf("  %-22s %9.3f %9.4f ms   %.3f ns for each edge of one exposure\n",
                    Fmt("Train, %zu calls", trains).c_str(), best_train,
                    1e3 * best_train / static_cast<double>(trains), 1e9 * best_train / steps);
        std::printf("  %-22s %9.3f %12s   %.3f ns for each edge of one exposure\n",
                    "Train, one call", best_batch, "", 1e9 * best_batch / steps);
        std::printf("  %-22s %9.4f %9.4f ms   %.3f ns for each edge\n",
                    Fmt("Energy, %zu calls", P).c_str(), best_energy,
                    1e3 * best_energy / static_cast<double>(P),
                    1e9 * best_energy / (static_cast<double>(P) * edges));
        std::printf("  %-22s %9.3f %9.4f ms   %.3f ns for each tap; %.4f ms for each sweep\n",
                    Fmt("Latch, %zu calls", stats.latches).c_str(), best_latch,
                    1e3 * best_latch / static_cast<double>(stats.latches),
                    1e9 * best_latch / (static_cast<double>(stats.sweeps) * 2.0 * edges),
                    1e3 * best_latch / static_cast<double>(stats.sweeps));
        std::printf("  %-22s %9.3f %12s   %.3f ns for each tap; %.4f ms for each sweep\n",
                    Fmt("Latch, %zu to a call", kLatchBatch).c_str(), best_many, "",
                    1e9 * best_many / (static_cast<double>(many_sweeps) * 2.0 * edges),
                    1e3 * best_many / static_cast<double>(many_sweeps));
        std::printf("\n  An edge is one tied pair of vertices; this cube has %.0f. A tap is one\n"
                    "  neighbor read in a sweep, two for each edge. The %zu latches took %zu\n"
                    "  sweeps, and %zu of them came to rest within the sweep budget.\n",
                    edges, stats.latches, stats.sweeps, stats.at_rest);

        std::printf("\nWhat the runs produced. Two builds print equal hashes exactly when their\n"
                    "weights and latches are equal bit for bit.\n\n");
        std::printf("  weights after the Train calls   %016llx\n", static_cast<unsigned long long>(weight_hash));
        std::printf("  weights after the one call      %016llx   %s\n", static_cast<unsigned long long>(batch_hash),
                    batch_hash == weight_hash ? "the same" : "DIFFERENT");
        std::printf("  every latch                     %016llx\n", static_cast<unsigned long long>(stats.hash));
        std::printf("  every latch, %2zu to a call       %016llx   %s\n", kLatchBatch,
                    static_cast<unsigned long long>(many_hash),
                    many_hash == stats.hash && many_sweeps == stats.sweeps ? "the same" : "DIFFERENT");
        std::printf("  energy of the patterns, summed  %.6f\n", energy_sum);
        std::printf("  the %d runs agreed               %s\n", kTimeRepeats, agreed ? "yes" : "NO");

        std::printf("\nScores of the trained network. A cosine of 1 means two patterns match.\n\n");
        std::printf("  stored        cosine %.6f   RMS error %.6f\n", row.stored_cos, row.stored_rms);
        std::printf("  repair        before %.6f   after %.6f   right pattern %.1f%%\n",
                    row.in_cos, row.out_cos, row.id);
        std::printf("  never stored  itself %.6f   closest stored pattern %.6f\n", row.novel_self, row.novel_max);
        return 0;
    }

    if (mode == "tune" || mode == "scale") {
        const bool tune = mode == "tune";
        const size_t degree = Degree(dim, d);
        const float g0 = RuleGain(degree), i0 = RuleInputGain(degree);
        Banner(tune ? "settings around the rule" : "a wide range of gain and input gain",
               dim, P, real, path, d, degree);
        std::printf("  training    %d passes over the patterns\n", kPasses);
        std::printf("  the rule    gain %.4f, input gain %.1f, eta %.4f\n\n", g0, i0, eta0);
        if (tune)
            std::printf("Question: is the rule the best setting, or does a nearby one do better?\n"
                        "Gain and input gain are tried at half, one, and two times the rule's; eta\n"
                        "at half the rule's and at the rule's.\n\n");
        else
            std::printf("Question: over a wide range of gain and input gain, where does the memory\n"
                        "work at all? Eta stays at %.4f.\n\n", eta0);
        ExplainScores();
        std::printf("  gain x degree  how hard the memory pulls on a vertex\n"
                    "  gain x input   how much of what is shown passes through\n\n");

        // eta, gain, and input gain of each row.
        struct Setting { float eta, gain, ig; };
        std::vector<Setting> settings;
        std::vector<Cell> cells;
        size_t rule = SIZE_MAX;
        if (tune) {
            for (float eta : {0.0015f, eta0})
                for (float gf : {0.5f, 1.f, 2.f})
                    for (float igf : {0.5f, 1.f, 2.f}) {
                        if (eta == eta0 && gf == 1.f && igf == 1.f) rule = settings.size();
                        settings.push_back({eta, g0 * gf, i0 * igf});
                    }
        } else {
            for (float gain : {1.5f, 0.5f, 0.15f, 0.05f, 0.015f, 0.005f})
                for (float ig : {1.f, 5.f, 20.f, 100.f})
                    settings.push_back({eta0, gain, ig});
        }
        for (const Setting& s : settings) {
            const double pull = static_cast<double>(s.gain) * static_cast<double>(degree);
            const double pass = static_cast<double>(s.gain) * static_cast<double>(s.ig);
            // A blank line wherever eta or gain changes.
            const size_t group = cells.empty() ? 0
                : cells.back().group + (s.eta != settings[cells.size() - 1].eta
                                        || s.gain != settings[cells.size() - 1].gain);
            cells.push_back({Fmt("%7.4f %7.4f %7.1f %8.2f %8.3f ", s.eta, s.gain, s.ig, pull, pass),
                             [=, &ps] { return Run(dim, d, s.ig, s.gain, s.eta, ps); }, group});
        }

        const std::vector<Row> rows = RunCells(cells);
        const size_t best = HighestRepair(rows);
        std::vector<std::string> marks(rows.size());
        if (rule != SIZE_MAX) marks[rule] = "  <- the rule";
        marks[best] += marks[best].empty() ? "  <- highest repair" : ", highest repair";
        PrintHeadings(Fmt("%7s %7s %7s %8s %8s ", "", "", "input", "gain x", "gain x"),
                      Fmt("%7s %7s %7s %8s %8s ", "eta", "gain", "gain", "degree", "input"));
        PrintRows(cells, rows, marks);

        std::printf("\nReading\n");
        if (rule != SIZE_MAX) {
            std::printf("  The rule's row: stored cosine %.3f, repair %.3f -> %.3f.\n",
                        rows[rule].stored_cos, rows[rule].in_cos, rows[rule].out_cos);
            if (best == rule) {
                std::printf("  No other row in this grid repairs better.\n");
                return 0;
            }
        }
        std::printf("  The highest repair in this grid is %.3f -> %.3f, with stored cosine %.3f,\n"
                    "  at eta %.4f, gain %.4f, input gain %.1f.\n",
                    rows[best].in_cos, rows[best].out_cos, rows[best].stored_cos,
                    settings[best].eta, settings[best].gain, settings[best].ig);
        return 0;
    }

    // table
    Banner("the rule at every distance", dim, P, real, path, 0, 0);
    std::printf("  training    %d passes over the patterns\n", kPasses);
    std::printf("  settings    the rule: gain 7.56 / degree, input gain degree / 12.6, eta %.4f\n\n", eta0);
    std::printf("Question: how do the scores change with the distance, which sets how many\n"
                "vertices each vertex is tied to (the degree), and with how many patterns\n"
                "are stored?\n\n");
    ExplainScores();

    // The distance and pattern count of each row.
    struct Point { size_t d, p; };
    std::vector<Point> points;
    std::vector<Cell> cells;
    for (size_t dd = 1; dd <= dmid; ++dd) {
        const size_t degree = Degree(dim, dd);
        for (size_t p : {size_t{1}, size_t{2}, size_t{5}, size_t{10}, size_t{20}, size_t{50}, size_t{100}, size_t{200}}) {
            if (p > ps.size()) break;
            points.push_back({dd, p});
            cells.push_back({Fmt("%8zu %6zu %8zu ", dd, degree, p), [=, &ps] {
                std::vector<Pat> sub(ps.begin(), ps.begin() + p);
                return Run(dim, dd, RuleInputGain(degree), RuleGain(degree), eta0, sub);
            }, dd});
        }
    }

    const std::vector<Row> rows = RunCells(cells);
    PrintHeadings(Fmt("%8s %6s %8s ", "", "", ""), Fmt("%8s %6s %8s ", "distance", "degree", "patterns"));
    PrintRows(cells, rows);

    // The rows with the most patterns stored, one at each distance.
    const size_t most = points.back().p;
    size_t high = SIZE_MAX, low = SIZE_MAX, first = SIZE_MAX;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (points[i].p != most) continue;
        if (high == SIZE_MAX || rows[i].out_cos > rows[high].out_cos) high = i;
        if (low == SIZE_MAX || rows[i].out_cos < rows[low].out_cos) low = i;
    }
    for (size_t i = 0; i < rows.size(); ++i)
        if (points[i].d == points[high].d) { first = i; break; }
    std::printf("\nReading\n");
    std::printf("  With %zu patterns stored, repair is highest at distance %zu (%.3f -> %.3f)\n"
                "  and lowest at distance %zu (%.3f -> %.3f).\n", most,
                points[high].d, rows[high].in_cos, rows[high].out_cos,
                points[low].d, rows[low].in_cos, rows[low].out_cos);
    if (first != high)
        std::printf("  At distance %zu the stored cosine is %.3f with %zu pattern%s stored and %.3f\n"
                    "  with %zu.\n", points[high].d, rows[first].stored_cos, points[first].p,
                    points[first].p == 1 ? "" : "s", rows[high].stored_cos, most);
    return 0;
}
