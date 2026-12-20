// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak
//
// Stores the bundled exemplars, then shows what the memory does with three
// kinds of exposure: an exemplar it stored, a damaged copy of one, and a
// damaged pattern it never saw. Each figure it prints is a cosine between
// two patterns, averaged over one case per exemplar, with a line saying how
// to read it.
// Usage: hopfield_example [exemplars.bin]. The file is patterns of 1024
// float32 values; the first 200 are used, or all of them if it holds fewer
// (the bundled file holds 50). When the file cannot be opened, 50 exemplars
// are synthesized uniform in [-1, 1] from a fixed seed so the example runs
// from a clean clone.

#include "Hopfield.h"
#include "Rng.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// The dim 10 operating point measured in examples/recall_benchmark.cpp; the
// reasoning is in docs/hopfield.md, "Operating points". The cube has 1024
// vertices, one for each value of an exemplar.
constexpr HopfieldConfig kConfig{
    .dim = 10,
    .gain = 0.03f,
    .sweep_budget = 10,
    .rest_tolerance = 0.01f,
    .eta = 0.003f,
    .input_gain = 20.f,
    .seed = 0,
    .distance = 5,
};

// Values in one exemplar: one for each vertex of the cube.
constexpr size_t kValues = size_t{1} << kConfig.dim;
constexpr size_t kMaxExemplars = 200;
constexpr size_t kSynthesized = 50;
constexpr size_t kPasses = 50;
// The share of a pattern's values that Damaged replaces with noise.
constexpr double kDamage = 0.25;
// HOPFIELD_DATA_DIR is the repository's data/ directory, set by CMake.
constexpr char kDefaultPath[] = HOPFIELD_DATA_DIR "/exemplars.bin";

// Returns the exemplars, one after another, and through @p source where
// they came from. Their number is the returned size divided by kValues.
std::vector<float> LoadExemplars(const char* path, std::string& source)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        std::vector<float> synth(kSynthesized * kValues);
        std::mt19937_64 rng(1234);
        for (auto& x : synth) x = static_cast<float>(RngUniform11(rng));
        source = std::string("made from seed 1234; could not open ") + path;
        return synth;
    }
    source = path;

    const std::streamoff pattern_bytes = static_cast<std::streamoff>(kValues * sizeof(float));
    in.seekg(0, std::ios::end);
    const std::streamoff bytes = in.tellg();
    in.seekg(0, std::ios::beg);
    if (bytes <= 0 || bytes % pattern_bytes != 0)
        throw std::runtime_error("exemplar file is not a whole number of patterns of "
                                 + std::to_string(kValues) + " floats");

    const size_t count = std::min(kMaxExemplars, static_cast<size_t>(bytes / pattern_bytes));
    std::vector<float> exemplars(count * kValues);
    const std::streamsize wanted = static_cast<std::streamsize>(count * kValues * sizeof(float));
    in.read(reinterpret_cast<char*>(exemplars.data()), wanted);
    if (in.gcount() != wanted)
        throw std::runtime_error("exemplar file could not be read");
    return exemplars;
}

// 1 when the two patterns match up to scale, 0 when they have nothing in
// common. Both have kValues values.
double Cosine(std::span<const float> a, std::span<const float> b)
{
    double ab = 0, aa = 0, bb = 0;
    for (size_t v = 0; v < a.size(); ++v)
    {
        const double x = a[v], y = b[v];
        ab += x * y; aa += x * x; bb += y * y;
    }
    return (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : 0.0;
}

// A copy of @p pattern with about a quarter of its values replaced by noise.
std::vector<float> Damaged(std::span<const float> pattern, std::mt19937_64& rng)
{
    std::vector<float> copy(pattern.begin(), pattern.end());
    for (auto& x : copy)
    {
        if (RngUniform01(rng) < kDamage)
            x = static_cast<float>(RngUniform11(rng));
    }
    return copy;
}

int main(int argc, char** argv)
try
{
    const char* path = argc > 1 ? argv[1] : kDefaultPath;
    std::string source;
    const std::vector<float> exemplars = LoadExemplars(path, source);
    const size_t count = exemplars.size() / kValues;
    const double cases = static_cast<double>(count);
    const auto exemplar = [&](size_t i) {
        return std::span<const float>(exemplars.data() + i * kValues, kValues);
    };
    // The largest cosine between @p cube and any exemplar, and through
    // @p which the exemplar that gives it.
    const auto closest = [&](std::span<const float> cube, size_t& which) {
        double best = -2.0;
        for (size_t i = 0; i < count; ++i)
        {
            const double c = Cosine(cube, exemplar(i));
            if (c > best) { best = c; which = i; }
        }
        return best;
    };

    Hopfield net(kConfig);
    // One call runs every pass over every exemplar.
    net.Train(exemplars, count, kPasses);

    std::printf("Hopfield's 1984 associative memory on a hypercube\n\n");
    std::printf("  cube        %zu vertices, each tied to %zu others\n", net.N(), net.Degree());
    std::printf("  exemplars   %zu, of %zu values each, one value for each vertex\n", count, kValues);
    std::printf("  source      %s\n", source.c_str());
    std::printf("  training    %zu passes over the %zu exemplars, in one call\n\n", kPasses, count);

    std::printf("Each figure is a cosine between two patterns, averaged over %zu cases:\n", count);
    std::printf("1.000 means they match, 0.000 means they have nothing in common.\n\n");

    // Recall: each exemplar, shown to the memory as it was stored.
    double recall = 0.0;
    size_t sweeps = 0;
    for (size_t i = 0; i < count; ++i)
    {
        const std::span<const float> latch = net.Latch(exemplar(i));
        recall += Cosine(latch, exemplar(i));
        sweeps += net.SweepCount();
    }
    std::printf("Recall: show the memory an exemplar it stored and let it settle.\n");
    std::printf("    settled cube against the exemplar            %7.3f\n", recall / cases);
    std::printf("  Near 1 means the exemplar came back as itself. A settle took %.1f sweeps\n",
                static_cast<double>(sweeps) / cases);
    std::printf("  on average.\n\n");

    // Repair: each exemplar with a quarter of its values replaced by noise.
    std::mt19937_64 rng(7);
    double damaged_in = 0.0, damaged_out = 0.0, energy_in = 0.0, energy_out = 0.0;
    size_t right = 0;
    for (size_t i = 0; i < count; ++i)
    {
        const std::vector<float> damaged = Damaged(exemplar(i), rng);
        damaged_in += Cosine(damaged, exemplar(i));
        energy_in += net.Energy(damaged);
        const std::span<const float> latch = net.Latch(damaged);
        damaged_out += Cosine(latch, exemplar(i));
        energy_out += net.Energy(latch, damaged);
        size_t which = count;
        closest(latch, which);
        right += which == i;
    }
    std::printf("Repair: replace a quarter of an exemplar's values with noise, then settle.\n");
    std::printf("    damaged copy against the exemplar            %7.3f\n", damaged_in / cases);
    std::printf("    settled cube against the exemplar            %7.3f\n", damaged_out / cases);
    std::printf("    change                                       %+7.3f\n",
                (damaged_out - damaged_in) / cases);
    std::printf("  The rise is what the memory put back. The settled cube was closest to\n");
    std::printf("  the right exemplar %zu times out of %zu.\n\n", right, count);

    // Stranger: the same damage to a pattern the memory never saw.
    double stranger_in = 0.0, stranger_out = 0.0, stranger_near = 0.0;
    for (size_t i = 0; i < count; ++i)
    {
        std::vector<float> stranger(kValues);
        for (auto& x : stranger) x = static_cast<float>(RngUniform11(rng));
        const std::vector<float> damaged = Damaged(stranger, rng);
        stranger_in += Cosine(damaged, stranger);
        const std::span<const float> latch = net.Latch(damaged);
        stranger_out += Cosine(latch, stranger);
        size_t which = count;
        stranger_near += closest(latch, which);
    }
    std::printf("Stranger: do the same to a random pattern that was never stored.\n");
    std::printf("    damaged copy against the stranger            %7.3f\n", stranger_in / cases);
    std::printf("    settled cube against the stranger            %7.3f\n", stranger_out / cases);
    std::printf("    change                                       %+7.3f\n",
                (stranger_out - stranger_in) / cases);
    std::printf("    settled cube against its closest exemplar    %7.3f\n", stranger_near / cases);
    std::printf("  The memory can only put back what it stored, so expect no rise here.\n");
    std::printf("  A last line near 0 means the stranger was not pulled onto an exemplar.\n\n");

    std::printf("Energy: Hopfield's energy of the damaged exemplars, averaged.\n");
    std::printf("    before settling                            %9.1f\n", energy_in / cases);
    std::printf("    after settling                             %9.1f\n", energy_out / cases);
    std::printf("  Each rewrite of a vertex lowers the energy or leaves it alone, so a\n");
    std::printf("  settle only goes down, and it stops where it can go no lower.\n");
    return 0;
}
catch (const std::exception& e)
{
    // A file that is not whole patterns, or a network too large for memory.
    std::fprintf(stderr, "hopfield_example: %s\n", e.what());
    return 1;
}
