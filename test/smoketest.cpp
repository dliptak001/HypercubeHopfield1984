// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak
//
// Smoke test of the Hopfield public API: construction and argument checks,
// exposure rules and tiling, latch and train contracts, determinism, value
// semantics, the Weights / LoadWeights round-trip, and energy descent at
// every distance of dim 6 and dim 10. Registered with CTest.

#include "Hopfield.h"
#include "Rng.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

static int checks = 0, failures = 0;
// Every check prints one line, pass or fail, so the run is its own report.
#define CHECK(cond, ...) do { const bool ok_ = (cond); ++checks; if (!ok_) ++failures; \
    std::printf(ok_ ? "  pass  " : "  FAIL  "); std::printf(__VA_ARGS__); std::printf("\n"); } while (0)

template <typename F>
static bool Throws(F&& f)
{
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

// State errors, not argument errors: a binding maps these to RuntimeError.
// invalid_argument derives from logic_error, so it is excluded first.
template <typename F>
static bool ThrowsLogic(F&& f)
{
    try { f(); }
    catch (const std::invalid_argument&) { return false; }
    catch (const std::logic_error&) { return true; }
    catch (...) { return false; }
    return false;
}

static HopfieldConfig Base(size_t dim = 6, size_t distance = 1)
{
    return {.dim = dim, .gain = 0.1f, .sweep_budget = 20, .rest_tolerance = 0.001f,
            .eta = 0.01f, .input_gain = 5.f, .seed = 3, .init_scale = 0.f, .distance = distance};
}

static size_t Choose(size_t n, size_t k)
{
    size_t r = 1;
    for (size_t i = 1; i <= k; ++i) r = r * (n - k + i) / i;
    return r;
}

// The settle written the plain way from the public surface: one vertex at a
// time, even popcount then odd, each field summed in double. @p sweeps is the
// number of sweeps to run.
static std::vector<float> ReferenceLatch(const Hopfield& h, std::span<const float> e, size_t sweeps)
{
    const HopfieldConfig c = h.Config();
    const size_t n = h.N(), degree = h.Degree();
    std::vector<uint32_t> masks;   // every index with `distance` bits set, ascending
    for (uint32_t m = 0; m < n; ++m)
        if (static_cast<size_t>(std::popcount(m)) == c.distance) masks.push_back(m);
    const std::vector<float>& w = h.Weights();
    std::vector<float> s(e.begin(), e.end());
    const std::vector<float> input = s;
    for (size_t sweep = 0; sweep < sweeps; ++sweep) {
        for (unsigned half = 0; half < 2; ++half) {
            for (uint32_t v = 0; v < n; ++v) {
                if ((std::popcount(v) & 1u) != half) continue;
                double field = static_cast<double>(c.input_gain) * input[v];
                for (size_t k = 0; k < degree; ++k)
                    field += static_cast<double>(s[v ^ masks[k]]) * w[v * degree + k];
                s[v] = static_cast<float>(std::tanh(static_cast<double>(c.gain) * field));
            }
        }
    }
    return s;
}

static std::vector<float> RandomPattern(size_t n, std::mt19937_64& rng)
{
    std::vector<float> p(n);
    for (auto& x : p) x = static_cast<float>(RngUniform11(rng));
    return p;
}

int main()
{
    const auto started = std::chrono::steady_clock::now();
    std::mt19937_64 rng(11);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // ---- construction and config validation ----
    {
        CHECK(!Throws([] { Hopfield h(Base()); }), "base config should construct");
        auto bad = [](auto mutate) { HopfieldConfig c = Base(); mutate(c); return Throws([&] { Hopfield h(c); }); };
        CHECK(bad([](auto& c) { c.dim = 0; }), "dim 0 should throw");
        CHECK(bad([](auto& c) { c.dim = 32; }), "dim 32 should throw");
        CHECK(bad([](auto& c) { c.gain = 0.f; }), "gain 0 should throw");
        CHECK(bad([&](auto& c) { c.gain = inf; }), "infinite gain should throw");
        CHECK(bad([](auto& c) { c.sweep_budget = 0; }), "sweep_budget 0 should throw");
        CHECK(bad([](auto& c) { c.sweep_budget = 21; }), "sweep_budget above 20 should throw");
        CHECK(!bad([](auto& c) { c.sweep_budget = 1; }), "sweep_budget 1 is allowed");
        CHECK(bad([](auto& c) { c.rest_tolerance = -1.f; }), "negative rest_tolerance should throw");
        CHECK(bad([](auto& c) { c.rest_tolerance = 0.f; }), "rest_tolerance 0 should throw");
        CHECK(bad([](auto& c) { c.rest_tolerance = 0.0005f; }), "rest_tolerance below 0.001 should throw");
        CHECK(!bad([](auto& c) { c.rest_tolerance = 0.001f; }), "rest_tolerance 0.001 is allowed");
        CHECK(bad([&](auto& c) { c.rest_tolerance = nan; }), "NaN rest_tolerance should throw");
        CHECK(bad([](auto& c) { c.eta = 0.f; }), "eta 0 should throw");
        CHECK(bad([](auto& c) { c.input_gain = -0.5f; }), "negative input_gain should throw");
        CHECK(!bad([](auto& c) { c.input_gain = 0.f; }), "input_gain 0 is allowed");
        CHECK(!bad([](auto& c) { c.input_gain = -1.f; }), "input_gain -1 means 0.6 / gain and is allowed");
        CHECK(bad([](auto& c) { c.init_scale = 1.5f; }), "init_scale above 1 should throw");
        CHECK(bad([](auto& c) { c.init_scale = -0.1f; }), "negative init_scale should throw");
        CHECK(bad([](auto& c) { c.distance = 4; }), "distance above dim/2 should throw");
        CHECK(!bad([](auto& c) { c.dim = 1; c.distance = 1; }), "dim 1 distance 1 should construct");

        // The three fields with no default set, and nothing else.
        for (size_t dim : {size_t{1}, size_t{6}, size_t{7}}) {
            const Hopfield d(HopfieldConfig{.dim = dim, .gain = 0.1f, .eta = 0.01f});
            const size_t half = std::max<size_t>(1, dim / 2);
            CHECK(d.Distance() == half && d.Config().distance == half && d.Degree() == Choose(dim, half),
                  "dim %zu: distance left unset should be max(1, dim / 2), got %zu", dim, d.Distance());
            CHECK(d.Config().sweep_budget == 10 && d.Config().rest_tolerance == 0.01f,
                  "dim %zu: the defaults should be a sweep budget of 10 and a rest tolerance of 0.01", dim);
            CHECK(std::fabs(d.Config().input_gain - 6.f) < 1e-5f,
                  "dim %zu: input_gain left unset should be 0.6 / gain, got %g", dim, (double)d.Config().input_gain);
        }

        Hopfield h(Base(6, 2));
        CHECK(h.Dim() == 6 && h.N() == 64 && h.Distance() == 2 && h.Degree() == 15,
              "accessors: dim %zu N %zu distance %zu degree %zu", h.Dim(), h.N(), h.Distance(), h.Degree());
        CHECK(h.Weights().size() == 64 * 15, "weights size %zu", h.Weights().size());
        for (float w : h.Weights()) if (w != 0.f) { CHECK(false, "init_scale 0 should give all-zero weights"); break; }
        CHECK(!h.Latched(), "Latched should be false before the first Latch");
        CHECK(ThrowsLogic([&] { (void)h.Cube(); }), "Cube before Latch should throw logic_error");
        CHECK(ThrowsLogic([&] { (void)h.SweepCount(); }), "SweepCount before Latch should throw logic_error");
        CHECK(ThrowsLogic([&] { (void)h.AtRest(); }), "AtRest before Latch should throw logic_error");
        CHECK(h.Config() == Base(6, 2), "Config should compare equal to the config it was built from");
        { HopfieldConfig other = Base(6, 2); other.gain = 0.2f;
          CHECK(!(h.Config() == other), "Config should compare unequal after a field changes"); }
    }

    // ---- init_scale: seed reproducibility, values in range, symmetric ----
    {
        HopfieldConfig c = Base(6, 3); c.init_scale = 0.5f; c.seed = 42;
        Hopfield a(c), b(c);
        CHECK(a.Weights() == b.Weights(), "same seed should give same initial weights");
        c.seed = 43;
        Hopfield d(c);
        CHECK(a.Weights() != d.Weights(), "different seed should give different initial weights");
        bool in_range = true;
        for (float w : a.Weights()) if (std::fabs(w) > 0.5f) in_range = false;
        CHECK(in_range, "init_scale 0.5 should keep |w| <= 0.5");
        CHECK(!Throws([&] { Hopfield e(c); e.LoadWeights(a.Weights()); }), "initial weights should be symmetric");
    }

    // ---- exposure rules ----
    {
        Hopfield h(Base());
        std::vector<float> ok(64, 0.25f);
        CHECK(!Throws([&] { h.Latch(ok); }), "length-N exposure should be accepted");
        CHECK(!Throws([&] { h.Latch(std::span<const float>(ok).first(1)); }), "length-1 exposure should be accepted");
        CHECK(!Throws([&] { h.Latch(std::span<const float>(ok).first(8)); }), "length-8 exposure should be accepted");
        CHECK(Throws([&] { h.Latch(std::span<const float>(ok).first(0)); }), "empty exposure should throw");
        CHECK(Throws([&] { h.Latch(std::span<const float>(ok).first(3)); }), "length-3 exposure should throw");
        std::vector<float> big(128, 0.f);
        CHECK(Throws([&] { h.Latch(big); }), "exposure longer than N should throw");
        std::vector<float> nf = ok; nf[5] = inf;
        CHECK(Throws([&] { h.Latch(nf); }), "non-finite exposure should throw");
        CHECK(Throws([&] { h.Train(nf); }), "non-finite exposure should throw in Train");
        std::vector<float> wide = ok; wide[0] = 2.f;
        CHECK(!Throws([&] { h.Latch(wide); }), "exposure outside [-1, 1] is allowed in Latch");
        CHECK(Throws([&] { (void)h.Energy(wide); }), "state outside [-1, 1] should throw in Energy");
        CHECK(!Throws([&] { (void)h.Energy(ok, wide); }), "input outside [-1, 1] is allowed in Energy");
    }

    // ---- tiling: a 2^k exposure repeats onto every copy ----
    {
        HopfieldConfig c = Base(); c.input_gain = 10.f; c.gain = 0.1f;
        Hopfield h(c);
        std::vector<float> e = {0.5f, -0.5f, 0.25f, -0.25f};
        auto cube = h.Latch(e);
        CHECK(cube.size() == 64, "latch length %zu", cube.size());
        bool tiled = true;
        for (size_t v = 0; v < 64; ++v)
            if (std::fabs(cube[v] - cube[v & 3]) > 1e-6f) tiled = false;
        CHECK(tiled, "settled cube should be periodic with the exposure length");
        std::vector<float> full(64);
        for (size_t v = 0; v < 64; ++v) full[v] = e[v & 3];
        CHECK(h.Energy(e) == h.Energy(full), "short exposure and its tiling should have the same energy");
        CHECK(h.Energy(e) == h.Energy(full, e) && h.Energy(e) == h.Energy(e, full),
              "state and input may have different lengths and tile the same way");
    }

    // ---- latch and train contracts ----
    {
        HopfieldConfig c = Base(6, 3);
        Hopfield h(c);
        auto e = RandomPattern(64, rng);
        for (int i = 0; i < 20; ++i) h.Train(e);
        const auto w_before = h.Weights();
        CHECK(!h.Latched() && ThrowsLogic([&] { (void)h.Cube(); }), "Train should not latch");
        h.Latch(e);
        CHECK(h.Latched(), "Latched should be true after Latch");
        CHECK(h.Weights() == w_before, "Latch should not change weights");
        CHECK(h.SweepCount() >= 1 && h.SweepCount() <= 20, "sweep count %zu", h.SweepCount());
        CHECK(h.AtRest(), "a settle with a 20-sweep budget should come to rest here (count %zu)", h.SweepCount());
        const std::vector<float> cube_before(h.Cube().begin(), h.Cube().end());
        h.Train(e);
        CHECK(std::vector<float>(h.Cube().begin(), h.Cube().end()) == cube_before, "Train should not change the cube");
        bool in_range = true;
        // Closed: a float tanh is exactly 1 once its argument passes about 9.
        for (float x : h.Cube()) if (std::fabs(x) > 1.f) in_range = false;
        CHECK(in_range, "settled states should lie in [-1, 1]");

        HopfieldConfig c1 = c; c1.sweep_budget = 1;
        Hopfield h1(c1);
        h1.LoadWeights(h.Weights());
        h1.Latch(RandomPattern(64, rng));
        CHECK(h1.SweepCount() == 1 && !h1.AtRest(), "budget 1 on a moving cube: count %zu at rest %d", h1.SweepCount(), (int)h1.AtRest());

        const double e0 = h.Energy(e), e1 = h.Energy(h.Cube(), e);
        CHECK(e1 <= e0 + 1e-9, "settle should not raise energy: %.6f -> %.6f", e0, e1);

        HopfieldConfig c2 = c; c2.eta = 0.5f;
        Hopfield h2(c2);
        for (int i = 0; i < 50; ++i) h2.Train(e);
        bool clamped = true;
        for (float w : h2.Weights()) if (w < -1.f || w > 1.f) clamped = false;
        CHECK(clamped, "weights should stay in [-1, 1] after heavy training");

        auto again = h.Latch(h.Cube());
        CHECK(again.size() == 64, "latching a view of the own cube is safe");
    }

    // ---- many exposures in one Train call: the same bits as the loop ----
    for (size_t d : {size_t{1}, size_t{2}, size_t{3}}) {
        // eta 0.2 drives weights onto the clamp; the random start makes every
        // weight begin somewhere different.
        HopfieldConfig c = Base(6, d); c.eta = 0.2f; c.init_scale = 0.5f; c.seed = 7;
        const size_t count = 5, passes = 7;
        for (size_t len : {size_t{64}, size_t{8}, size_t{1}}) {
            std::vector<float> all;
            for (size_t p = 0; p < count; ++p) {
                auto e = RandomPattern(len, rng);
                all.insert(all.end(), e.begin(), e.end());
            }
            Hopfield looped(c), batched(c);
            for (size_t pass = 0; pass < passes; ++pass)
                for (size_t p = 0; p < count; ++p)
                    looped.Train(std::span<const float>(all).subspan(p * len, len));
            batched.Train(all, count, passes);
            CHECK(batched.Weights() == looped.Weights(),
                  "d %zu length %zu: one call should give the loop's weights exactly", d, len);
            bool clamped = false;
            for (float w : batched.Weights()) if (w == 1.f || w == -1.f) clamped = true;
            CHECK(clamped || len != 64, "d %zu length %zu: the test should reach the clamp", d, len);
            CHECK(!batched.Latched(), "d %zu length %zu: the many-exposure Train should not latch", d, len);
        }

        Hopfield h(c);
        std::vector<float> ok(3 * 64, 0.25f);
        const auto w0 = h.Weights();
        CHECK(Throws([&] { h.Train(ok, 0, 1); }), "d %zu count 0 should throw", d);
        CHECK(Throws([&] { h.Train(ok, 3, 0); }), "d %zu passes 0 should throw", d);
        CHECK(Throws([&] { h.Train(ok, 5, 1); }), "d %zu length not a multiple of count should throw", d);
        CHECK(Throws([&] { h.Train(ok, 1, 1); }), "d %zu exposure longer than N should throw", d);
        CHECK(Throws([&] { h.Train(std::span<const float>(ok).first(3 * 24), 3, 1); }),
              "d %zu exposure length 24 should throw", d);
        CHECK(Throws([&] { h.Train(std::span<const float>(ok).first(0), 3, 1); }),
              "d %zu empty exposures should throw", d);
        std::vector<float> nf = ok; nf[2 * 64 + 5] = nan;
        CHECK(Throws([&] { h.Train(nf, 3, 1); }), "d %zu non-finite value in the last exposure should throw", d);
        CHECK(h.Weights() == w0, "d %zu rejected calls should leave the weights unchanged", d);
    }

    // ---- many exposures in one Latch call: the same bits as the loop ----
    // Counts on both sides of the dozen that settle side by side and of the
    // sixteen in a group. A budget of 2 leaves settles unfinished.
    {
        std::mt19937_64 lrng(23);   // its own, so the checks below see the patterns they always did
        size_t rested = 0, unrested = 0;
        size_t uneven = 0;   // groups of 16 whose settles took different numbers of sweeps
        for (size_t dim : {size_t{3}, size_t{6}}) {
            for (size_t d = 1; d <= dim / 2; ++d) {
                for (size_t budget : {size_t{2}, size_t{20}}) {
                    HopfieldConfig c = Base(dim, d);
                    c.sweep_budget = budget; c.init_scale = 0.3f; c.seed = 10 * dim + d;
                    Hopfield looped(c), batched(c);
                    const size_t n = looped.N();
                    for (int i = 0; i < 3; ++i) {
                        const auto e = RandomPattern(n, lrng);
                        looped.Train(e); batched.Train(e);
                    }
                    for (size_t len : {n, size_t{4}}) {
                        size_t bad = 0;   // the first count that differed
                        for (size_t count : {size_t{1}, size_t{11}, size_t{12}, size_t{16}, size_t{17}, size_t{29}, size_t{33}}) {
                            const auto all = RandomPattern(count * len, lrng);
                            std::vector<float> want(count * n), got(count * n);
                            std::vector<size_t> want_sweeps(count), got_sweeps(count);
                            std::vector<uint8_t> want_rest(count), got_rest(count);
                            for (size_t p = 0; p < count; ++p) {
                                const auto cube = looped.Latch(std::span<const float>(all).subspan(p * len, len));
                                std::copy(cube.begin(), cube.end(), want.begin() + static_cast<std::ptrdiff_t>(p * n));
                                want_sweeps[p] = looped.SweepCount();
                                want_rest[p] = looped.AtRest() ? 1 : 0;
                                ++(looped.AtRest() ? rested : unrested);
                            }
                            batched.Latch(all, count, got, got_sweeps, got_rest);
                            if (count >= 16 && *std::min_element(want_sweeps.begin(), want_sweeps.begin() + 16)
                                             != *std::max_element(want_sweeps.begin(), want_sweeps.begin() + 16))
                                ++uneven;
                            const bool same = got == want && got_sweeps == want_sweeps && got_rest == want_rest
                                && std::equal(batched.Cube().begin(), batched.Cube().end(), looped.Cube().begin())
                                && batched.SweepCount() == looped.SweepCount()
                                && batched.AtRest() == looped.AtRest();
                            if (!same && bad == 0) bad = count;
                        }
                        char note[40] = "";
                        if (bad != 0) std::snprintf(note, sizeof note, "; differed at count %zu", bad);
                        CHECK(bad == 0, "dim %zu d %zu budget %zu length %zu: one Latch call should give the loop's "
                              "cubes, sweeps, and rest flags exactly%s", dim, d, budget, len, note);
                    }
                }
            }
        }
        CHECK(rested > 0 && unrested > 0,
              "the test should cover settles that rest (%zu) and settles that run out of budget (%zu)", rested, unrested);
        CHECK(uneven > 0, "the test should cover groups whose settles stop at different sweeps (%zu groups)", uneven);

        Hopfield h(Base(6, 2));
        const size_t n = h.N();
        std::vector<float> ok(3 * n, 0.25f), out(3 * n, 9.f);
        std::vector<size_t> sw(3);
        std::vector<uint8_t> rest(3);
        CHECK(Throws([&] { h.Latch(ok, 0, out); }), "many-exposure Latch: count 0 should throw");
        CHECK(Throws([&] { h.Latch(ok, 5, out); }), "many-exposure Latch: length not a multiple of count should throw");
        CHECK(Throws([&] { h.Latch(ok, 1, std::span<float>(out).first(n)); }),
              "many-exposure Latch: exposure longer than N should throw");
        std::vector<float> nf = ok; nf[2 * n + 5] = nan;
        CHECK(Throws([&] { h.Latch(nf, 3, out); }), "many-exposure Latch: non-finite value should throw");
        CHECK(Throws([&] { h.Latch(ok, 3, std::span<float>(out).first(2 * n)); }),
              "many-exposure Latch: short cubes should throw");
        CHECK(Throws([&] { h.Latch(ok, 3, out, std::span<size_t>(sw).first(2)); }),
              "many-exposure Latch: sweeps of the wrong length should throw");
        CHECK(Throws([&] { h.Latch(ok, 3, out, sw, std::span<uint8_t>(rest).first(2)); }),
              "many-exposure Latch: at_rest of the wrong length should throw");
        CHECK(Throws([&] { h.Latch(ok, 3, ok); }), "many-exposure Latch: cubes over the exposures should throw");
        bool untouched = true;
        for (float x : out) if (x != 9.f) untouched = false;
        CHECK(untouched && !h.Latched(), "many-exposure Latch: rejected calls should write nothing and not latch");

        CHECK(!Throws([&] { h.Latch(ok, 3, out); }), "many-exposure Latch: sweeps and at_rest may be left out");
        CHECK(h.Latched(), "many-exposure Latch should latch");
        std::vector<float> two(2 * n);
        CHECK(Throws([&] { h.Latch(h.Cube(), 2, two); }),
              "many-exposure Latch: a view of the cube as two exposures should throw");
        CHECK(!Throws([&] { h.Latch(h.Cube(), 1, std::span<float>(two).first(n)); }),
              "many-exposure Latch: a view of the cube as one exposure is allowed");
    }

    // ---- the sweep against the plain reference, every distance of dim 1..8 ----
    // Covers the side-by-side path, the one-vertex path (dim below 3 and
    // distance 2), and odd and even distances.
    for (size_t dim = 1; dim <= 8; ++dim) {
        for (size_t d = 1; d <= std::max<size_t>(1, dim / 2); ++d) {
            HopfieldConfig c = Base(dim, d);
            c.gain = 0.5f; c.input_gain = 1.5f; c.sweep_budget = 3;
            c.init_scale = 0.7f; c.seed = 100 * dim + d;
            Hopfield h(c);
            const auto e = RandomPattern(h.N(), rng);
            const auto got = h.Latch(e);
            const auto want = ReferenceLatch(h, e, h.SweepCount());
            double worst = 0.0;
            for (size_t v = 0; v < h.N(); ++v)
                worst = std::max(worst, std::fabs(static_cast<double>(got[v]) - want[v]));
            CHECK(worst < 1e-4, "dim %zu d %zu: latch should match the plain sweep (worst %.2e)",
                  dim, d, worst);
        }
    }

    // ---- determinism and value semantics ----
    {
        HopfieldConfig c = Base(6, 2);
        Hopfield a(c), b(c);
        auto e = RandomPattern(64, rng);
        for (int i = 0; i < 10; ++i) { a.Train(e); b.Train(e); }
        a.Latch(e); b.Latch(e);
        CHECK(a.Weights() == b.Weights(), "same training should give same weights");
        CHECK(std::vector<float>(a.Cube().begin(), a.Cube().end()) == std::vector<float>(b.Cube().begin(), b.Cube().end()),
              "same settle should give same cube");

        Hopfield copy = a;
        CHECK(copy.Weights() == a.Weights() && copy.SweepCount() == a.SweepCount(), "copy should carry weights and latch");
        copy.Train(e);
        CHECK(copy.Weights() != a.Weights(), "copy should be independent");
        Hopfield moved = std::move(copy);
        CHECK(moved.Weights().size() == a.Weights().size(), "move should carry weights");
    }

    // ---- every distance: degree, and energy descent with the start held as input ----
    // Even distances are the cases where the in-place index-order sweep, not the
    // bipartite split, carries the descent argument.
    for (size_t dim : {size_t{6}, size_t{10}})
        for (size_t d = 1; d <= dim / 2; ++d) {
            HopfieldConfig c = Base(dim, d); c.init_scale = 1.f; c.seed = 189;
            const size_t N = size_t{1} << dim;
            CHECK(Hopfield(c).Degree() == Choose(dim, d), "dim %zu d %zu degree should be C(dim, d)", dim, d);
            auto start = RandomPattern(N, rng);
            double prev = 0; bool monotone = true;
            for (size_t budget = 1; budget <= 6; ++budget) {
                c.sweep_budget = budget;
                Hopfield h(c);
                h.Latch(start);
                const double e = h.Energy(h.Cube(), start);
                if (budget > 1 && e > prev + 1e-6) monotone = false;
                prev = e;
            }
            CHECK(monotone, "dim %zu d %zu energy should not rise across sweeps 1..6", dim, d);
        }

    // ---- Weights / LoadWeights round-trip ----
    for (size_t d : {size_t{1}, size_t{2}, size_t{3}}) {
        Hopfield trained(Base(6, d));
        auto e = RandomPattern(64, rng);
        for (int i = 0; i < 20; ++i) trained.Train(e);
        HopfieldConfig other = Base(6, d); other.gain = 0.5f; other.input_gain = 1.f;
        Hopfield loaded(other);
        loaded.LoadWeights(trained.Weights());
        CHECK(loaded.Weights() == trained.Weights(), "d %zu weights should round-trip exactly", d);
        CHECK(loaded.Config().gain == 0.5f, "LoadWeights should not touch config");

        Hopfield same(Base(6, d));
        same.LoadWeights(trained.Weights());
        trained.Latch(e); same.Latch(e);
        CHECK(std::vector<float>(trained.Cube().begin(), trained.Cube().end()) ==
              std::vector<float>(same.Cube().begin(), same.Cube().end()), "d %zu loaded memory should settle identically", d);

        const auto& w = trained.Weights();
        CHECK(Throws([&] { loaded.LoadWeights(std::span<const float>(w).first(w.size() - 1)); }), "d %zu short blob should throw", d);
        std::vector<float> longer = w; longer.push_back(0.f);
        CHECK(Throws([&] { loaded.LoadWeights(longer); }), "d %zu long blob should throw", d);
        std::vector<float> range = w; range[7] = 1.5f;
        CHECK(Throws([&] { loaded.LoadWeights(range); }), "d %zu out-of-range blob should throw", d);
        std::vector<float> nanb = w; nanb[7] = nan;
        CHECK(Throws([&] { loaded.LoadWeights(nanb); }), "d %zu NaN blob should throw", d);
        std::vector<float> asym = w; asym[0] = asym[0] == 0.f ? 0.5f : -asym[0];
        CHECK(Throws([&] { loaded.LoadWeights(asym); }), "d %zu asymmetric blob should throw", d);
        CHECK(loaded.Weights() == w, "d %zu rejected blob should leave weights unchanged", d);
        loaded.LoadWeights(loaded.Weights());
        CHECK(loaded.Weights() == w, "d %zu loading the own weights is a no-op", d);

        if (d < 3) {
            Hopfield wrong(Base(6, d + 1));
            CHECK(Throws([&] { wrong.LoadWeights(w); }), "d %zu blob into distance %zu should throw", d, d + 1);
        }

        const size_t sweeps = trained.SweepCount();
        trained.LoadWeights(std::vector<float>(w.size(), 0.f));
        CHECK(trained.SweepCount() == sweeps && trained.Cube().size() == 64, "d %zu LoadWeights should leave the latch record", d);
    }

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("smoketest: %d checks, %d failed, %.3f s\n", checks, failures, seconds);
    return failures != 0;
}
