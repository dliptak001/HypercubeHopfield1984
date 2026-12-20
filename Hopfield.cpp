// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#include "Hopfield.h"
#include "Rng.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

static_assert(sizeof(size_t) >= 8,
              "Hopfield requires a 64-bit build");

namespace {

/// Finite test on the exponent bits, so it still works under -ffast-math,
/// which may compile std::isfinite to a constant.
bool FiniteBits(float x)
{
    return (std::bit_cast<uint32_t>(x) & 0x7f800000u) != 0x7f800000u;
}

/// Integral from 0 to s of artanh(x), divided by gain.
/// At exactly ±1 this is the limit, ln(2) / gain.
double VertexTerm(float s, float gain)
{
    const double g = static_cast<double>(gain);
    const double x = static_cast<double>(s);
    if (x == 1.0 || x == -1.0)
        return std::log(2.0) / g;
    const double a = 1.0 + x;
    const double b = 1.0 - x;
    return 0.5 * (a * std::log(a) + b * std::log(b)) / g;
}

float Clamp11(float w)
{
    if (w > 1.f)
        return 1.f;
    if (w < -1.f)
        return -1.f;
    return w;
}

/// Weights the many-exposure Train carries through all its steps at a time.
/// Of 32, 64, 128, and 256, this was the fastest in the benchmark's time mode.
constexpr size_t kTrainBlock = 64;

/// Vertices the sweep sums side by side: the same-parity half of an aligned
/// block of twice this many indices.
constexpr size_t kSweepGroup = 4;

/// Exposures the many-exposure Latch settles side by side. Of 4, 8, 16, 32,
/// and 64, this was the fastest in a timing of 205 latches at dim 10 to 12.
constexpr size_t kLatchLanes = 16;

/// The fewest exposures worth settling side by side. A group costs about the
/// same whether it is full or not, so a small one is latched one by one.
constexpr size_t kLatchLanesMin = 12;

/// True when the two runs of floats share any element.
bool Overlap(std::span<const float> a, std::span<const float> b)
{
    const std::less<const float*> before;
    return !a.empty() && !b.empty()
        && before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}

// Under -ffast-math GCC and Clang may regroup a sum and fuse a multiply into
// an add. A settle keeps each vertex's sum in mask order, one multiply and
// one add per tap, so a latch does not depend on how the compiler chose to
// group it, and the many-exposure Latch gives the one-exposure Latch's bits.
// GCC takes the rule as an attribute on the function, Clang as a pragma at
// the start of its body.
//
// Two things in those functions are written the way they are because of
// that attribute, both seen with MinGW GCC 15.2. The tanh is std::tanh on a
// float, since std::tanhf did not return. The rest test is two comparisons,
// since std::fabs became a call instead of inline code.
#if defined(__clang__)
#define HOPFIELD_SUM_IN_ORDER
#define HOPFIELD_SUM_IN_ORDER_BODY _Pragma("clang fp reassociate(off) contract(off)")
#elif defined(__GNUC__)
#define HOPFIELD_SUM_IN_ORDER \
    __attribute__((optimize("no-associative-math", "fp-contract=off")))
#define HOPFIELD_SUM_IN_ORDER_BODY
#else
#define HOPFIELD_SUM_IN_ORDER
#define HOPFIELD_SUM_IN_ORDER_BODY
#endif

} // namespace

Hopfield::Hopfield(const HopfieldConfig& cfg)
    : cfg_(cfg)
{
    if (cfg_.dim < 1 || cfg_.dim > 31)
        throw std::invalid_argument("Hopfield dim must be in [1, 31]");
    if (!FiniteBits(cfg_.gain) || !(cfg_.gain > 0.f))
        throw std::invalid_argument("Hopfield gain must be finite and > 0");
    if (cfg_.sweep_budget < 1 || cfg_.sweep_budget > 20)
        throw std::invalid_argument("Hopfield sweep_budget must be in [1, 20]");
    if (!FiniteBits(cfg_.eta) || !(cfg_.eta > 0.f))
        throw std::invalid_argument("Hopfield eta must be finite and > 0");
    if (!FiniteBits(cfg_.rest_tolerance) || cfg_.rest_tolerance < 0.001f)
        throw std::invalid_argument("Hopfield rest_tolerance must be finite and >= 0.001");
    if (cfg_.distance == 0)   // unset: the distance with the most neighbors
        cfg_.distance = std::max<size_t>(1, cfg_.dim / 2);
    if (cfg_.distance > std::max<size_t>(1, cfg_.dim / 2))
        throw std::invalid_argument("Hopfield distance must be in [1, max(1, dim / 2)], or 0 for max(1, dim / 2)");
    if (!FiniteBits(cfg_.init_scale) || cfg_.init_scale < 0.f || cfg_.init_scale > 1.f)
        throw std::invalid_argument("Hopfield init_scale must be finite and in [0, 1]");
    if (cfg_.input_gain == -1.f)   // unset: gain * input_gain = 0.6
        cfg_.input_gain = 0.6f / cfg_.gain;
    if (!FiniteBits(cfg_.input_gain) || cfg_.input_gain < 0.f)
        throw std::invalid_argument("Hopfield input_gain must be finite and >= 0, or -1 for 0.6 / gain");

    n_ = size_t{1} << cfg_.dim;

    // Gosper's hack walks every dim-bit integer with `distance` bits set, ascending.
    // At distance 1 this is 1, 2, 4, ..., the axes in order.
    {
        uint64_t count = 1;   // C(dim, distance), exact in 64 bits for dim <= 31
        for (uint64_t i = 1; i <= cfg_.distance; ++i)
            count = count * (cfg_.dim - cfg_.distance + i) / i;
        masks_.reserve(count);
        top_.reserve(count);
        const uint64_t limit = uint64_t{1} << cfg_.dim;
        uint64_t m = (uint64_t{1} << cfg_.distance) - 1;
        while (m < limit)
        {
            masks_.push_back(static_cast<uint32_t>(m));
            top_.push_back(uint32_t{1} << (std::bit_width(m) - 1));
            const uint64_t c = m & (~m + 1);
            const uint64_t r = m + c;
            m = (((r ^ m) >> 2) / c) | r;
        }
    }

    const size_t degree = masks_.size();
    if (n_ > std::numeric_limits<size_t>::max() / degree)
        throw std::invalid_argument("Hopfield weight count overflows");

    // Ascending masks have a non-decreasing highest bit, so each highest bit
    // owns one run of mask indices.
    top_begin_.assign(cfg_.dim + 1, static_cast<uint32_t>(degree));
    for (size_t k = degree; k-- > 0;)
        top_begin_[std::bit_width(masks_[k]) - 1] = static_cast<uint32_t>(k);
    for (size_t t = cfg_.dim; t-- > 0;)
        top_begin_[t] = std::min(top_begin_[t], top_begin_[t + 1]);

    weight_.assign(n_ * degree, 0.f);
    state_.assign(n_, 0.f);
    input_.assign(n_, 0.f);
    train_e_.assign(n_, 0.f);
    train_s_.assign(n_, 0.f);
    train_g_.assign(degree, 0.f);

    if (cfg_.init_scale == 0.f)
        return;

    // One draw per edge, at the owner, vertices in index order and masks in
    // order. Written to both ends so the matrix is symmetric from the start.
    std::mt19937_64 rng(cfg_.seed);
    for (size_t v = 0; v < n_; ++v)
    {
        for (size_t k = 0; k < degree; ++k)
        {
            if ((static_cast<uint32_t>(v) & top_[k]) != 0)
                continue;
            float w = static_cast<float>(RngUniform11(rng));
            // The draw is in [-1, 1). A value within half an ulp of 1
            // rounds to 1 when stored as float. Keep that weight below 1
            // so only the training clamp reaches the upper end.
            if (w == 1.f)
                w = std::nextafter(1.f, 0.f);
            w *= cfg_.init_scale;
            const size_t u = v ^ masks_[k];
            weight_[v * degree + k] = w;
            weight_[u * degree + k] = w;
        }
    }
}

void Hopfield::CheckExposure(std::span<const float> exposure) const
{
    const size_t m = exposure.size();
    if (m == 0 || m > n_ || (m & (m - 1)) != 0)
        throw std::invalid_argument(
            "Hopfield exposure length must be a power of two in [1, N]");
    for (float x : exposure)
    {
        if (!FiniteBits(x))
            throw std::invalid_argument("Hopfield exposure must be finite");
    }
}

HOPFIELD_SUM_IN_ORDER
bool Hopfield::Sweep()
{
    HOPFIELD_SUM_IN_ORDER_BODY
    constexpr size_t G = kSweepGroup;
    constexpr size_t B = 2 * G;
    const size_t degree = masks_.size();
    const float gain = cfg_.gain;
    const float beta = cfg_.input_gain;
    const float tol = cfg_.rest_tolerance;
    float* const state = state_.data();
    const float* const input = input_.data();
    const float* const weight = weight_.data();
    const uint32_t* const masks = masks_.data();
    bool same = true;

    // Two same-parity vertices of one aligned block of B indices differ in an
    // even number of bits, at most log2(B). When that cannot equal the
    // distance, no vertex of such a group is a neighbor of another, so the
    // group's fields can be summed side by side. Each vertex still adds its
    // own taps in mask order, and the group is written before the next one
    // starts, so the result is the one-vertex-at-a-time sweep's, bit for bit.
    const bool grouped = n_ >= B &&
        ((cfg_.distance & 1u) != 0 ||
         cfg_.distance > static_cast<size_t>(std::bit_width(B) - 1));

    uint32_t lows[2][G];   // [0]: the even-popcount values below B, [1]: the odd
    {
        size_t count[2] = {0, 0};
        for (uint32_t l = 0; l < B; ++l)
        {
            const unsigned p = std::popcount(l) & 1u;
            lows[p][count[p]++] = l;
        }
    }

    for (unsigned half = 0; half < 2; ++half)   // 0: even popcount, 1: odd
    {
        if (!grouped)
        {
            for (size_t v = 0; v < n_; ++v)
            {
                const uint32_t vv = static_cast<uint32_t>(v);
                if ((std::popcount(vv) & 1u) != half)
                    continue;
                const float* const row = weight + v * degree;
                float h = beta * input[v];
                for (size_t k = 0; k < degree; ++k)
                    h += state[vv ^ masks[k]] * row[k];
                const float next = std::tanh(gain * h);
                const float move = next - state[v];
                if (move > tol || -move > tol)
                    same = false;
                state[v] = next;
            }
            continue;
        }

        for (size_t base = 0; base < n_; base += B)
        {
            const uint32_t b = static_cast<uint32_t>(base);
            // The block's vertices of this half: base | low, low of the
            // parity that makes the whole index's popcount match.
            const uint32_t* const low = lows[(std::popcount(b) & 1u) ^ half];
            uint32_t l[G];
            const float* row[G];
            float h[G];
            for (size_t i = 0; i < G; ++i)
            {
                l[i] = low[i];
                const size_t v = base | l[i];
                row[i] = weight + v * degree;
                h[i] = beta * input[v];
            }
            for (size_t k = 0; k < degree; ++k)
            {
                const uint32_t u = b ^ masks[k];   // (base | low) ^ mask is u ^ low
                for (size_t i = 0; i < G; ++i)
                    h[i] += state[u ^ l[i]] * row[i][k];
            }
            for (size_t i = 0; i < G; ++i)
            {
                const size_t v = base | l[i];
                const float next = std::tanh(gain * h[i]);
                const float move = next - state[v];
                if (move > tol || -move > tol)
                    same = false;
                state[v] = next;
            }
        }
    }
    return same;
}

double Hopfield::Energy(std::span<const float> state, std::span<const float> input) const
{
    CheckExposure(state);
    CheckExposure(input);
    for (float s : state)
    {
        if (s < -1.f || s > 1.f)
            throw std::invalid_argument("Hopfield energy is undefined outside [-1, 1]");
    }

    const size_t degree = masks_.size();
    const size_t smask = state.size() - 1;
    const size_t imask = input.size() - 1;
    const double beta = static_cast<double>(cfg_.input_gain);
    const uint32_t* const masks = masks_.data();
    double e = 0.0;
    for (size_t v = 0; v < n_; ++v)
    {
        const float* row = weight_.data() + v * degree;
        const uint32_t vv = static_cast<uint32_t>(v);
        const double sv = static_cast<double>(state[v & smask]);
        // Each edge once, at its owner: the masks whose highest bit is
        // clear in v, a run of indices for each such bit.
        for (size_t t = 0; t < cfg_.dim; ++t)
        {
            if (((vv >> t) & 1u) != 0u)
                continue;
            const size_t end = top_begin_[t + 1];
            for (size_t k = top_begin_[t]; k < end; ++k)
            {
                const double w = static_cast<double>(row[k]);
                const double su = static_cast<double>(state[(vv ^ masks[k]) & smask]);
                e -= w * sv * su;
            }
        }
        e -= beta * static_cast<double>(input[v & imask]) * sv;
        e += VertexTerm(state[v & smask], cfg_.gain);
    }
    return e;
}

std::span<const float> Hopfield::Latch(std::span<const float> exposure)
{
    CheckExposure(exposure);
    // input_ is never handed out, so it cannot alias the exposure. Tile into
    // it first, then copy to state_, which the exposure may be a view of.
    const size_t mask = exposure.size() - 1;
    for (size_t v = 0; v < n_; ++v)
        input_[v] = exposure[v & mask];
    state_ = input_;

    sweep_count_ = 0;
    at_rest_ = false;
    for (size_t sweep = 0; sweep < cfg_.sweep_budget; ++sweep)
    {
        const bool unchanged = Sweep();
        ++sweep_count_;
        if (unchanged)
        {
            at_rest_ = true;
            break;
        }
    }

    latched_ = true;
    return state_;
}

HOPFIELD_SUM_IN_ORDER
void Hopfield::Latch(std::span<const float> exposures, size_t count,
                     std::span<float> cubes, std::span<size_t> sweeps,
                     std::span<uint8_t> at_rest)
{
    HOPFIELD_SUM_IN_ORDER_BODY
    constexpr size_t K = kLatchLanes;
    if (count == 0)
        throw std::invalid_argument("Hopfield::Latch count must be >= 1");
    if (exposures.size() % count != 0)
        throw std::invalid_argument(
            "Hopfield::Latch length must be count times the exposure length");
    const size_t len = exposures.size() / count;
    // Each exposure passes the one-exposure rules. A length of 0 fails at
    // the first one.
    for (size_t p = 0; p < count; ++p)
        CheckExposure(exposures.subspan(p * len, len));
    if (cubes.size() / count != n_ || cubes.size() % count != 0)
        throw std::invalid_argument("Hopfield::Latch cubes length must be count * N");
    if ((!sweeps.empty() && sweeps.size() != count)
        || (!at_rest.empty() && at_rest.size() != count))
        throw std::invalid_argument(
            "Hopfield::Latch sweeps and at_rest must be empty or count long");
    if (Overlap(cubes, exposures))
        throw std::invalid_argument("Hopfield::Latch cubes must not overlap the exposures");
    if (count > 1 && Overlap(state_, exposures))
        throw std::invalid_argument(
            "Hopfield::Latch exposures must not view the cube when count is above 1");

    // Lane j of vertex v is at [v * K + j], so a tap reads K neighboring
    // floats and one weight.
    std::vector<float> lane_state, lane_input;
    if (count >= kLatchLanesMin)
    {
        lane_state.resize(n_ * K);
        lane_input.resize(n_ * K);
    }

    const size_t emask = len - 1;
    const size_t degree = masks_.size();
    const float gain = cfg_.gain;
    const float beta = cfg_.input_gain;
    const float tol = cfg_.rest_tolerance;
    const float* const weight = weight_.data();
    const uint32_t* const masks = masks_.data();
    float* const S = lane_state.data();
    float* const I = lane_input.data();

    for (size_t c0 = 0; c0 < count; c0 += K)
    {
        const size_t nk = std::min(K, count - c0);
        if (nk < kLatchLanesMin)
        {
            // Too few to gain from settling side by side.
            for (size_t j = 0; j < nk; ++j)
            {
                const std::span<const float> cube = Latch(exposures.subspan((c0 + j) * len, len));
                std::copy(cube.begin(), cube.end(), cubes.begin() + static_cast<std::ptrdiff_t>((c0 + j) * n_));
                if (!sweeps.empty())
                    sweeps[c0 + j] = sweep_count_;
                if (!at_rest.empty())
                    at_rest[c0 + j] = at_rest_ ? 1 : 0;
            }
            continue;
        }

        // Lanes past nk hold zeros and are never written.
        for (size_t v = 0; v < n_; ++v)
        {
            for (size_t j = 0; j < K; ++j)
            {
                const float x = j < nk ? exposures[(c0 + j) * len + (v & emask)] : 0.f;
                I[v * K + j] = x;
                S[v * K + j] = x;
            }
        }
        bool active[K];
        bool rested[K];
        size_t swept[K];
        for (size_t j = 0; j < K; ++j)
        {
            active[j] = j < nk;
            rested[j] = false;
            swept[j] = 0;
        }
        size_t live = nk;

        // Each lane adds its taps in mask order and is written in place,
        // vertex by vertex, even popcount then odd, as Sweep does. A lane
        // that has come to rest is no longer written, so it keeps the cube
        // its own Latch would have returned.
        for (size_t sweep = 0; sweep < cfg_.sweep_budget && live > 0; ++sweep)
        {
            bool same[K];
            for (size_t j = 0; j < K; ++j)
                same[j] = true;
            for (unsigned half = 0; half < 2; ++half)
            {
                for (size_t v = 0; v < n_; ++v)
                {
                    const uint32_t vv = static_cast<uint32_t>(v);
                    if ((std::popcount(vv) & 1u) != half)
                        continue;
                    const float* const row = weight + v * degree;
                    const float* const iv = I + v * K;
                    float h[K];
                    for (size_t j = 0; j < K; ++j)
                        h[j] = beta * iv[j];
                    for (size_t k = 0; k < degree; ++k)
                    {
                        const float w = row[k];
                        const float* const su = S + static_cast<size_t>(vv ^ masks[k]) * K;
                        for (size_t j = 0; j < K; ++j)
                            h[j] += su[j] * w;
                    }
                    float* const sv = S + v * K;
                    for (size_t j = 0; j < K; ++j)
                    {
                        if (!active[j])
                            continue;
                        const float next = std::tanh(gain * h[j]);
                        const float move = next - sv[j];
                        if (move > tol || -move > tol)
                            same[j] = false;
                        sv[j] = next;
                    }
                }
            }
            for (size_t j = 0; j < K; ++j)
            {
                if (!active[j])
                    continue;
                ++swept[j];
                if (same[j])
                {
                    active[j] = false;
                    rested[j] = true;
                    --live;
                }
            }
        }

        for (size_t j = 0; j < nk; ++j)
        {
            float* const out = cubes.data() + (c0 + j) * n_;
            for (size_t v = 0; v < n_; ++v)
                out[v] = S[v * K + j];
            if (!sweeps.empty())
                sweeps[c0 + j] = swept[j];
            if (!at_rest.empty())
                at_rest[c0 + j] = rested[j] ? 1 : 0;
        }

        // Leave this object as the loop would: holding the last exposure's
        // settle. Only the last group can be the one that ends the call.
        if (c0 + nk == count)
        {
            const size_t j = nk - 1;
            for (size_t v = 0; v < n_; ++v)
            {
                input_[v] = I[v * K + j];
                state_[v] = S[v * K + j];
            }
            sweep_count_ = swept[j];
            at_rest_ = rested[j];
            latched_ = true;
        }
    }
}

void Hopfield::Train(std::span<const float> exposure)
{
    CheckExposure(exposure);
    const size_t degree = masks_.size();
    const size_t mask = exposure.size() - 1;
    float* const e = train_e_.data();
    float* const s = train_s_.data();
    float* const g = train_g_.data();
    const uint32_t* const masks = masks_.data();
    for (size_t v = 0; v < n_; ++v)
    {
        e[v] = exposure[v & mask];
        s[v] = cfg_.eta * e[v];
    }

    // Every row is rewritten in place, start to end. The step on an edge is
    // (eta * e at the owner) * (e at the other end) from whichever end
    // computes it, so both rows of the edge receive the same float.
    for (size_t v = 0; v < n_; ++v)
    {
        float* const row = weight_.data() + v * degree;
        const uint32_t vv = static_cast<uint32_t>(v);
        const float ev = e[v];
        const float sv = s[v];
        for (size_t t = 0; t < cfg_.dim; ++t)
        {
            const size_t begin = top_begin_[t];
            const size_t end = top_begin_[t + 1];
            const bool owner = ((vv >> t) & 1u) == 0u;
            const float* const table = owner ? e : s;
            const float c = owner ? sv : ev;
            for (size_t k = begin; k < end; ++k)
                g[k] = table[vv ^ masks[k]];
            for (size_t k = begin; k < end; ++k)
                row[k] = Clamp11(row[k] + c * g[k]);
        }
    }
}

void Hopfield::Train(std::span<const float> exposures, size_t count, size_t passes)
{
    if (count == 0 || passes == 0)
        throw std::invalid_argument("Hopfield::Train count and passes must be >= 1");
    if (exposures.size() % count != 0)
        throw std::invalid_argument(
            "Hopfield::Train length must be count times the exposure length");
    const size_t len = exposures.size() / count;
    // Each exposure passes the one-exposure rules: a power-of-two length in
    // [1, N] and finite values. A length of 0 fails at the first one.
    for (size_t p = 0; p < count; ++p)
        CheckExposure(exposures.subspan(p * len, len));

    const size_t degree = masks_.size();
    const uint32_t lmask = static_cast<uint32_t>(len - 1);
    const uint32_t* const masks = masks_.data();

    // eta times every exposure value. The exposures are read where they are.
    std::vector<float> scaled(exposures.size());
    for (size_t i = 0; i < exposures.size(); ++i)
        scaled[i] = cfg_.eta * exposures[i];
    // For the row in hand, the two factors of every step: [exposure][mask].
    // Their product is (eta * e at the owner) * (e at the other end), the
    // same float the one-exposure Train adds.
    std::vector<float> factor_a(count * degree);
    std::vector<float> factor_b(count * degree);

    for (size_t v = 0; v < n_; ++v)
    {
        const uint32_t vv = static_cast<uint32_t>(v);
        for (size_t p = 0; p < count; ++p)
        {
            const float* const e = exposures.data() + p * len;
            const float* const s = scaled.data() + p * len;
            float* const a = factor_a.data() + p * degree;
            float* const b = factor_b.data() + p * degree;
            const float ev = e[vv & lmask];
            const float sv = s[vv & lmask];
            for (size_t t = 0; t < cfg_.dim; ++t)
            {
                const size_t begin = top_begin_[t];
                const size_t end = top_begin_[t + 1];
                const bool owner = ((vv >> t) & 1u) == 0u;
                const float* const table = owner ? e : s;
                const float c = owner ? sv : ev;
                for (size_t k = begin; k < end; ++k)
                {
                    a[k] = c;
                    b[k] = table[(vv ^ masks[k]) & lmask];
                }
            }
        }

        // A block of the row takes every step of every pass before the next
        // block starts, so each weight is read and written in memory once.
        // Each weight still sees its steps in the loop's order.
        float* const row = weight_.data() + v * degree;
        for (size_t k0 = 0; k0 < degree; k0 += kTrainBlock)
        {
            const size_t nb = std::min(kTrainBlock, degree - k0);
            float* __restrict w = row + k0;
            for (size_t pass = 0; pass < passes; ++pass)
            {
                for (size_t p = 0; p < count; ++p)
                {
                    const float* __restrict a = factor_a.data() + p * degree + k0;
                    const float* __restrict b = factor_b.data() + p * degree + k0;
                    for (size_t j = 0; j < nb; ++j)
                        w[j] = Clamp11(w[j] + a[j] * b[j]);
                }
            }
        }
    }
}

void Hopfield::LoadWeights(std::span<const float> weights)
{
    const size_t degree = masks_.size();
    if (weights.size() != weight_.size())
        throw std::invalid_argument("Hopfield::LoadWeights length must be N * degree");
    // Loading the live matrix into itself is a no-op; std::copy onto its own
    // source is undefined, so return before it.
    if (weights.data() == weight_.data())
        return;
    for (float w : weights)
    {
        if (!FiniteBits(w) || w < -1.f || w > 1.f)
            throw std::invalid_argument("Hopfield::LoadWeights weights must be finite and in [-1, 1]");
    }
    for (size_t v = 0; v < n_; ++v)
    {
        for (size_t k = 0; k < degree; ++k)
        {
            if ((static_cast<uint32_t>(v) & top_[k]) != 0)
                continue;
            const size_t u = v ^ masks_[k];
            if (weights[v * degree + k] != weights[u * degree + k])
                throw std::invalid_argument("Hopfield::LoadWeights weights must be symmetric across each edge");
        }
    }
    std::copy(weights.begin(), weights.end(), weight_.begin());
}

std::span<const float> Hopfield::Cube() const
{
    if (!latched_)
        throw std::logic_error("Hopfield::Cube before Latch");
    return state_;
}

size_t Hopfield::SweepCount() const
{
    if (!latched_)
        throw std::logic_error("Hopfield::SweepCount before Latch");
    return sweep_count_;
}

bool Hopfield::AtRest() const
{
    if (!latched_)
        throw std::logic_error("Hopfield::AtRest before Latch");
    return at_rest_;
}
