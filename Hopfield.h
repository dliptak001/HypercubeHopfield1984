// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Charles Liptak

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

/// Construction settings, fixed when the class is built. dim, gain, and eta
/// must be set. docs/hopfield.md, "Operating points", says how to pick them.
struct HopfieldConfig
{
    /// Hypercube dimension, in [1, 31]. N = 2^dim vertices.
    size_t dim = 0;

    /// Scale on the local field inside tanh. Finite, > 0.
    float gain = 0.f;

    /// Most sweeps one settle will run, in [1, 20].
    size_t sweep_budget = 10;

    /// Largest move at a vertex that still counts as rest. Finite, >= 0.001.
    float rest_tolerance = 0.01f;

    /// Step one exposure adds to an edge weight. Finite, > 0.
    float eta = 0.f;

    /// Scale of the input current held on every vertex during a settle.
    /// Finite, >= 0. -1 means 0.6 / gain, filled in by the constructor.
    float input_gain = -1.f;

    /// Seeds the starting weights when init_scale > 0; unused otherwise.
    uint64_t seed = 0;

    /// Scale of the starting weights, in [0, 1]. 0 starts every weight at 0.
    float init_scale = 0.f;

    /// Hamming distance between neighbors, in [1, max(1, dim / 2)]. 0 means
    /// max(1, dim / 2), filled in by the constructor.
    size_t distance = 0;

    bool operator==(const HopfieldConfig&) const = default;
};

/// Hopfield's graded associative memory (J. J. Hopfield, Proc. Natl. Acad.
/// Sci. USA 81, 3088-3092, 1984) on the graph that joins hypercube vertices
/// at one Hamming distance. Train adds eta * e_v * e_u to each edge. Latch
/// loads an exposure as the starting state and the input current, then
/// sweeps to tanh(gain * field) until the cube rests or the budget runs out.
///
/// An exposure is 2^k finite floats, k <= dim; a short one repeats on every
/// copy of the low-k cube. Plain value type. One instance is not safe for
/// concurrent calls. Spans and references the class returns point into the
/// object. docs/CPP_SDK.md and docs/hopfield.md have the full description.
class Hopfield
{
public:
    /// @throws std::invalid_argument on a setting out of range.
    /// @throws std::bad_alloc if the weights do not fit in memory.
    explicit Hopfield(const HopfieldConfig& cfg);

    /// Settle @p exposure and return the cube: length N, valid until the
    /// next Latch. Weights unchanged.
    /// @throws std::invalid_argument if the length is not a power of two in
    ///         [1, N], or a value is not finite.
    std::span<const float> Latch(std::span<const float> exposure);

    /// Latch @p count exposures laid end to end, bit for bit as a loop of
    /// Latch calls would. @p cubes receives count * N floats. @p sweeps and
    /// @p at_rest, when not empty, receive count values each, at_rest as 1
    /// or 0. @p cubes may not overlap @p exposures.
    /// @throws std::invalid_argument on a bad count, length, value, or overlap.
    /// @throws std::bad_alloc if the working memory does not fit.
    void Latch(std::span<const float> exposures, size_t count,
               std::span<float> cubes, std::span<size_t> sweeps = {},
               std::span<uint8_t> at_rest = {});

    /// Add eta * e_v * e_u to each edge and clamp to [-1, 1]. No sweep.
    /// @throws std::invalid_argument on the same exposure rules as Latch.
    void Train(std::span<const float> exposure);

    /// @p passes rounds of Train over @p count exposures laid end to end,
    /// bit for bit as the loop would, with each weight read and written once.
    /// @throws std::invalid_argument on a bad count, passes, length, or value.
    /// @throws std::bad_alloc if the working memory does not fit.
    void Train(std::span<const float> exposures, size_t count, size_t passes);

    /// Hopfield's energy of @p state, in [-1, 1], with @p input as the current.
    /// @throws std::invalid_argument on a bad state or input.
    [[nodiscard]] double Energy(std::span<const float> state,
                                std::span<const float> input) const;

    /// Energy(exposure, exposure): where a settle of @p exposure starts.
    [[nodiscard]] double Energy(std::span<const float> exposure) const
    {
        return Energy(exposure, exposure);
    }

    /// True once Latch has run. Before that Cube, SweepCount, AtRest throw.
    [[nodiscard]] bool Latched() const { return latched_; }

    /// The settled cube from the most recent Latch.
    [[nodiscard]] std::span<const float> Cube() const;

    /// Sweeps the most recent Latch ran.
    [[nodiscard]] size_t SweepCount() const;

    /// True if the rest tolerance, not the budget, stopped the last Latch.
    [[nodiscard]] bool AtRest() const;

    /// All weights, row-major N x degree, each edge in both endpoints' rows.
    /// A live reference: Train changes it in place.
    [[nodiscard]] const std::vector<float>& Weights() const { return weight_; }

    /// Replace every weight. The cube is left as it was.
    /// @throws std::invalid_argument on a wrong length, a value not finite
    ///         or outside [-1, 1], or two rows that differ on an edge.
    void LoadWeights(std::span<const float> weights);

    [[nodiscard]] size_t Dim() const { return cfg_.dim; }
    [[nodiscard]] size_t N() const { return n_; }
    [[nodiscard]] size_t Distance() const { return cfg_.distance; }
    /// Neighbors per vertex, C(dim, distance).
    [[nodiscard]] size_t Degree() const { return masks_.size(); }
    [[nodiscard]] HopfieldConfig Config() const { return cfg_; }

private:
    void CheckExposure(std::span<const float> exposure) const;
    /// @return true when no vertex moved by more than the rest tolerance.
    [[nodiscard]] bool Sweep();

    HopfieldConfig cfg_{};
    size_t n_ = 0;
    /// Indices with `distance` bits set, ascending. Neighbor k is v ^ masks_[k].
    std::vector<uint32_t> masks_;
    /// Highest set bit of each mask. The endpoint with it clear owns the edge.
    std::vector<uint32_t> top_;
    /// Masks with highest bit t: masks_[top_begin_[t]] up to [top_begin_[t + 1]].
    std::vector<uint32_t> top_begin_;
    /// Train's storage: the tiled exposure, eta times it, one row of neighbors.
    std::vector<float> train_e_;
    std::vector<float> train_s_;
    std::vector<float> train_g_;
    /// weight_[v * degree + k] is the edge from v along mask k.
    std::vector<float> weight_;
    std::vector<float> state_;
    /// The exposure of the current settle, tiled to length N.
    std::vector<float> input_;
    bool latched_ = false;
    size_t sweep_count_ = 0;
    bool at_rest_ = false;
};
