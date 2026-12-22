#include <catch2/catch_test_macros.hpp>

#include "diode_continuity.hpp"
#include "diode_continuity_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {

using rlc2ss::DiodeContinuityMetrics;

auto mapEvaluator(std::unordered_map<uint64_t, DiodeContinuityMetrics> const& metrics_by_mask) {
    return [&metrics_by_mask](uint64_t mask) {
        return metrics_by_mask.at(mask);
    };
}

} // namespace

TEST_CASE("Diode cache updates a rejected mask in place and evicts the least recently used entry") {
    // A single set forces all keys to compete for the same two slots.
    rlc2ss::DiodeContinuityCache<2> cache;
    constexpr uint64_t high = uint64_t{1} << 60;
    CHECK_FALSE(cache.find(0).has_value());
    cache.store(0, 0);
    cache.store(high, 1);
    REQUIRE(cache.find(high) == 1);
    cache.store(high, high + 1);
    REQUIRE(cache.find(0) == 0);
    cache.store(2, 3);
    CHECK_FALSE(cache.find(high).has_value());
    CHECK(cache.find(0) == 0);
    CHECK(cache.find(2) == 3);
    cache.store(2, high + 1);
    CHECK(cache.find(2) == high + 1);
}

TEST_CASE("Reverse-current diode release converges after a topology cascade") {
    std::vector<uint64_t> evaluated_masks;
    auto reverse_mask = [&evaluated_masks](uint64_t closed_mask) {
        evaluated_masks.push_back(closed_mask);
        switch (closed_mask) {
            case 0b11: return uint64_t{0b01};
            case 0b10: return uint64_t{0b10};
            default: return uint64_t{0};
        }
    };

    uint64_t closed_mask = rlc2ss::releaseReverseCurrentDiodeMask(0b11, reverse_mask);

    CHECK(closed_mask == 0b00);
    CHECK(evaluated_masks == std::vector<uint64_t>{0b11, 0b10});
}

TEST_CASE("Diode continuity selector can choose a multi-diode continuity path") {
    std::unordered_map<uint64_t, DiodeContinuityMetrics> metrics{
        {0b00, {.discontinuity = 10.0, .complementarity_violation = 0.0}},
        {0b01, {.discontinuity = 5.0, .complementarity_violation = 0.0}},
        {0b10, {.discontinuity = 6.0, .complementarity_violation = 0.0}},
        {0b11, {.discontinuity = 0.0, .complementarity_violation = 0.0}},
    };

    auto selection = rlc2ss::selectDiodeContinuityMask(2, 0b00, 1e-9, mapEvaluator(metrics));

    REQUIRE(selection.found);
    CHECK(selection.mask == 0b11);
}

TEST_CASE("Diode continuity selector rejects complementarity violations") {
    std::unordered_map<uint64_t, DiodeContinuityMetrics> metrics{
        {0b00, {.discontinuity = 10.0, .complementarity_violation = 0.0}},
        {0b01, {.discontinuity = 0.0, .complementarity_violation = 1e-3}},
        {0b10, {.discontinuity = 0.0, .complementarity_violation = 0.0}},
        {0b11, {.discontinuity = 0.0, .complementarity_violation = 2e-3}},
    };

    auto selection = rlc2ss::selectDiodeContinuityMask(2, 0b00, 1e-9, mapEvaluator(metrics));

    REQUIRE(selection.found);
    CHECK(selection.mask == 0b10);
}

TEST_CASE("Diode continuity selector uses deterministic tie breaking") {
    std::unordered_map<uint64_t, DiodeContinuityMetrics> metrics{
        {0b000, {.discontinuity = 10.0, .complementarity_violation = 0.0}},
        {0b001, {.discontinuity = 0.0, .complementarity_violation = 0.0}},
        {0b010, {.discontinuity = 0.0, .complementarity_violation = 0.0}},
        {0b011, {.discontinuity = 0.0, .complementarity_violation = 0.0}},
        {0b100, {.discontinuity = 0.0, .complementarity_violation = 0.0}},
        {0b101, {.discontinuity = 0.0, .complementarity_violation = 0.0}},
        {0b110, {.discontinuity = 0.0, .complementarity_violation = 0.0}},
        {0b111, {.discontinuity = 0.0, .complementarity_violation = 0.0}},
    };

    auto selection = rlc2ss::selectDiodeContinuityMask(3, 0b011, 1e-9, mapEvaluator(metrics));

    REQUIRE(selection.found);
    CHECK(selection.mask == 0b011);
}

TEST_CASE("Diode continuity selector reports no solution") {
    std::unordered_map<uint64_t, DiodeContinuityMetrics> metrics{
        {0b00, {.discontinuity = 10.0, .complementarity_violation = 0.0}},
        {0b01, {.discontinuity = 0.0, .complementarity_violation = 1e-3}},
        {0b10, {.discontinuity = 5.0, .complementarity_violation = 0.0}},
        {0b11, {.discontinuity = 0.0, .complementarity_violation = 1e-3}},
    };

    auto selection = rlc2ss::selectDiodeContinuityMask(2, 0b00, 1e-9, mapEvaluator(metrics));

    CHECK(!selection.found);
}

TEST_CASE("Diode continuity selector stops at the first valid change distance") {
    size_t evaluations = 0;
    auto evaluator = [&evaluations](uint64_t mask) {
        ++evaluations;
        REQUIRE(mask != 0b011);
        REQUIRE(mask != 0b101);
        REQUIRE(mask != 0b110);
        REQUIRE(mask != 0b111);

        if (mask == 0b001) {
            return DiodeContinuityMetrics{.discontinuity = 0.0, .complementarity_violation = 0.0};
        }
        return DiodeContinuityMetrics{.discontinuity = 10.0, .complementarity_violation = 0.0};
    };

    auto selection = rlc2ss::selectDiodeContinuityMask(3, 0b000, 1e-9, evaluator);

    REQUIRE(selection.found);
    CHECK(selection.mask == 0b001);
    CHECK(evaluations == 4);
}

TEST_CASE("Greedy diode continuity handles several simultaneous diode changes") {
    size_t evaluations = 0;
    auto evaluator = [&evaluations](uint64_t mask) {
        ++evaluations;
        return DiodeContinuityMetrics{
            .discontinuity = double(std::popcount(mask ^ uint64_t{0b010101})),
            .complementarity_violation = 0.0,
        };
    };

    auto selection = rlc2ss::selectDiodeContinuityMask(6, 0, 1e-9, evaluator);

    REQUIRE(selection.found);
    CHECK(selection.mask == 0b010101);
    // Distance enumeration would evaluate 42 masks before accepting three changes.
    CHECK(evaluations == 19);
}

TEST_CASE("Greedy diode continuity progresses when residuals are equal") {
    // Each diode gives the path for one of two inductors with equal residuals,
    // so a single toggle leaves the max unchanged and only lowers the sum.
    auto evaluator = [](uint64_t mask) {
        double const residual_0 = (mask & 0b01) != 0 ? 0.0 : 1.0;
        double const residual_1 = (mask & 0b10) != 0 ? 0.0 : 1.0;
        return DiodeContinuityMetrics{
            .discontinuity                 = std::max(residual_0, residual_1),
            .complementarity_violation     = 0.0,
            .discontinuity_sum             = residual_0 + residual_1,
            .complementarity_violation_sum = 0.0,
        };
    };

    auto selection = rlc2ss::tryGreedyDiodeMask(2, 0, 1e-9, evaluator);

    REQUIRE(selection.found);
    CHECK(selection.mask == 0b11);
}

TEST_CASE("Greedy diode continuity improves complementarity once continuity passes") {
    std::unordered_map<uint64_t, DiodeContinuityMetrics> metrics{
        {0b00, {.discontinuity = 10.0, .complementarity_violation = 0.0}},
        {0b01, {.discontinuity = 0.0, .complementarity_violation = 2.0}},
        {0b10, {.discontinuity = 5.0, .complementarity_violation = 0.0}},
        {0b11, {.discontinuity = 5e-10, .complementarity_violation = 0.0}},
    };

    auto selection = rlc2ss::tryGreedyDiodeMask(2, 0, 1e-9, mapEvaluator(metrics));

    REQUIRE(selection.found);
    CHECK(selection.mask == 0b11);
}

TEST_CASE("Diode continuity falls back when simultaneous toggles cross a residual plateau") {
    std::unordered_map<uint64_t, DiodeContinuityMetrics> metrics{
        {0b00, {.discontinuity = 10.0, .complementarity_violation = 0.0}},
        {0b01, {.discontinuity = 10.0, .complementarity_violation = 0.0}},
        {0b10, {.discontinuity = 10.0, .complementarity_violation = 0.0}},
        {0b11, {.discontinuity = 0.0, .complementarity_violation = 0.0}},
    };
    auto evaluator = mapEvaluator(metrics);

    CHECK_FALSE(rlc2ss::tryGreedyDiodeMask(2, 0, 1e-9, evaluator).found);

    auto selection = rlc2ss::selectDiodeContinuityMask(2, 0, 1e-9, evaluator);

    REQUIRE(selection.found);
    CHECK(selection.mask == 0b11);
}

TEST_CASE("Diode continuity falls back from a greedy local minimum") {
    auto evaluator = [](uint64_t mask) {
        double residual = mask == 0 ? 10.0 : 5.0;
        if (mask == 0b001) {
            residual = 1.0;
        } else if (mask == 0b110) {
            residual = 0.0;
        }
        return DiodeContinuityMetrics{.discontinuity = residual, .complementarity_violation = 0.0};
    };

    CHECK_FALSE(rlc2ss::tryGreedyDiodeMask(3, 0, 1e-9, evaluator).found);

    auto selection = rlc2ss::selectDiodeContinuityMask(3, 0, 1e-9, evaluator);

    REQUIRE(selection.found);
    CHECK(selection.mask == 0b110);
}
