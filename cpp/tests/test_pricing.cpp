// Pricing-level invariants: put-call parity, no-arbitrage bounds, monotonicity,
// and the degenerate (expiry / zero-vol) branches.
#include <cmath>
#include <limits>
#include <random>

#include "bsm/pricing.hpp"
#include "gtest/gtest.h"

using bsm::OptionType;
using bsm::price;
using bsm::price_all;

namespace {

// Deterministic parameter sampler shared across property tests.
struct Sampler {
    std::mt19937 rng{12345};
    std::uniform_real_distribution<double> S{20.0, 200.0};
    std::uniform_real_distribution<double> K{20.0, 200.0};
    std::uniform_real_distribution<double> t{0.01, 2.0};
    std::uniform_real_distribution<double> sig{0.05, 0.9};
    std::uniform_real_distribution<double> r{-0.02, 0.08};
    std::uniform_real_distribution<double> q{0.0, 0.05};
};

}  // namespace

TEST(Pricing, PutCallParity) {
    Sampler s;
    for (int i = 0; i < 2000; ++i) {
        const double S = s.S(s.rng), K = s.K(s.rng), t = s.t(s.rng);
        const double sig = s.sig(s.rng), r = s.r(s.rng), q = s.q(s.rng);
        const double c = price(S, K, t, sig, r, q, OptionType::Call);
        const double p = price(S, K, t, sig, r, q, OptionType::Put);
        const double rhs = S * std::exp(-q * t) - K * std::exp(-r * t);
        EXPECT_NEAR(c - p, rhs, 1e-9 * (std::abs(rhs) + 1.0));
    }
}

TEST(Pricing, NoArbitrageBounds) {
    Sampler s;
    for (int i = 0; i < 2000; ++i) {
        const double S = s.S(s.rng), K = s.K(s.rng), t = s.t(s.rng);
        const double sig = s.sig(s.rng), r = s.r(s.rng), q = s.q(s.rng);
        const double dfq = S * std::exp(-q * t), dfk = K * std::exp(-r * t);
        const double c = price(S, K, t, sig, r, q, OptionType::Call);
        const double p = price(S, K, t, sig, r, q, OptionType::Put);
        EXPECT_GE(c, std::max(dfq - dfk, 0.0) - 1e-9);
        EXPECT_LE(c, dfq + 1e-9);
        EXPECT_GE(p, std::max(dfk - dfq, 0.0) - 1e-9);
        EXPECT_LE(p, dfk + 1e-9);
    }
}

TEST(Pricing, MonotoneIncreasingInSigma) {
    for (double sig = 0.05; sig < 0.9; sig += 0.05) {
        const double lo = price(100, 100, 0.5, sig, 0.01, 0.0, OptionType::Call);
        const double hi =
            price(100, 100, 0.5, sig + 0.05, 0.01, 0.0, OptionType::Call);
        EXPECT_LT(lo, hi);
    }
}

TEST(Pricing, AtmSymmetryZeroCarry) {
    // r = q = 0, S = K: parity forces call == put.
    const double c = price(100, 100, 0.5, 0.2, 0.0, 0.0, OptionType::Call);
    const double p = price(100, 100, 0.5, 0.2, 0.0, 0.0, OptionType::Put);
    EXPECT_NEAR(c, p, 1e-12);
}

TEST(Pricing, ExpiryIsIntrinsic) {
    EXPECT_DOUBLE_EQ(price(120, 100, 0.0, 0.2, 0.01, 0.0, OptionType::Call), 20.0);
    EXPECT_DOUBLE_EQ(price(80, 100, 0.0, 0.2, 0.01, 0.0, OptionType::Call), 0.0);
    EXPECT_DOUBLE_EQ(price(80, 100, 0.0, 0.2, 0.01, 0.0, OptionType::Put), 20.0);
}

TEST(Pricing, ExpiryAtmKinkGreeksAreNaN) {
    const auto r = price_all(100, 100, 0.0, 0.2, 0.0, 0.0, OptionType::Call);
    EXPECT_DOUBLE_EQ(r.price, 0.0);
    EXPECT_TRUE(std::isnan(r.delta));
    EXPECT_TRUE(std::isnan(r.gamma));
    EXPECT_TRUE(std::isnan(r.theta));
    EXPECT_DOUBLE_EQ(r.vega, 0.0);
}

TEST(Pricing, ExpiryAwayFromKinkHasDefinedGreeks) {
    const auto itm = price_all(120, 100, 0.0, 0.2, 0.0, 0.0, OptionType::Call);
    EXPECT_DOUBLE_EQ(itm.delta, 1.0);
    EXPECT_DOUBLE_EQ(itm.gamma, 0.0);
    const auto otm = price_all(80, 100, 0.0, 0.2, 0.0, 0.0, OptionType::Call);
    EXPECT_DOUBLE_EQ(otm.delta, 0.0);
}

TEST(Pricing, ZeroVolIsDiscountedForwardIntrinsic) {
    const double S = 100, K = 90, t = 1.0, r = 0.05, q = 0.02;
    const double F = S * std::exp((r - q) * t);
    const double expected = std::exp(-r * t) * std::max(F - K, 0.0);
    EXPECT_NEAR(price(S, K, t, 0.0, r, q, OptionType::Call), expected, 1e-12);
}

TEST(Pricing, RejectsInvalidInputs) {
    EXPECT_THROW(price(-1, 100, 0.5, 0.2, 0.0, 0.0, OptionType::Call),
                 std::invalid_argument);
    EXPECT_THROW(price(100, 0, 0.5, 0.2, 0.0, 0.0, OptionType::Call),
                 std::invalid_argument);
    EXPECT_THROW(price(100, 100, -0.1, 0.2, 0.0, 0.0, OptionType::Call),
                 std::invalid_argument);
    EXPECT_THROW(price(100, 100, 0.5, -0.2, 0.0, 0.0, OptionType::Call),
                 std::invalid_argument);
}
