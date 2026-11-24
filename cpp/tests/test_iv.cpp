// Implied-vol inversion: round trips, and nullopt on unattainable prices.
#include <cmath>
#include <random>

#include "bsm/iv.hpp"
#include "bsm/pricing.hpp"
#include "gtest/gtest.h"

using bsm::implied_volatility;
using bsm::OptionType;
using bsm::price;

TEST(ImpliedVol, RoundTrip) {
    std::mt19937 rng{777};
    std::uniform_real_distribution<double> S{40, 160}, K{40, 160}, t{0.05, 2.0},
        sig{0.05, 0.9}, r{-0.01, 0.06}, q{0.0, 0.04};
    int vol_checks = 0;
    for (int i = 0; i < 2000; ++i) {
        const double s = S(rng), k = K(rng), tt = t(rng), v = sig(rng),
                     rr = r(rng), qq = q(rng);
        for (auto type : {OptionType::Call, OptionType::Put}) {
            const auto base = bsm::price_all(s, k, tt, v, rr, qq, type);
            const double p = base.price;
            const auto iv = implied_volatility(p, s, k, tt, rr, qq, type);
            ASSERT_TRUE(iv.has_value());
            // Price round-trip is always well-posed.
            const double reprice = price(s, k, tt, *iv, rr, qq, type);
            EXPECT_NEAR(reprice, p, 1e-6 * (1.0 + std::abs(p)));
            // Vol round-trip is only well-posed where the price actually carries
            // vol information. Deep ITM/OTM options have ~zero vega (the price is
            // all intrinsic / underflowed extrinsic), so vol is not recoverable.
            if (base.vega > 1e-2) {
                EXPECT_NEAR(*iv, v, 1e-5);
                ++vol_checks;
            }
        }
    }
    EXPECT_GT(vol_checks, 1000);  // confirm recovery was actually exercised
}

TEST(ImpliedVol, AboveUpperBoundReturnsNullopt) {
    // Call price can never exceed S*e^{-qt}; ask for more -> unattainable.
    const double S = 100, K = 100, t = 0.5, r = 0.0, q = 0.0;
    const auto iv = implied_volatility(S + 1.0, S, K, t, r, q, OptionType::Call);
    EXPECT_FALSE(iv.has_value());
}

TEST(ImpliedVol, BelowIntrinsicReturnsNullopt) {
    // Deep ITM call: price below (S*e^{-qt} - K*e^{-rt}) is an arbitrage.
    const double S = 150, K = 100, t = 0.5, r = 0.05, q = 0.0;
    const double intrinsic = S * std::exp(-q * t) - K * std::exp(-r * t);
    const auto iv =
        implied_volatility(intrinsic - 1.0, S, K, t, r, q, OptionType::Call);
    EXPECT_FALSE(iv.has_value());
}

TEST(ImpliedVol, NonPositiveTimeReturnsNullopt) {
    const auto iv = implied_volatility(5.0, 100, 100, 0.0, 0.0, 0.0,
                                       OptionType::Call);
    EXPECT_FALSE(iv.has_value());
}

TEST(ImpliedVol, RecoversHighAndLowVol) {
    for (double v : {0.02, 0.10, 0.50, 1.50, 3.00}) {
        const double p = price(100, 105, 1.0, v, 0.01, 0.0, OptionType::Call);
        const auto iv = implied_volatility(p, 100, 105, 1.0, 0.01, 0.0,
                                           OptionType::Call);
        ASSERT_TRUE(iv.has_value());
        EXPECT_NEAR(*iv, v, 1e-4);
    }
}
