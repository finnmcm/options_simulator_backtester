// Analytical Greeks vs central finite differences. This is the real cross-check
// that the closed-form Greeks (and their signs) are correct.
#include <cmath>
#include <random>

#include "bsm/pricing.hpp"
#include "gtest/gtest.h"

using bsm::OptionType;
using bsm::price;
using bsm::price_all;

namespace {

double fd_central(double plus, double minus, double h) {
    return (plus - minus) / (2.0 * h);
}

struct Case {
    double S, K, t, sigma, r, q;
};

const Case kCases[] = {
    {100, 100, 0.50, 0.20, 0.00, 0.00},  // ATM, zero carry
    {100, 90, 1.00, 0.25, 0.03, 0.01},   // ITM call, carry
    {100, 120, 0.25, 0.35, 0.05, 0.02},  // OTM call
    {50, 55, 0.75, 0.40, -0.01, 0.00},   // negative rate
    {200, 180, 0.10, 0.15, 0.04, 0.03},  // short-dated
};

}  // namespace

TEST(Greeks, DeltaMatchesFiniteDifference) {
    const double h = 1e-4;
    for (auto t : {OptionType::Call, OptionType::Put}) {
        for (const auto& c : kCases) {
            const double analytic = price_all(c.S, c.K, c.t, c.sigma, c.r, c.q, t).delta;
            const double fd = fd_central(
                price(c.S + h, c.K, c.t, c.sigma, c.r, c.q, t),
                price(c.S - h, c.K, c.t, c.sigma, c.r, c.q, t), h);
            EXPECT_NEAR(analytic, fd, 1e-6);
        }
    }
}

TEST(Greeks, GammaMatchesFiniteDifference) {
    const double h = 1e-3;
    for (const auto& c : kCases) {
        const auto base = price_all(c.S, c.K, c.t, c.sigma, c.r, c.q, OptionType::Call);
        const double up = price(c.S + h, c.K, c.t, c.sigma, c.r, c.q, OptionType::Call);
        const double dn = price(c.S - h, c.K, c.t, c.sigma, c.r, c.q, OptionType::Call);
        const double fd = (up - 2.0 * base.price + dn) / (h * h);
        EXPECT_NEAR(base.gamma, fd, 1e-4);
        EXPECT_GT(base.gamma, 0.0);  // long option gamma is positive
    }
}

TEST(Greeks, VegaMatchesFiniteDifference) {
    const double h = 1e-5;
    for (auto t : {OptionType::Call, OptionType::Put}) {
        for (const auto& c : kCases) {
            const double analytic = price_all(c.S, c.K, c.t, c.sigma, c.r, c.q, t).vega;
            const double fd = fd_central(
                price(c.S, c.K, c.t, c.sigma + h, c.r, c.q, t),
                price(c.S, c.K, c.t, c.sigma - h, c.r, c.q, t), h);
            EXPECT_NEAR(analytic, fd, 1e-5);
            EXPECT_GT(analytic, 0.0);
        }
    }
}

TEST(Greeks, ThetaMatchesFiniteDifferenceAndSign) {
    // theta is defined here as +dV/dt (t = time-to-expiry), so FD nudges t.
    const double h = 1e-5;
    for (auto type : {OptionType::Call, OptionType::Put}) {
        for (const auto& c : kCases) {
            const double analytic = price_all(c.S, c.K, c.t, c.sigma, c.r, c.q, type).theta;
            const double fd = fd_central(
                price(c.S, c.K, c.t + h, c.sigma, c.r, c.q, type),
                price(c.S, c.K, c.t - h, c.sigma, c.r, c.q, type), h);
            EXPECT_NEAR(analytic, fd, 1e-4);
        }
    }
    // Sign anchor: +dV/dt is positive for an ATM option (a flip fails here).
    EXPECT_GT(price_all(100, 100, 0.5, 0.2, 0.0, 0.0, OptionType::Call).theta, 0.0);
    EXPECT_GT(price_all(100, 100, 0.5, 0.2, 0.0, 0.0, OptionType::Put).theta, 0.0);
}

TEST(Greeks, RhoMatchesFiniteDifference) {
    const double h = 1e-6;
    for (auto type : {OptionType::Call, OptionType::Put}) {
        for (const auto& c : kCases) {
            const double analytic = price_all(c.S, c.K, c.t, c.sigma, c.r, c.q, type).rho;
            const double fd = fd_central(
                price(c.S, c.K, c.t, c.sigma, c.r + h, c.q, type),
                price(c.S, c.K, c.t, c.sigma, c.r - h, c.q, type), h);
            EXPECT_NEAR(analytic, fd, 1e-4);
        }
    }
}
