#include "bsm/pricing.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace bsm {
namespace {

constexpr double kInvSqrt2Pi = 0.39894228040143267794;  // 1/sqrt(2*pi)
const double kNaN = std::numeric_limits<double>::quiet_NaN();

double norm_pdf(double x) { return kInvSqrt2Pi * std::exp(-0.5 * x * x); }

// Phi via erfc for tail stability: N(x) = 0.5 * erfc(-x / sqrt(2)).
double norm_cdf(double x) { return 0.5 * std::erfc(-x * M_SQRT1_2); }

double intrinsic(double S, double K, OptionType type) {
    return type == OptionType::Call ? std::max(S - K, 0.0)
                                    : std::max(K - S, 0.0);
}

// t == 0: cash-settled intrinsic. Greeks are one-sided limits; NaN at the kink.
PricingResult at_expiry(double S, double K, OptionType type) {
    PricingResult r{};
    r.price = intrinsic(S, K, type);
    r.vega = 0.0;   // price no longer depends on sigma
    r.rho = 0.0;    // no discounting left
    if (S == K) {   // ATM payoff kink: delta/gamma/theta genuinely undefined
        r.delta = kNaN;
        r.gamma = kNaN;
        r.theta = kNaN;
        return r;
    }
    r.gamma = 0.0;
    r.theta = 0.0;  // extrinsic decays faster than any power away from strike
    const bool itm = type == OptionType::Call ? (S > K) : (S < K);
    r.delta = itm ? (type == OptionType::Call ? 1.0 : -1.0) : 0.0;
    return r;
}

// sigma == 0, t > 0: deterministic forward F = S * e^{(r-q)t}.
PricingResult zero_vol(double S, double K, double t, double r, double q,
                       OptionType type) {
    PricingResult res{};
    const double df_r = std::exp(-r * t);
    const double df_q = std::exp(-q * t);
    const double F = S * std::exp((r - q) * t);
    res.gamma = 0.0;
    res.vega = 0.0;
    if (F == K) {  // forward-ATM kink
        res.price = 0.0;
        res.delta = kNaN;
        res.theta = kNaN;
        res.rho = kNaN;
        return res;
    }
    const bool itm = type == OptionType::Call ? (F > K) : (F < K);
    if (type == OptionType::Call) {
        res.price = itm ? (S * df_q - K * df_r) : 0.0;
        res.delta = itm ? df_q : 0.0;
        res.theta = itm ? (-q * S * df_q + r * K * df_r) : 0.0;  // +dV/dt
        res.rho = itm ? (K * t * df_r) : 0.0;
    } else {
        res.price = itm ? (K * df_r - S * df_q) : 0.0;
        res.delta = itm ? -df_q : 0.0;
        res.theta = itm ? (q * S * df_q - r * K * df_r) : 0.0;
        res.rho = itm ? (-K * t * df_r) : 0.0;
    }
    return res;
}

}  // namespace

PricingResult price_all(double S, double K, double t, double sigma, double r,
                        double q, OptionType type) {
    if (!(S > 0.0) || !(K > 0.0) || t < 0.0 || sigma < 0.0) {
        throw std::invalid_argument(
            "bsm::price_all requires S>0, K>0, t>=0, sigma>=0");
    }
    if (t == 0.0) return at_expiry(S, K, type);
    if (sigma == 0.0) return zero_vol(S, K, t, r, q, type);

    const double sqrtT = std::sqrt(t);
    const double sigma_sqrtT = sigma * sqrtT;  // std dev of log-return over life
    const double df_r = std::exp(-r * t);
    const double df_q = std::exp(-q * t);
    const double d1 =
        (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * t) / sigma_sqrtT;
    const double d2 = d1 - sigma_sqrtT;
    const double nd1 = norm_pdf(d1);

    PricingResult res{};
    res.gamma = df_q * nd1 / (S * sigma_sqrtT);
    res.vega = S * df_q * nd1 * sqrtT;
    const double decay = S * df_q * nd1 * sigma / (2.0 * sqrtT);  // > 0

    if (type == OptionType::Call) {
        const double Nd1 = norm_cdf(d1);
        const double Nd2 = norm_cdf(d2);
        res.price = S * df_q * Nd1 - K * df_r * Nd2;
        res.delta = df_q * Nd1;
        res.theta = decay + r * K * df_r * Nd2 - q * S * df_q * Nd1;  // +dV/dt
        res.rho = K * t * df_r * Nd2;
    } else {
        const double Nmd1 = norm_cdf(-d1);
        const double Nmd2 = norm_cdf(-d2);
        res.price = K * df_r * Nmd2 - S * df_q * Nmd1;
        res.delta = -df_q * Nmd1;
        res.theta = decay - r * K * df_r * Nmd2 + q * S * df_q * Nmd1;
        res.rho = -K * t * df_r * Nmd2;
    }
    return res;
}

double price(double S, double K, double t, double sigma, double r, double q,
             OptionType type) {
    return price_all(S, K, t, sigma, r, q, type).price;
}

}  // namespace bsm
