#include "bsm/iv.hpp"

#include <cmath>

#include "bsm/pricing.hpp"

namespace bsm {

std::optional<double> implied_volatility(double target, double S, double K,
                                         double t, double r, double q,
                                         OptionType type, double tol,
                                         int max_iter) {
    if (!(S > 0.0) || !(K > 0.0) || t <= 0.0) return std::nullopt;

    const double eps = 1e-12;
    auto bsm_price = [&](double s) { return price(S, K, t, s, r, q, type); };

    // Bracket [lo, hi] with price monotone increasing in sigma. Expand hi until
    // it dominates the target (or give up -> unattainable / needs infinite vol).
    double lo = 1e-9;
    double hi = 5.0;
    double p_hi = bsm_price(hi);
    for (int i = 0; p_hi < target && hi < 1e4 && i < 24; ++i) {
        hi *= 2.0;
        p_hi = bsm_price(hi);
    }
    if (p_hi < target) return std::nullopt;        // above sigma->inf bound
    if (target < bsm_price(lo) - eps) return std::nullopt;  // below intrinsic

    double sigma = 0.2;  // initial guess
    if (!(sigma > lo && sigma < hi)) sigma = 0.5 * (lo + hi);

    // Converge on the sigma *step*, not the price residual: where vega is small
    // a tight price tolerance still leaves sigma imprecise, whereas the step
    // (Newton, or a bisection of the monotone bracket) shrinks to the true root
    // regardless of how flat the price is in sigma.
    for (int i = 0; i < max_iter; ++i) {
        const PricingResult pr = price_all(S, K, t, sigma, r, q, type);
        const double diff = pr.price - target;

        // Keep the root bracketed using price monotonicity in sigma.
        if (diff > 0.0) {
            hi = sigma;
        } else {
            lo = sigma;
        }

        // Newton step on vega; fall back to bisection if it leaves the bracket.
        double next = (pr.vega > 1e-12) ? sigma - diff / pr.vega
                                        : 0.5 * (lo + hi);
        if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);

        if (std::abs(next - sigma) < tol) return next;
        sigma = next;
    }
    return std::nullopt;
}

}  // namespace bsm
