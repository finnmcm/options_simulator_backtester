#pragma once

#include <optional>

#include "bsm/pricing.hpp"

namespace bsm {

// Implied volatility via safeguarded Newton (vega steps, bisection-bracketed
// fallback). Price is strictly increasing in sigma for a vanilla, so the root
// is unique when it exists.
//
// `tol` is the convergence tolerance on sigma (not on price): iteration stops
// when the sigma step falls below it.
//
// Returns std::nullopt — never a fabricated vol — when:
//   * the target price is outside the no-arbitrage bounds (below intrinsic, or
//     at/above the sigma -> infinity limit), i.e. the vol is unattainable, or
//   * iteration fails to converge within max_iter.
std::optional<double> implied_volatility(double price, double S, double K,
                                         double t, double r, double q,
                                         OptionType type, double tol = 1e-8,
                                         int max_iter = 100);

}  // namespace bsm
