#pragma once

// Black–Scholes–Merton pricing kernel (European calls/puts) with continuous
// dividend yield q. This is a PURE math kernel: prices are per share, there is
// no contract multiplier and no cash/position accounting here. Keeping the
// multiplier out of pricing makes the "multiply contract size twice" bug
// structurally impossible — accounting lives in a later layer.
//
// Unit conventions (see PHASE_1.md):
//   theta : +dV/dt where t = time-to-expiry, PER YEAR, and POSITIVE for a
//           vanilla (more time -> more value). Trader-quoted theta is the
//           opposite sign (decay per calendar day = -dV/dt). Convert at the
//           boundary with theta_per_day().
//   vega  : per unit vol (dV/dsigma, sigma a decimal; a 1.00 move = 100 pts).
//   rho   : dV/dr per unit (1.0) rate.
//   delta, gamma : per 1 unit of underlying.
//
// Degenerate inputs are defined explicitly, never hidden behind arbitrary
// values:
//   t == 0            : intrinsic payoff. Greeks take the one-sided limit where
//                       it exists (0 in the flat regions), but delta/gamma/theta
//                       are NaN exactly at the ATM kink S == K.
//   sigma == 0, t > 0 : deterministic discounted-forward intrinsic.
// Preconditions: S > 0, K > 0, t >= 0, sigma >= 0. Violations throw
// std::invalid_argument. (S == 0 / K == 0 are not meaningful tradable options
// and are out of scope for the finite-vol path.)

namespace bsm {

enum class OptionType { Call, Put };

// All Greeks are derived from the same d1/d2, computed once per option.
struct PricingResult {
    double price;
    double delta;
    double gamma;
    double vega;   // per unit vol
    double theta;  // +dV/dt, per year, positive for a vanilla
    double rho;    // per unit rate
};

// Primary entry point: price + all Greeks sharing one d1/d2 computation.
PricingResult price_all(double S, double K, double t, double sigma,
                        double r, double q, OptionType type);

// Convenience scalar: price only.
double price(double S, double K, double t, double sigma,
             double r, double q, OptionType type);

// --- Unit conversions at the boundary -----------------------------------
// Trader/screen theta per trading day (negative): -(dV/dt) / 252.
inline double theta_per_day(double theta_per_year) {
    return -theta_per_year / 252.0;
}
// Vega per volatility point (1% move) instead of per unit vol.
inline double vega_per_point(double vega_per_unit_vol) {
    return vega_per_unit_vol / 100.0;
}

}  // namespace bsm
